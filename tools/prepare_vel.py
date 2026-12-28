"""Build VEL 6350 for SAFDNet CustomDataset. Run from tools with python prepare_vel.py."""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils import points_in_boxes_cpu

ROOT = Path('/data1/rlx')
SRC = ROOT / 'cleaned/vel/xiongan_clean_6350'
BASE = ROOT / 'processed/vel/6350'
SPLITS = BASE / 'splits'
OUT = BASE / 'SAFDNet'
SIZES = {'train': 4488, 'val': 1230, 'test': 632}
CATEGORIES = ('people', 'rock')
LIMITS = (0, -15, -5, 200, 15, 5)
FIELDS = ('x', 'y', 'z', 'l', 'w', 'h', 'yaw')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_splits():
    meta = json.loads((SPLITS / 'dataset_split.json').read_text(encoding='utf-8-sig'))
    require(tuple(meta['classes']) == CATEGORIES and meta['excluded_class'] == 'toolbox',
            'Class policy in dataset_split.json changed')
    groups = {}
    for split, n in SIZES.items():
        ids = (SPLITS / f'{split}.txt').read_text(encoding='utf-8-sig').splitlines()
        require(len(ids) == n and all(f.replace('_', '').isdigit() for f in ids), split)
        groups[split] = ids
    all_ids = {f for ids in groups.values() for f in ids}
    require(len(all_ids) == sum(SIZES.values()), 'Duplicated frame within or across splits')
    require({p.stem for p in (SRC / 'velodyne').glob('*.pcd')} == all_ids, 'PCD IDs differ')
    require({p.stem.removesuffix('_vel') for p in (SRC / 'label_json_undist').glob('*_vel.json')}
            == all_ids, 'Label IDs differ')
    return groups


def xyz_from_pcd(frame):
    with (SRC / 'velodyne' / f'{frame}.pcd').open('rb') as stream:
        header = {}
        for line in stream:
            cols = line.decode('ascii').split()
            if cols:
                header[cols[0]] = cols[1:]
                if cols[0] == 'DATA':
                    break
        expected = {'FIELDS': ['x', 'y', 'z'], 'SIZE': ['4'] * 3, 'TYPE': ['F'] * 3,
                    'COUNT': ['1'] * 3, 'DATA': ['binary']}
        require(all(header.get(k) == v for k, v in expected.items()), f'{frame}: PCD header')
        n = int(header['POINTS'][0])
        points = np.frombuffer(stream.read(), dtype='<f4').reshape(n, 3)
    require(n > 0 and np.isfinite(points).all(), f'{frame}: invalid points')
    return points


def labels(frame, counts):
    data = json.loads((SRC / 'label_json_undist' / f'{frame}_vel.json').read_text(encoding='utf-8-sig'))
    names, boxes = [], []
    for obj in data:
        label = obj['label'].strip()
        if label == 'toolbox':
            counts['excluded_toolbox'] += 1
            continue
        require(label in CATEGORIES, f'{frame}: unexpected class {label}')
        b = np.array([obj['3dbox_in_vel'][key] for key in FIELDS], dtype=np.float64)
        require(np.isfinite(b).all() and (b[3:6] > 0).all(), f'{frame}: invalid box')
        if (b[:3] < LIMITS[:3]).any() or (b[:3] > LIMITS[3:]).any():
            counts['outside_' + label] += 1
            continue
        # VEL 与 OpenPCDet 都使用框中心，保留原始 z。
        b[6] = (b[6] + np.pi) % (2 * np.pi) - np.pi
        names.append(label)
        boxes.append(b)
        counts[label] += 1
    return np.asarray(names, dtype=str), np.asarray(boxes, dtype=np.float32).reshape(-1, 7)


def convert(stage, split, frame):
    counts = Counter(frames=1)
    points = xyz_from_pcd(frame)
    counts['points'] = len(points)
    names, boxes = labels(frame, counts)
    if len(boxes) == 0:
        counts['empty_frames'] += 1
    with (stage / 'points' / f'{frame}.npy').open('xb') as out:
        np.save(out, points, allow_pickle=False)
    with (stage / 'labels' / f'{frame}.txt').open('x', encoding='utf-8') as out:
        for name, box in zip(names, boxes):
            print(*box, name, file=out)

    # 直接组装与 get_infos 一致的索引，空帧保持 (0, 7)。
    info = {'point_cloud': {'num_features': 3, 'lidar_idx': frame},
            'annos': {'name': names, 'gt_boxes_lidar': boxes}}
    entries = []
    if split == 'train' and len(boxes):
        masks = points_in_boxes_cpu(points.copy(), boxes)
        for i, (name, box, mask) in enumerate(zip(names.tolist(), boxes, masks)):
            crop = points[mask.astype(bool)]
            if not len(crop):
                counts['zero_points_' + name] += 1
                continue
            crop -= box[:3]
            rel = f'gt_database/{frame}_{name}_{i}.bin'
            with (stage / rel).open('xb') as out:
                out.write(crop.tobytes())
            entries.append(dict(name=name, path=rel, image_idx=frame, gt_idx=i,
                                box3d_lidar=box.copy(), num_points_in_gt=len(crop)))
    return info, entries, counts


def dump(path, data):
    with path.open('xb') as f:
        pickle.dump(data, f, protocol=4)


def build(stage, workers):
    groups = read_splits()
    for folder in ('points', 'labels', 'ImageSets', 'gt_database'):
        (stage / folder).mkdir()
    db = {key: [] for key in CATEGORIES}
    report = dict(source=str(SRC), classes=list(CATEGORIES), excluded='toolbox',
                  center_range=LIMITS, features=['x', 'y', 'z'], box_origin='center',
                  split_sha256={}, splits={})
    for split, ids in groups.items():
        filename = f'{split}.txt'
        shutil.copyfile(SPLITS / filename, stage / 'ImageSets' / filename)
        report['split_sha256'][split] = hashlib.sha256((SPLITS / filename).read_bytes()).hexdigest()
        infos, summary = [], Counter()
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(ids), 256):
                for info, entries, counts in pool.map(
                        lambda f: convert(stage, split, f), ids[start:start+256]):
                    infos.append(info)
                    for entry in entries:
                        db[entry['name']].append(entry)
                    summary.update(counts)
                print(f'[PROGRESS] {split:<6} {len(infos):5d}/{len(ids):5d}', flush=True)
        dump(stage / f'custom_infos_{split}.pkl', infos)
        report['splits'][split] = dict(summary)
        print(f'[OK] {split:<6} {dict(summary)}', flush=True)
    dump(stage / 'custom_dbinfos_train.pkl', db)
    report['gt_database'] = {key: len(value) for key, value in db.items()}
    for name, total in report['gt_database'].items():
        tr = report['splits']['train']
        require(total == tr[name] - tr.get('zero_points_' + name, 0), name)
    (stage / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print('[OK] GT database', report['gt_database'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if os.path.lexists(OUT):
        raise FileExistsError(f'Output exists, no overwrite: {OUT}')
    started = time.monotonic()
    print('[INIT] VEL 6350   train / val / test   XYZ   200 m', flush=True)
    with tempfile.TemporaryDirectory(prefix='.vel_build_', dir=BASE) as work:
        stage = Path(work) / 'SAFDNet'
        stage.mkdir()
        build(stage, args.workers)
        if os.path.lexists(OUT):
            raise FileExistsError(OUT)
        stage.rename(OUT)
    print(f'[SAVE] {OUT}')
    print(f'[DONE] {time.monotonic()-started:.1f} s')


if __name__ == '__main__':
    main()
