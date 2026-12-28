"""Check VEL files, annotations, split isolation and all centered GT crops."""
from collections import Counter
import json
import pickle

import numpy as np
from prepare_vel import OUT, SPLITS, CATEGORIES, read_splits, points_in_boxes_cpu


def verify():
    report = json.loads((OUT / 'summary.json').read_text())
    groups = read_splits()
    with (OUT / 'custom_dbinfos_train.pkl').open('rb') as f:
        db = pickle.load(f)
    entries = {}
    for name in CATEGORIES:
        for entry in db[name]:
            key = (entry['image_idx'], entry['gt_idx'])
            assert entry['name'] == name and key not in entries
            entries[key] = entry
    assert len(entries) == len(list((OUT / 'gt_database').glob('*.bin')))
    for split, frames in groups.items():
        assert (SPLITS / (split+'.txt')).read_bytes() == (OUT / 'ImageSets' / (split+'.txt')).read_bytes()
        with (OUT / f'custom_infos_{split}.pkl').open('rb') as f:
            infos = pickle.load(f)
        assert [r['point_cloud']['lidar_idx'] for r in infos] == frames
        counts = Counter()
        for i, (frame, info) in enumerate(zip(frames, infos), 1):
            p = np.load(OUT / 'points' / (frame+'.npy'), allow_pickle=False)
            assert p.shape[1] == info['point_cloud']['num_features'] == 3
            assert len(p) and p.dtype == np.float32 and np.isfinite(p).all(), frame
            counts['points'] += len(p)
            b, names = info['annos']['gt_boxes_lidar'], info['annos']['name']
            assert b.shape == (len(names), 7) and np.isfinite(b).all()
            counts.update(names)
            counts['empty_frames'] += int(len(b) == 0)
            text = (OUT / 'labels' / (frame+'.txt')).read_text().splitlines()
            assert len(text) == len(names)
            for row, name, box in zip(text, names, b):
                fields = row.split(' ')
                assert fields[-1] == name and name in CATEGORIES
                assert np.array_equal(np.asarray(fields[:-1], dtype=np.float32), box), frame
            if split == 'train' and len(b):
                for j, mask in enumerate(points_in_boxes_cpu(p, b)):
                    obj = p[mask.astype(bool)]
                    if not len(obj):
                        continue
                    entry = entries.pop((frame, j))
                    assert entry['name'] == names[j] and np.array_equal(entry['box3d_lidar'], b[j])
                    assert entry['num_points_in_gt'] == len(obj)
                    stored = np.fromfile(OUT / entry['path'], dtype='<f4').reshape(-1,3)
                    assert np.array_equal(stored, obj - b[j,:3]), (frame, j)
            if i % 1000 == 0:
                print(f'[PROGRESS] {split:<6} {i:5d}/{len(frames):5d}', flush=True)
        for key, value in counts.items():
            assert report['splits'][split].get(key, 0) == value
        print(f'[OK] {split:<6} {len(frames):5d} frames    {counts["empty_frames"]:4d} empty')
    assert not entries, 'GT leakage, duplicate crop or unmatched object'
    n = sum(map(len, groups.values()))
    assert all(len(list((OUT / d).glob(pattern))) == n for d, pattern in
               [('points', '*.npy'), ('labels', '*.txt')])
    print('[OK] All XYZ arrays and labels match the index')
    print('[OK] Training-only GT crops verified', {k: len(v) for k, v in db.items()})


if __name__ == '__main__':
    verify()
