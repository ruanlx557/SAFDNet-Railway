"""VEL all-point interpolated AP3D with center-origin boxes.

Follow the local AS-Det VELMetric protocol. Unlike its bottom-origin inputs,
OpenPCDet arrays already use the center for both range tests and rotated IoU.
"""
import numpy as np
import torch

from ...ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu


def _inside(boxes, bounds):
    if not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
        raise ValueError('Invalid VEL box geometry')
    return ((boxes[:, :3] >= bounds[:3]) & (boxes[:, :3] <= bounds[3:])).all(1)


def _class_detections(infos, detections, name, bounds):
    total, ranked = 0, []
    for index, (info, pred) in enumerate(zip(infos, detections)):
        if info['point_cloud']['lidar_idx'] != pred['frame_id']:
            raise ValueError(f'VEL prediction order mismatch at {index}')
        ann = info['annos']
        gt = ann['gt_boxes_lidar'][ann['name'] == name]
        gt = gt[_inside(gt, bounds)]
        total += len(gt)
        boxes = np.asarray(pred['boxes_lidar'], dtype=np.float32).reshape(-1, 7)
        scores = np.asarray(pred['score']).reshape(-1)
        names = np.asarray(pred['name'], dtype=str)
        if len(scores) != len(boxes) or len(names) != len(boxes) or not np.isfinite(scores).all():
            raise ValueError(f'Invalid VEL predictions at {index}')
        use = (names == name) & _inside(boxes, bounds)
        boxes, scores = boxes[use], scores[use]
        if not len(boxes):
            continue
        if not len(gt):
            ranked.extend((float(s), index, -1, 0.) for s in scores)
            continue
        iou = boxes_iou3d_gpu(torch.from_numpy(boxes).cuda(), torch.from_numpy(gt).cuda()).cpu().numpy()
        if not np.isfinite(iou).all():
            raise ValueError(f'Non-finite IoU at {index}')
        for s, row in zip(scores, iou):
            j = int(row.argmax())
            ranked.append((float(s), index, j, float(row[j])))
    if not total:
        raise ValueError(f'No GT for {name} in this evaluation split')
    ranked.sort(key=lambda d: -d[0])
    return total, ranked


def _score(total, ranked, threshold):
    # Match the highest-overlap GT once per frame, preserving score order.
    matched = set()
    tp = np.zeros(len(ranked), dtype=np.float64)
    for i, (_, frame, obj, overlap) in enumerate(ranked):
        if overlap >= threshold and (frame, obj) not in matched:
            tp[i] = 1
            matched.add((frame, obj))
    hits = np.cumsum(tp)
    precision = hits / np.arange(1, len(hits) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(tp * envelope) / total), len(matched) / total, len(matched)


@torch.no_grad()
def evaluate(infos, detections, classes, bounds):
    if len(infos) != len(detections):
        raise ValueError('Incomplete VEL predictions')
    pairs = {name: _class_detections(infos, detections, name, bounds) for name in classes}
    metrics = {}
    lines = ['VEL EVALUATION', '=' * 64,
             f'{"Class":<12}{"3D IoU":>7}{"AP3D %":>10}{"Recall %":>11}{"GT":>8}{"TP":>8}{"FP":>8}']
    for threshold in (0.25, 0.50):
        suffix = f'@{threshold:.2f}'
        values = []
        for name, (total, ranked) in pairs.items():
            ap, recall, hits = _score(total, ranked, threshold)
            metrics[f'VEL/{name}_AP{suffix}'] = ap
            metrics[f'VEL/{name}_Recall{suffix}'] = recall
            values.append((ap, recall))
            lines.append(f'{name:<12}{threshold:7.2f}{100*ap:10.2f}{100*recall:11.2f}'
                         f'{total:8d}{hits:8d}{len(ranked)-hits:8d}')
        mean_ap, mean_recall = np.mean(values, axis=0)
        metrics[f'VEL/mAP{suffix}'] = float(mean_ap)
        metrics[f'VEL/mRecall{suffix}'] = float(mean_recall)
        lines.append(f'{"Mean":<12}{threshold:7.2f}{100*mean_ap:10.2f}{100*mean_recall:11.2f}')
    return '\n' + '\n'.join(lines), metrics
