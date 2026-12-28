"""One real training update in memory, one validation batch, then metric self-tests."""
from pathlib import Path
import logging
import subprocess
import json
from pcdet.config import log_config_to_file
from pcdet.models.model_utils import centernet_utils
from pcdet.datasets.custom import vel_eval
import numpy as np
import torch
from train import parse_config
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler

def check_config(cfg):
    data = cfg.DATA_CONFIG
    backbone, head = cfg.MODEL.BACKBONE_3D, cfg.MODEL.DENSE_HEAD
    post = head.POST_PROCESSING
    assert data.DATA_SPLIT == {'train': 'train', 'test': 'val'}
    assert data.INFO_PATH == {'train': ['custom_infos_train.pkl'], 'test': ['custom_infos_val.pkl']}
    assert data.POINT_CLOUD_RANGE == [0., -15.36, -4., 202.24, 15.36, 2.]
    assert data.DATA_PROCESSOR[-1].VOXEL_SIZE == [0.08, 0.08, 0.15]
    assert data.EVAL_RANGE == post.POST_CENTER_LIMIT_RANGE == [0., -15., -5., 200., 15., 5.]
    assert cfg.CLASS_NAMES == ['people', 'rock']
    assert backbone.GROUP_CLASS_NAMES == head.CLASS_NAMES_EACH_HEAD == [['people'], ['rock']]
    assert backbone.GREOUP_POOLING_KERNEL_SIZE == [3, 3, 3] and backbone.FG_THRESHOLD == 0.25
    assert backbone.FEATMAP_STRIDE == head.TARGET_ASSIGNER_CONFIG.FEATURE_MAP_STRIDE == 8
    assert head.TARGET_ASSIGNER_CONFIG.MIN_RADIUS == 1
    assert head.LOSS_CONFIG.LOSS_WEIGHTS.code_weights == [1.] * 8
    assert post.SCORE_THRESH == 0.1 and post.USE_IOU_TO_RECTIFY_SCORE
    assert post.IOU_RECTIFIER == [0.50, 0.35]
    assert post.NMS_CONFIG.NMS_TYPE == 'class_specific_nms'
    assert post.NMS_CONFIG.NMS_THRESH == [0.40, 0.30]
    assert post.NMS_CONFIG.NMS_PRE_MAXSIZE == [1024, 1024]
    assert post.NMS_CONFIG.NMS_POST_MAXSIZE == [200, 200]
    opt = cfg.OPTIMIZATION
    assert (opt.BATCH_SIZE_PER_GPU, opt.NUM_EPOCHS, opt.LR) == (4, 36, 0.003)
    hook = cfg.HOOK.DisableAugmentationHook
    assert hook.DISABLE_AUG_LIST == ['gt_sampling'] and hook.NUM_LAST_EPOCHS == 6
    assert not any(name in str(cfg) for name in ('Vehicle', 'Pedestrian', 'Cyclist'))
    print('[OK] Merged Step 1 configuration')


def check_shape(module, inputs):
    bev = inputs[0]['spatial_features_2d']
    assert list(bev.spatial_shape) == [48, 316], bev.spatial_shape
    y, x = bev.indices[:, 1:].unbind(1)
    assert ((0 <= x) & (x < 316) & (0 <= y) & (y < 48)).all()
    print('[OK] Backbone -> head spatial_shape [H_y, W_x]', list(bev.spatial_shape))


@torch.no_grad()
def check_probe(model):
    # Run the production VFE, sparse backbone and head assignment, not a hand-built grid.
    model.eval()
    head = model.dense_head
    center = torch.tensor([180., 10., -1.5], device='cuda')
    offsets = torch.tensor([-.12, 0., .12], device='cuda')
    xyz = center + torch.cartesian_prod(offsets, offsets, offsets)
    points = torch.cat([xyz.new_zeros((len(xyz), 1)), xyz], dim=1)
    gt = points.new_tensor([[[180., 10., -1.5, .7, .6, 1.7, 0., 1.],
                             [180., 10., -1.5, .4, .4, .4, 0., 2.]]])
    batch = model.vfe(dict(batch_size=1, points=points, gt_boxes=gt.clone()))
    batch = model.backbone_3d(batch)
    head.train()
    head(batch)
    head.eval()
    assert torch.equal(gt, batch['gt_boxes'])
    targets = head.forward_ret_dict['target_dicts']
    indices = head.forward_ret_dict['spatial_indices']
    assert [ids.tolist() for ids in head.class_id_mapping_each_head] == [[0], [1]]
    assert len(targets['heatmaps']) == 2
    for i, label in enumerate(head.class_names):
        mask = targets['masks'][i][0]
        pos = targets['inds'][i][0][mask]
        num_pos = int((targets['heatmaps'][i] == 1).sum())
        assert num_pos >= 1 and len(pos) == 1 and targets['heatmaps'][i][pos, 0].item() == 1
        yx = indices[pos, 1:]
        assert yx.tolist() == [[39, 281]], yx
        reg = targets['target_boxes'][i][0][mask]
        pred = dict(center=reg[:, :2], center_z=reg[:, 2:3], dim=reg[:, 3:6], rot=reg[:, 6:8])
        decoded = centernet_utils.decode_bbox_from_sparse_pred_dicts(
            pred, yx, head.point_cloud_range, head.voxel_size, head.feature_map_stride)
        error = torch.linalg.vector_norm(decoded[0, :2] - center[:2]).item()
        assert error < .32 and decoded[0, 2].item() == center[2].item()
        print(f'[OK] {label} num_pos={num_pos} yx={yx.tolist()} XYZ={decoded[0, :3].tolist()} '
              f'XY_error={error:.6f} m')
    # Feed non-overlapping boxes through both heads to exercise the actual class caps.
    n = head.model_cfg.POST_PROCESSING.MAX_OBJ_PER_SAMPLE
    seq = torch.arange(n, device='cuda', dtype=torch.int)
    sparse = torch.stack([seq * 0, 2 + seq // 300, 1 + seq % 300], dim=1)
    def synthetic():
        return dict(heatmap=points.new_zeros((n, 1)), center=points.new_zeros((n, 2)),
                    center_z=points.new_zeros((n, 1)), dim=points.new_full((n, 3), -2.),
                    rot=points.new_tensor([[1., 0.]]).repeat(n, 1), iou=points.new_ones((n, 1)))
    boxes = head.generate_predicted_boxes(1, [synthetic(), synthetic()], sparse)[0]
    for k, weight in enumerate([.50, .35], start=1):
        scores = boxes['pred_scores'][boxes['pred_labels'] == k]
        assert len(scores) == 200 and torch.allclose(scores, scores.new_full((200,), .5 ** (1-weight)))
    print('[OK] Global label mapping, IoU rectification and NMS caps [200, 200]')


def check():
    args, cfg = parse_config()
    assert Path(cfg.DATA_CONFIG.DATA_PATH).resolve() == Path('/data1/rlx/processed/vel/6350/SAFDNet')
    assert cfg.MODEL.POST_PROCESSING.EVAL_METRIC == 'vel'
    common_utils.set_random_seed(666)
    print('[INFO] GPU',torch.cuda.get_device_name(0),'Torch',torch.__version__,'Seed',666)
    logger = logging.getLogger('vel')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    log_config_to_file(cfg, logger=logger)
    (cfg.OUTPUT_DIR / 'merged_config.json').write_text(json.dumps(cfg, default=str, indent=2))
    check_config(cfg)
    bs = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    def loader(train):
        return build_dataloader(cfg.DATA_CONFIG, cfg.CLASS_NAMES, bs, False, workers=args.workers,
                                training=train,logger=logger,seed=666)
    train, batches, _ = loader(True)
    val, val_batches, _ = loader(False)
    assert len(train)==4488 and len(val)==1230
    assert train.split == 'train' and val.split == 'val'
    assert train.grid_size.tolist() == val.grid_size.tolist() == [2528, 384, 40]
    print('[OK] DataLoader',len(train),len(val),train.grid_size)
    assert train.get_label(train.sample_id_list[110])[0].shape==(0,7)
    assert train[110]['points'].shape[1]==3
    print('[OK] Empty GT input with sampler')
    model=build_network(cfg.MODEL,len(cfg.CLASS_NAMES),train).cuda()
    model.dense_head.register_forward_pre_hook(check_shape)
    model.train()
    optimizer=build_optimizer(model,cfg.OPTIMIZATION)
    scheduler,_=build_scheduler(optimizer,len(batches),cfg.OPTIMIZATION.NUM_EPOCHS,-1,cfg.OPTIMIZATION)
    model_fn=model_fn_decorator()
    batch=next(iter(batches))
    print('[INFO] Training batch',batch['frame_id'],batch['points'].shape,batch['gt_boxes'].shape)
    scheduler.step(0, 0)
    optimizer.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    loss,metrics,_=model_fn(model,batch)
    assert torch.isfinite(loss).item(),loss
    loss.backward()
    torch.cuda.synchronize()
    print(f'[OK] BS{bs} forward + backward peak allocated {torch.cuda.max_memory_allocated()/2**20:.1f} MiB')
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.OPTIMIZATION.GRAD_NORM_CLIP)
    assert torch.isfinite(norm).item() and norm.item()>0,norm
    optimizer.step()
    torch.cuda.synchronize()
    print(f'[OK] Train forward / backward / optimizer    loss={loss.item():.4f}    grad_norm={norm.item():.4f}')
    model.eval()
    with torch.no_grad():
        batch=next(iter(val_batches))
        load_data_to_gpu(batch)
        pred,_=model(batch)
        annos=val.generate_prediction_dicts(batch,pred,cfg.CLASS_NAMES)
        assert len(annos)==bs
        assert all(np.isfinite(a['score']).all() and np.isfinite(a['boxes_lidar']).all() for a in annos)
        print('[OK] Val forward / decode',batch['frame_id'])
    check_probe(model)
    # Exercise the empty aligned-IoU path including the next reduction and backward.
    from pcdet.utils.loss_utils import iou_loss_sparse
    for count in (0, 1):
        values = torch.zeros((2, 1), device='cuda', requires_grad=True)
        indices = torch.tensor([[0, 1, 1], [1, 1, 1]], device='cuda')
        boxes = values.new_tensor([[0., 0., 0., 1., 1., 1., 0.]]).repeat(2, 1)
        masks = [torch.tensor([i < count], device='cuda') for i in range(2)]
        inds = [torch.zeros(1, dtype=torch.long, device='cuda') for _ in range(2)]
        cost = iou_loss_sparse(values, masks, inds, boxes, boxes[:, None], indices)
        cost.backward()
        assert abs(cost.item() - count) < 1e-5 and values.grad[1].item() == 0
        assert torch.isfinite(values.grad).all()
    print('[OK] Empty and mixed class targets: aligned IoU reduction and backward')
    # Evaluate perfect and empty inputs as unit tests only. No model AP is reported.
    for perfect in (True, False):
        fake = []
        for info in val.custom_infos:
            n = len(info['annos']['name']) if perfect else 0
            fake.append(dict(frame_id=info['point_cloud']['lidar_idx'],
                             boxes_lidar=info['annos']['gt_boxes_lidar'][:n],
                             name=info['annos']['name'][:n], score=np.ones(n)))
        if not perfect:
            totals = {}
            for label in cfg.CLASS_NAMES:
                total, _ = vel_eval._class_detections(val.custom_infos, fake, label, cfg.DATA_CONFIG.EVAL_RANGE)
                raw = sum(int((f['annos']['name'] == label).sum()) for f in val.custom_infos)
                assert total == raw, (label, total, raw)
                totals[label] = total
            assert totals == {'people': 2338, 'rock': 1203}, totals
            print('[OK] vel_eval GT totals', totals, 'excluded=0')
        _, metrics = val.evaluation(fake, cfg.CLASS_NAMES, eval_metric='vel')
        assert len(metrics) == 12 and all(np.isclose(v, float(perfect)) for v in metrics.values()), metrics
    print('[OK] VEL evaluator self-tests   1230 validation frames   3D IoU 0.25 / 0.50')
    print('[INFO] git diff --stat (tracked changes include pre-existing edits)')
    subprocess.run(['git', 'diff', '--stat'], check=True)
    subprocess.run(['git', 'status', '--short'], check=True)
    print('[DONE] Smoke test only. No weights saved.')

if __name__=='__main__':
    check()
