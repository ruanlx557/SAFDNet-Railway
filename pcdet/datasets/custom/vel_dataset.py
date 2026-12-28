"""XYZ railway data with OpenPCDet center boxes and the original VEL split order."""
import numpy as np

from .custom_dataset import CustomDataset


class VELDataset(CustomDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        mode, split = ('train', 'train') if training else ('test', 'val')
        if (dataset_cfg.DATA_SPLIT[mode] != split or
                dataset_cfg.INFO_PATH[mode] != [f'custom_infos_{split}.pkl']):
            raise ValueError(f'Expected VEL {split} split and infos')
        super().__init__(dataset_cfg, class_names, training, root_path, logger)
        ids = [x['point_cloud']['lidar_idx'] for x in self.custom_infos]
        if not ids or ids != self.sample_id_list:
            raise ValueError(f'Check ImageSets and infos for {self.split} under {self.root_path}')
        if tuple(class_names) != ('people', 'rock'):
            raise ValueError('Expected VEL classes [people, rock]')

    def get_label(self, idx):
        boxes, names = super().get_label(idx)
        return boxes.reshape(len(names), 7), names.astype(str)

    def get_lidar(self, idx):
        points = super().get_lidar(idx)
        if points.ndim != 2 or points.shape[1] != 3 or points.dtype != np.float32:
            raise ValueError(f'{idx}: expected XYZ float32')
        # The native XY processor does not check vertical bounds.
        lo, hi = self.point_cloud_range[[2, 5]]
        return points[(points[:, 2] >= lo) & (points[:, 2] <= hi)]

    def evaluation(self, det_annos, class_names, **kwargs):
        from .vel_eval import evaluate
        if kwargs.get('eval_metric') != 'vel':
            raise ValueError('VELDataset expects EVAL_METRIC=vel')
        return evaluate(self.custom_infos, det_annos, class_names, self.dataset_cfg.EVAL_RANGE)
