"""Single-GPU VEL validation at epoch boundaries, independent of rolling checkpoints."""
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tensorboardX import SummaryWriter

from eval_utils import eval_utils
from .train_utils import checkpoint_state, save_checkpoint


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        staged.replace(path)


class VELEpochValidation:
    def __init__(self, cfg, args, loader, logger):
        self.cfg, self.args = cfg, args
        self.loader, self.logger = loader, logger
        if loader.dataset.split != 'val':
            raise ValueError('Best checkpoint selection requires the VEL validation split')
        self.metric = cfg.VEL_VALIDATION.BEST_METRIC
        self.out = cfg.OUTPUT_DIR
        self.eval_dir = self.out / 'eval' / 'eval_with_train'
        # Keep best.pth outside ckpt/*.pth so auto-resume still uses the latest epoch.
        self.weights = self.out / 'best.pth'
        self.best = None
        self.last = None
        if self.weights.exists():
            self.best = torch.load(self.weights, map_location='cpu')['vel_best']
            if self.best['metric'] != self.metric or not math.isfinite(self.best['score']):
                raise ValueError('Incompatible VEL best checkpoint in this run')
            write_json(self.out / 'best.json', self.best)
            logger.info('[LOAD] Best epoch %d   %s %.6f%%', self.best['epoch'],
                        self.metric, 100 * self.best['score'])
        logger.info('[INIT] Validate every epoch   val %d frames   maximize %s',
                    len(loader.dataset), self.metric)

    def __call__(self, model, optimizer, epoch, iteration):
        folder = self.eval_dir / f'epoch_{epoch}' / 'val'
        # Do not let validation sampling or inference affect subsequent training.
        mode = model.training
        py_rng, np_rng = random.getstate(), np.random.get_state()
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=devices):
                metrics = eval_utils.eval_one_epoch(
                    self.cfg, self.args, model, self.loader, epoch, self.logger,
                    dist_test=False, result_dir=folder
                )
        finally:
            model.train(mode)
            random.setstate(py_rng)
            np.random.set_state(np_rng)

        metrics = {k: float(v) for k, v in metrics.items()}
        score = metrics[self.metric]
        if not all(math.isfinite(v) for v in metrics.values()) or not 0 <= score <= 1:
            raise ValueError(f'Invalid VEL metrics at epoch {epoch}: {metrics}')
        record = dict(epoch=epoch, split='val', metric=self.metric, score=score, metrics=metrics)
        write_json(folder / 'metrics.json', record)
        with SummaryWriter(log_dir=str(self.eval_dir / 'tensorboard_val'),
                           filename_suffix=f'.epoch_{epoch}') as writer:
            for key, value in metrics.items():
                writer.add_scalar(key, value, epoch)

        if self.best is None or score > self.best['score']:
            state = checkpoint_state(model, optimizer, epoch, iteration)
            state['vel_best'] = record
            # A failed write must leave the previous best checkpoint usable.
            with TemporaryDirectory(dir=self.out) as tmp:
                save_checkpoint(state, filename=str(Path(tmp) / 'best'))
                (Path(tmp) / 'best.pth').replace(self.weights)
            self.best = record
            write_json(self.out / 'best.json', record)
            self.logger.info('[BEST] Epoch %d   %s %.6f%%   %s',
                             epoch, self.metric, score * 100, self.weights)

        self.last = record
        with (self.eval_dir / 'eval_list_val.txt').open('a') as f:
            print(epoch, file=f)
        self.logger.info('[VAL] Epoch %d/%d   %s %.6f%%   Best %.6f%% at epoch %d',
                         epoch, self.args.epochs, self.metric, 100 * score,
                         100 * self.best['score'], self.best['epoch'])

    def summary(self):
        if self.last is not None:
            self.logger.info('[DONE] val %s   Best epoch %d %.6f%%   Last epoch %d %.6f%%',
                             self.metric, self.best['epoch'], 100 * self.best['score'],
                             self.last['epoch'], 100 * self.last['score'])
