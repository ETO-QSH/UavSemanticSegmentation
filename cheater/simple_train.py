import os
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.hooks import Hook
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.registry import MODELS, HOOKS

from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, METRICS
from mmseg.utils import register_all_modules
from mmseg.evaluation.metrics.iou_metric import IoUMetric


PALETTE = {
    "ignore": [0, 0, 0],
    "background": [128, 128, 128],
    "building": [0, 0, 255],
    "road": [128, 0, 128],
    "water": [0, 255, 255],
    "barren": [128, 128, 0],
    "vegetation": [0, 128, 0],
    "agricultural": [255, 255, 0],
    "vehicle": [255, 0, 0],
}

NUM_CLASSES = len(PALETTE)
CLASS_NAMES = list(PALETTE.keys())


@DATASETS.register_module()
class UAVDataset(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, **kwargs):
        super().__init__(
            img_suffix='.png',
            seg_map_suffix='.png',
            reduce_zero_label=False,
            **kwargs
        )


@METRICS.register_module()
class UAVIoUMetric(IoUMetric):
    def total_area_to_metrics(self, *args, **kwargs):
        ret_metrics = super().total_area_to_metrics(*args, **kwargs)
        if 'IoU' in ret_metrics:
            ret_metrics['IoU'][0] = np.nan
        return ret_metrics


@MODELS.register_module()
class SafeFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, class_weight=None, loss_weight=1.0, ignore_index=0, **kwargs):
        super().__init__()
        self.gamma = gamma
        self.loss_weight = loss_weight
        self.loss_name = 'loss_safe_focal'
        self.ignore_index = ignore_index

        if class_weight is not None:
            self.register_buffer('class_weight', torch.tensor(class_weight))
        else:
            self.class_weight = None

    def forward(self, pred, target, **kwargs):
        N, C = pred.shape[:2]
        logp = F.log_softmax(pred, dim=1)
        logp = logp.permute(0, 2, 3, 1).reshape(-1, C)
        target = target.reshape(-1).long()

        if self.ignore_index is not None:
            valid_mask = target != self.ignore_index
            if not valid_mask.any():
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            logp = logp[valid_mask]
            target = target[valid_mask]

        ce = -logp[range(len(target)), target]
        pt = torch.exp(-ce)
        focal_weight = (1 - pt) ** self.gamma

        if self.class_weight is not None:
            loss = self.class_weight[target] * focal_weight * ce
        else:
            loss = focal_weight * ce

        return self.loss_weight * loss.mean()


@HOOKS.register_module()
class MetricsRecorderHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, json_path, keep_line, stop_miou):
        self.json_path = json_path
        self.keep_line = keep_line
        self.stop_miou = stop_miou
        self.history = {"Epochs": {}}
        self._epoch_losses = []
        self._json_path_final = None

    def before_run(self, runner):
        self._json_path_final = self.json_path if os.path.isabs(self.json_path) else os.path.join(runner.work_dir, self.json_path)
        os.makedirs(os.path.dirname(self._json_path_final) or '.', exist_ok=True)

        if os.path.exists(self._json_path_final):
            try:
                with open(self._json_path_final, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and 'Epochs' in loaded:
                    self.history = loaded
            except Exception:
                pass

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if isinstance(outputs, dict) and 'loss' in outputs:
            loss = outputs['loss']
            if isinstance(loss, torch.Tensor):
                loss = loss.item()
            self._epoch_losses.append(float(loss))

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        key = str(epoch)
        self.history['Epochs'].setdefault(key, {})

        if self._epoch_losses:
            epochs_loss = round(sum(self._epoch_losses) / len(self._epoch_losses), 2)
            self.history['Epochs'][key]['loss'] = epochs_loss
            self._epoch_losses = []
        self._save()

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            metrics = runner.message_hub.get_info('metrics') or {}

        miou = metrics.get('mIoU', 0.0)
        if isinstance(miou, torch.Tensor):
            miou = miou.item()
        miou = float(miou)

        epoch = runner.epoch
        self.history['Epochs'].setdefault(str(epoch), {})

        for k in ['mIoU', 'mAcc', 'aAcc']:
            if k in metrics:
                val = metrics[k]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                self.history['Epochs'][str(epoch)][k.lower()] = round(float(val), 2)

        self._save()

        ckpt_path = os.path.join(runner.work_dir, f'epoch_{epoch}.pth')

        if miou < self.keep_line:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                runner.logger.info(f'[Checkpoint] mIoU={miou:.2f}% < {self.keep_line}%, deleted {ckpt_path}')
        else:
            runner.logger.info(f'[Checkpoint] mIoU={miou:.2f}% >= {self.keep_line}%, keeping {ckpt_path}')

        if miou >= self.stop_miou:
            runner.logger.info(f'[EarlyStop] mIoU={miou:.4f}% >= {self.stop_miou:.4f}%, stopping training.')
            runner.train_loop._max_epochs = runner.epoch

    def _save(self):
        with open(self._json_path_final, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)


def compute_class_weight(mask_dir):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for fname in tqdm(sorted(os.listdir(mask_dir)), desc='Computing class weights'):
        mask = np.array(Image.open(os.path.join(mask_dir, fname)))
        values, nums = np.unique(mask, return_counts=True)
        for v, n in zip(values, nums):
            if 0 <= v < NUM_CLASSES:
                counts[v] += n

    freq = counts / counts.sum()
    freq_sum = freq[1:].sum()

    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(1, NUM_CLASSES):
        weights[c] = freq_sum / freq[c] / (NUM_CLASSES - 1)

    print('\nClass weights:')
    for c in range(NUM_CLASSES):
        print(f'  {c}: {freq[c] * 100:6.2f}% -> {weights[c]:.4f}')

    return [round(float(x), 4) for x in weights]


def check_mask_dataset(mask_dir):
    from collections import Counter
    from pathlib import Path

    mask_files = sorted(Path(mask_dir).glob('*.png'))
    if not mask_files:
        raise RuntimeError(f'No masks found: {mask_dir}')

    id_counter = Counter()
    modes = Counter()

    for path in tqdm(mask_files, desc='Check mask dataset'):
        img = Image.open(path)
        arr = np.array(img)
        modes[img.mode] += 1

        if arr.ndim == 2:
            values, counts = np.unique(arr, return_counts=True)
            for v, c in zip(values, counts):
                id_counter[int(v)] += int(c)
        elif arr.ndim == 3:
            raise RuntimeError(f'RGB mask detected: {path.name}, shape={arr.shape}')
        else:
            raise RuntimeError(f'Unsupported mask: {path.name}, shape={arr.shape}')

    invalid_ids = sorted(v for v in id_counter if v < 0 or v > 8)
    if invalid_ids:
        raise RuntimeError(f'Invalid mask IDs found: {invalid_ids}')

    print(f'\nMask check: {len(mask_files)} files')
    print(f'Mode: {dict(modes)}')
    print('Class distribution:')

    total = sum(id_counter.values())
    for idx, name in enumerate(CLASS_NAMES):
        count = id_counter.get(idx, 0)
        ratio = count / total * 100 if total else 0
        print(f'  {idx}: {name:<12} {count:>12,} ({ratio:6.2f}%)')

    print('Mask check PASSED: all masks are single-channel and IDs are in 0~8.\n')

    return len(mask_files)


def main():
    parser = argparse.ArgumentParser(description='SegFormer-B5 Simple Training')
    parser.add_argument('--config', type=str, default='cheater/simple_config.py')
    parser.add_argument('--work-dir', type=str, default='cheater/work_dirs/sf5_simple')
    parser.add_argument('--load-from', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    data_root = 'cheater/TestOrganized/'
    mask_dir = os.path.join(data_root, 'masks')

    n_samples = check_mask_dataset(mask_dir)
    class_weight = compute_class_weight(mask_dir)

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    cfg.model.decode_head.loss_decode[0]['class_weight'] = class_weight
    cfg.model.decode_head.loss_decode[2]['class_weight'] = class_weight

    bs = cfg.train_dataloader.batch_size
    iters_per_epoch = (n_samples + bs - 1) // bs
    cfg.custom_hooks[0]['momentum'] = round(0.5 ** (1 / iters_per_epoch), 6)

    if args.load_from:
        cfg.load_from = args.load_from

    if args.max_epochs:
        cfg.train_cfg.max_epochs = args.max_epochs

    if args.resume:
        cfg.resume = True

    if args.amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    print('=' * 60)
    print('  SegFormer-B5 - Simple')
    print(f'  Data: {data_root} ({n_samples} images, train = val, no augmentation)')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  Work dir: {cfg.work_dir}')
    print(f'  Max epochs: {cfg.train_cfg.max_epochs}')
    print(f'  Batch size: {bs}')
    print(f'  EMA momentum: {cfg.custom_hooks[0]["momentum"]}')
    print(f'  AMP: {args.amp}')
    print(f'  Resume: {args.resume}')
    print('=' * 60)

    runner = Runner.from_cfg(cfg)
    runner.test() if args.eval_only else runner.train()


if __name__ == '__main__':
    main()
