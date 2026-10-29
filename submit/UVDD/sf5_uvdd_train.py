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
from mmengine.model import BaseModel
from mmengine.evaluator import BaseMetric
from mmengine.registry import MODELS, HOOKS

from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, METRICS
from mmseg.utils import register_all_modules
from mmseg.models.decode_heads import FCNHead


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
class UAVDatasetWithDomain(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, json_path=None, split='train', domain_filter=None, **kwargs):
        self.reduce_zero_label = kwargs.get('reduce_zero_label', False)
        self.domain_filter = domain_filter
        self.json_path = json_path
        self.split = split
        super().__init__(img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        data_list = []

        splits = self.split.split('^')

        domain_map = {
            0: 'uvdd',
            1: 'loveda',
        }

        domain_filter = domain_map.get(self.domain_filter, self.domain_filter)

        for s in data.get('samples', []):
            if s.get('split') not in splits:
                continue
            if domain_filter is not None and s.get('domain') != domain_filter:
                continue

            data_list.append(dict(
                img_path=s['image'],
                seg_map_path=s['mask'],
                domain=s['domain'],
            ))

        print(f"[UAVDatasetWithDomain] split='{self.split}' domain='{domain_filter}' | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = self.reduce_zero_label
        return self.pipeline(data_info)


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


@MODELS.register_module()
class SegBoundaryLoss(nn.Module):
    def __init__(self, boundary_width=1, loss_weight=0.1, ignore_index=0, hard_threshold=0.5, gamma=2.0, **kwargs):
        super().__init__()
        self.boundary_width = boundary_width
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.hard_threshold = hard_threshold
        self.loss_name = 'loss_boundary'
        self.gamma = gamma

    def _get_boundary(self, target):
        N, H, W = target.shape
        valid = target != self.ignore_index
        boundary = torch.zeros_like(target, dtype=torch.bool)

        valid_h = valid[:, 1:, :] & valid[:, :-1, :]
        diff_h = (target[:, 1:, :] != target[:, :-1, :]) & valid_h
        boundary[:, 1:, :] |= diff_h
        boundary[:, :-1, :] |= diff_h

        valid_w = valid[:, :, 1:] & valid[:, :, :-1]
        diff_w = (target[:, :, 1:] != target[:, :, :-1]) & valid_w
        boundary[:, :, 1:] |= diff_w
        boundary[:, :, :-1] |= diff_w

        valid_d1 = valid[:, 1:, 1:] & valid[:, :-1, :-1]
        diff_d1 = (target[:, 1:, 1:] != target[:, :-1, :-1]) & valid_d1
        boundary[:, 1:, 1:] |= diff_d1
        boundary[:, :-1, :-1] |= diff_d1

        valid_d2 = valid[:, 1:, :-1] & valid[:, :-1, 1:]
        diff_d2 = (target[:, 1:, :-1] != target[:, :-1, 1:]) & valid_d2
        boundary[:, 1:, :-1] |= diff_d2
        boundary[:, :-1, 1:] |= diff_d2

        if self.boundary_width > 1:
            x = boundary.float().unsqueeze(1)
            kernel_size = 2 * self.boundary_width + 1
            x = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=self.boundary_width)
            boundary = x.squeeze(1) > 0
            boundary &= valid

        return boundary

    def forward(self, pred, target, **kwargs):
        if target.dim() == 4:
            target = target.squeeze(1)

        target = target.long()

        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)

        prob = F.softmax(pred, dim=1)

        boundary = self._get_boundary(target)
        valid = target != self.ignore_index
        boundary &= valid

        if not boundary.any():
            return pred.sum() * 0.0

        pred_boundary = pred.permute(0, 2, 3, 1)[boundary]
        target_boundary = target[boundary]

        ce = F.cross_entropy(pred_boundary, target_boundary, reduction='none')

        target_prob = prob.permute(0, 2, 3, 1)[boundary].gather(1, target_boundary.unsqueeze(1)).squeeze(1)

        hard_weight = torch.relu((self.hard_threshold - target_prob) / max(self.hard_threshold, 1e-6))
        hard_weight = hard_weight.pow(self.gamma).detach()

        loss = ce * (1.0 + hard_weight)

        return self.loss_weight * loss.mean()


@MODELS.register_module()
class SmallRegionDiceLoss(nn.Module):
    def __init__(self, rare_classes=(8,), patch_size=128, max_patches=4, loss_weight=0.1, ignore_index=0, eps=1.0, **kwargs):
        super().__init__()
        self.rare_classes = tuple(rare_classes)
        self.loss_name = 'loss_small_dice'
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, pred, target, **kwargs):
        if target.dim() == 4:
            target = target.squeeze(1)

        target = target.long()

        if pred.shape[-2:] != target.shape[-2:]:
            pred = F.interpolate(pred, size=target.shape[-2:], mode='bilinear', align_corners=False)

        prob = F.softmax(pred, dim=1)
        B, C, H, W = prob.shape
        p = self.patch_size

        losses = []
        for b in range(B):
            for c in self.rare_classes:
                if c >= C:
                    continue

                mask = target[b] == c
                if not mask.any():
                    continue

                ys, xs = torch.nonzero(mask, as_tuple=True)
                pick = torch.randperm(ys.numel(), device=ys.device)[:self.max_patches]

                for j in pick.tolist():
                    y0 = min(max(int(ys[j]) - p // 2, 0), max(H - p, 0))
                    x0 = min(max(int(xs[j]) - p // 2, 0), max(W - p, 0))

                    patch_pred = prob[b, c, y0:y0 + p, x0:x0 + p]
                    patch_gt = (target[b, y0:y0 + p, x0:x0 + p] == c).float()

                    inter = (patch_pred * patch_gt).sum()
                    union = patch_pred.sum() + patch_gt.sum()
                    losses.append(1 - (2 * inter + self.eps) / (union + self.eps))

        if not losses:
            return pred.sum() * 0.0

        return self.loss_weight * torch.stack(losses).mean()


@METRICS.register_module()
class UVDDIoUMetric(BaseMetric):
    default_prefix = 'uvdd'

    def __init__(self, ignore_index=0, num_classes=NUM_CLASSES, class_names=None, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.class_names = class_names or CLASS_NAMES
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            if isinstance(ds, dict):
                pred = ds['pred_sem_seg']
                if not isinstance(pred, torch.Tensor):
                    pred = pred.data if hasattr(pred, 'data') else pred['data']
                pred = pred.squeeze().cpu().numpy()

                gt = ds['gt_sem_seg']
                if not isinstance(gt, torch.Tensor):
                    gt = gt.data if hasattr(gt, 'data') else gt['data']
                gt = gt.squeeze().cpu().numpy()
            else:
                pred = ds.pred_sem_seg.data.squeeze().cpu().numpy()
                gt = ds.gt_sem_seg.data.squeeze().cpu().numpy()

            mask = gt != self.ignore_index
            pred = pred[mask].astype(np.int64, copy=False)
            gt = gt[mask].astype(np.int64, copy=False)

            if pred.size == 0:
                continue

            valid = (pred >= 0) & (pred < self.num_classes) & (gt >= 0) & (gt < self.num_classes)
            pred = pred[valid]
            gt = gt[valid]

            cm = np.bincount(self.num_classes * gt + pred, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
            self.confusion_matrix += cm

        self.results.append(None)

    def compute_metrics(self, results):
        cm = self.confusion_matrix

        if cm.sum() == 0:
            return dict(mIoU=0.0, aAcc=0.0)

        intersect = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersect
        iou = intersect / (union + 1e-10)

        gt_counts = cm.sum(axis=1)
        pred_counts = cm.sum(axis=0)

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            if gt_counts[c] == 0:
                iou[c] = 1.0 if pred_counts[c] == 0 else 0.0

        valid_iou = iou[np.arange(self.num_classes) != self.ignore_index]

        acc = intersect / (gt_counts + 1e-10)

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            if gt_counts[c] == 0:
                acc[c] = 1.0 if pred_counts[c] == 0 else 0.0

        valid_acc = acc[np.arange(self.num_classes) != self.ignore_index]

        total_pixels = cm.sum()
        correct_pixels = intersect.sum()
        aacc = float(correct_pixels / (total_pixels + 1e-10))

        classwise = {}
        metrics = {}

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            classwise[self.class_names[c]] = float(iou[c])
            metrics[f'{self.class_names[c]}_IoU'] = round(float(iou[c]), 4)

        miou = float(valid_iou.mean())
        macc = float(valid_acc.mean())

        metrics['mIoU'] = miou
        metrics['mAcc'] = macc
        metrics['aAcc'] = aacc

        print('\n' + '=' * 70)
        print('  UVDD Class-wise IoU (%)')
        print('=' * 70)

        for name, value in classwise.items():
            print(f'  {name:<15} {value * 100:>10.2f}')

        print('-' * 70)
        print(f'  {"mIoU":<15} {miou * 100:>10.2f}')
        print(f'  {"mAcc":<15} {macc * 100:>10.2f}')
        print(f'  {"aAcc":<15} {aacc * 100:>10.2f}')
        print('=' * 70 + '\n')

        return metrics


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

        def get_metric(name, default=None):
            val = metrics.get(f'uvdd/{name}', metrics.get(name, default))
            if isinstance(val, torch.Tensor):
                val = val.item()
            return val

        raw_miou = get_metric('mIoU', 0.0)
        miou_pct = float(raw_miou) * 100.0

        epoch = runner.epoch
        self.history['Epochs'].setdefault(str(epoch), {})

        for k in ['mIoU', 'aAcc', 'mAcc']:
            val = get_metric(k, None)
            if val is not None:
                self.history['Epochs'][str(epoch)][k.lower()] = round(float(val) * 100.0, 2)

        self._save()

        ckpt_path = os.path.join(runner.work_dir, f'epoch_{epoch}.pth')

        if miou_pct < self.keep_line:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                runner.logger.info(f'[Checkpoint] mIoU={miou_pct:.2f}% < {self.keep_line}%, deleted {ckpt_path}')
        else:
            runner.logger.info(f'[Checkpoint] mIoU={miou_pct:.2f}% >= {self.keep_line}%, keeping {ckpt_path}')

        if miou_pct >= self.stop_miou:
            runner.logger.info(f'[EarlyStop] mIoU={miou_pct:.4f}% >= {self.stop_miou:.4f}%, stopping training.')
            runner.train_loop._max_epochs = runner.epoch

    def _save(self):
        with open(self._json_path_final, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description='SegFormer-B5 UVDD Training')
    parser.add_argument('--config', type=str, default='submit/UVDD/sf5_uvdd_config.py')
    parser.add_argument('--work-dir', type=str, default='submit/work_dirs/segformer_uvdd')
    parser.add_argument('--load-from', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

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
    print('  SegFormer-B5 UVDD - UVDD Only')
    print('  Train: domain=UVDD, split=train')
    print('  Val:   domain=UVDD, split=val')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  Work dir: {cfg.work_dir}')
    print(f'  Max epochs: {cfg.train_cfg.max_epochs}')
    print(f'  Batch size: {cfg.train_dataloader.batch_size}')
    print(f'  AMP: {args.amp}')
    print(f'  Resume: {args.resume}')
    print('=' * 60)

    runner = Runner.from_cfg(cfg)
    runner.test() if args.eval_only else runner.train()


if __name__ == '__main__':
    main()
    