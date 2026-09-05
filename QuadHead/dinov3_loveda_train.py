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
from mmseg.models.decode_heads import UPerHead
from mmseg.models.decode_heads.decode_head import BaseDecodeHead

from transformers import DINOv3ViTModel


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

        for s in data.get('samples', []):
            if s.get('split') != self.split:
                continue
            if self.domain_filter is not None and s.get('domain') != self.domain_filter:
                continue

            data_list.append(dict(
                img_path=s['img_path'],
                seg_map_path=s['mask_path'],
                domain=s['domain'],
                domain_name=s['domain_name'],
            ))

        print(f"[UAVDatasetWithDomain] split='{self.split}' domain='{self.domain_filter}' | {len(data_list)} samples")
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
class OhemCELoss(nn.Module):
    def __init__(self, thresh=0.707, min_kept=210000, class_weight=None, loss_weight=1.0, ignore_index=0, **kwargs):
        super().__init__()
        self.thresh = thresh
        self.min_kept = min_kept
        self.loss_weight = loss_weight
        self.loss_name = 'loss_ohem_ce'
        self.ignore_index = ignore_index

        if class_weight is not None:
            self.register_buffer('class_weight', torch.tensor(class_weight, dtype=torch.float32))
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
                return pred.sum() * 0.0

            logp = logp[valid_mask]
            target = target[valid_mask]

        ce = -logp[torch.arange(target.numel(), device=target.device), target]
        num_pixels = ce.numel()

        if num_pixels <= self.min_kept:
            hard_mask = torch.ones_like(ce, dtype=torch.bool)
        else:
            topk_ce, _ = torch.topk(ce, k=self.min_kept, largest=True, sorted=False)
            min_threshold = topk_ce.min()
            threshold = max(self.thresh, min_threshold.item())
            hard_mask = ce >= threshold

        hard_ce = ce[hard_mask]
        if hard_ce.numel() == 0:
            hard_ce = ce

        if self.class_weight is not None:
            hard_target = target[hard_mask]
            hard_weight = self.class_weight[hard_target]
            loss = hard_ce * hard_weight
        else:
            loss = hard_ce

        return self.loss_weight * loss.mean()


@MODELS.register_module()
class SegBoundaryLoss(nn.Module):
    def __init__(self, boundary_width=1, loss_weight=1.0, ignore_index=0, hard_threshold=0.5, gamma=2.0, **kwargs):
        super().__init__()
        self.boundary_width = boundary_width
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.hard_threshold = hard_threshold
        self.loss_name = 'loss_boundary'
        self.gamma = gamma

    def _get_boundary(self, target):
        N, H, W = target.shape
        boundary = torch.zeros_like(target, dtype=torch.bool)

        diff_h = target[:, 1:, :] != target[:, :-1, :]

        boundary[:, 1:, :] |= diff_h
        boundary[:, :-1, :] |= diff_h

        diff_w = target[:, :, 1:] != target[:, :, :-1]

        boundary[:, :, 1:] |= diff_w
        boundary[:, :, :-1] |= diff_w

        diff_d1 = target[:, 1:, 1:] != target[:, :-1, :-1]

        boundary[:, 1:, 1:] |= diff_d1
        boundary[:, :-1, :-1] |= diff_d1

        diff_d2 = target[:, 1:, :-1] != target[:, :-1, 1:]

        boundary[:, 1:, :-1] |= diff_d2
        boundary[:, :-1, 1:] |= diff_d2

        if self.ignore_index is not None:
            boundary &= target != self.ignore_index

        if self.boundary_width > 1:
            x = boundary.float().unsqueeze(1)
            kernel_size = 2 * self.boundary_width + 1
            x = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=self.boundary_width)
            boundary = x.squeeze(1) > 0

            if self.ignore_index is not None:
                boundary &= target != self.ignore_index

        return boundary

    def forward(self, pred, target, **kwargs):
        if target.dim() == 4:
            target = target.squeeze(1)
        target = target.long()

        prob = F.softmax(pred, dim=1)
        N, C, H, W = pred.shape

        boundary = self._get_boundary(target)
        valid = target != self.ignore_index
        boundary &= valid

        if not boundary.any():
            return pred.sum() * 0.0

        pred_boundary = pred.permute(0, 2, 3, 1)[boundary]
        target_boundary = target[boundary]

        ce = F.cross_entropy(pred_boundary, target_boundary, reduction='none')

        target_prob = prob.permute(0, 2, 3, 1)[boundary].gather(
            1, target_boundary.unsqueeze(1)
        ).squeeze(1)

        hard_weight = torch.relu(
            (self.hard_threshold - target_prob) / max(self.hard_threshold, 1e-6)
        )
        hard_weight = hard_weight.pow(self.gamma).detach()

        loss = ce * (1.0 + hard_weight)
        loss = loss.mean()

        return self.loss_weight * loss


@MODELS.register_module()
class ForeBackLoss(nn.Module):
    def __init__(
        self, loss_weight=1.0, background_class=1, ignore_index=0, boundary_width=3, bg2fg_weight=0.25,
        boundary_weight=2.0, interior_weight=0.25, hard_threshold=0.25, eps=1e-6, gamma=2.0, **kwargs
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.bg2fg_weight = bg2fg_weight
        self.ignore_index = ignore_index
        self.boundary_width = boundary_width
        self.hard_threshold = hard_threshold
        self.boundary_weight = boundary_weight
        self.interior_weight = interior_weight
        self.background_class = background_class
        self.loss_name = 'loss_fg_bg'
        self.gamma = gamma
        self.eps = eps

    def _get_fg_bg_boundary(self, target):
        valid = target != self.ignore_index
        fg = (target != self.background_class) & valid

        boundary = torch.zeros_like(target, dtype=torch.bool)

        diff_h = fg[:, 1:, :] != fg[:, :-1, :]
        boundary[:, 1:, :] |= diff_h
        boundary[:, :-1, :] |= diff_h

        diff_w = fg[:, :, 1:] != fg[:, :, :-1]
        boundary[:, :, 1:] |= diff_w
        boundary[:, :, :-1] |= diff_w

        diff_d1 = fg[:, 1:, 1:] != fg[:, :-1, :-1]
        boundary[:, 1:, 1:] |= diff_d1
        boundary[:, :-1, :-1] |= diff_d1

        diff_d2 = fg[:, 1:, :-1] != fg[:, :-1, 1:]
        boundary[:, 1:, :-1] |= diff_d2
        boundary[:, :-1, 1:] |= diff_d2

        boundary &= fg

        if self.boundary_width > 1:
            x = boundary.float().unsqueeze(1)
            kernel_size = 2 * self.boundary_width + 1
            x = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=self.boundary_width)

            boundary = x.squeeze(1) > 0
            boundary &= fg

        return boundary

    def forward(self, pred, target, **kwargs):
        if target.dim() == 4:
            target = target.squeeze(1)
        target = target.long()

        valid = target != self.ignore_index
        fg_mask = valid & (target != self.background_class)
        bg_mask = valid & (target == self.background_class)

        if not valid.any():
            return pred.sum() * 0.0

        prob = F.softmax(pred, dim=1)
        p_bg = prob[:, self.background_class, :, :]
        p_fg = 1.0 - p_bg
    
        fg_loss_map = -torch.log((1.0 - p_bg).clamp(min=self.eps))
        fg_hard_weight = torch.relu((p_bg - self.hard_threshold) / (1.0 - self.hard_threshold)).pow(self.gamma)

        boundary = self._get_fg_bg_boundary(target)

        fg_spatial_weight = torch.full_like(p_bg, self.interior_weight)
        fg_spatial_weight[boundary] = self.boundary_weight

        fg_weight = (fg_spatial_weight * (1.0 + fg_hard_weight) * fg_mask.float())
        fg_denom = fg_weight.sum().clamp(min=self.eps)
        fg_loss = (fg_loss_map * fg_weight).sum() / fg_denom

        bg_loss_map = -torch.log(p_bg.clamp(min=self.eps))
        bg_hard_weight = torch.relu((p_fg - self.hard_threshold) / (1.0 - self.hard_threshold)).pow(self.gamma)

        bg_weight = (1.0 + bg_hard_weight) * bg_mask.float()
        bg_denom = bg_weight.sum().clamp(min=self.eps)
        bg_loss = (bg_loss_map * bg_weight).sum() / bg_denom

        loss = fg_loss + self.bg2fg_weight * bg_loss
        return self.loss_weight * loss


@MODELS.register_module()
class DINOv3ViTBackbone(nn.Module):
    def __init__( self, model_path='pretrain/dinov3-vitl16-pretrain-sat493m', out_indices=(5, 11, 17, 23), frozen=True, **kwargs):
        super().__init__()
        self.out_indices = tuple(out_indices)
        self.frozen = frozen

        print('=' * 70)
        print('  Loading DINOv3 ViT-L/16 SAT-493M')
        print(f'  Model: {model_path}')
        print(f'  Frozen: {self.frozen}')
        print(f'  Out indices: {self.out_indices}')
        print('=' * 70)

        self.model = DINOv3ViTModel.from_pretrained(model_path, local_files_only=True)

        if self.frozen:
            for param in self.model.parameters():
                param.requires_grad = False

            for i in range(18, 24):
                for param in self.model.layer[i].parameters():
                    param.requires_grad = True

            print('  Freeze: layer 0-17')
            print('  Train:  layer 18-23')

            self.model.eval()
            for i in range(18, 24):
                self.model.layer[i].train()

    def train(self, mode=True):
        super().train(mode)

        if self.frozen:
            self.model.eval()
    
            for i in range(18, 24):
                self.model.layer[i].train()

        return self

    def forward(self, x):
        outputs = self.model(
            pixel_values=x,
            output_hidden_states=True,
            return_dict=True
        )

        hidden_states = outputs.hidden_states

        outs = []
        H, W = x.shape[-2:]
        patch_h = H // 16
        patch_w = W // 16

        for idx in self.out_indices:
            feat = hidden_states[idx + 1]
            feat = feat[:, 5:, :]
            feat = feat.transpose(1, 2).contiguous()
            feat = feat.reshape(feat.shape[0], feat.shape[1], patch_h, patch_w)
            outs.append(feat)

        return tuple(outs)


@METRICS.register_module()
class LoveDAIoUMetric(BaseMetric):
    default_prefix = 'loveda'

    def __init__(self, ignore_index=0, num_classes=NUM_CLASSES, class_names=None, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.class_names = class_names or CLASS_NAMES
        self.ignore_index = ignore_index
        self.num_classes = num_classes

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

            self.results.append(dict(pred=pred, gt=gt))

    def compute_metrics(self, results):
        if not results:
            return dict(mIoU=0.0, aAcc=0.0)

        preds = np.concatenate([r['pred'].flatten() for r in results])
        gts = np.concatenate([r['gt'].flatten() for r in results])

        mask = gts != self.ignore_index
        preds, gts = preds[mask], gts[mask]

        cm = np.bincount(
            self.num_classes * gts + preds, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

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

        classwise = {}
        metrics = {}

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            classwise[self.class_names[c]] = float(iou[c])
            metrics[f'{self.class_names[c]}_IoU'] = round(float(iou[c]), 4)

        miou = float(valid_iou.mean())
        macc = float(valid_acc.mean())
        aacc = float((preds == gts).mean())

        metrics['mIoU'] = miou
        metrics['mAcc'] = macc
        metrics['aAcc'] = aacc

        print('\n' + '=' * 70)
        print('  LoveDA Class-wise IoU (%)')
        print('=' * 70)

        for name, value in classwise.items():
            print(f'  {name:<15} {value * 100:>10.2f}')

        print('-' * 70)
        print(f'  {"mIoU":<15} {miou * 100:>10.2f}')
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
            val = metrics.get(f'loveda/{name}', metrics.get(name, default))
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
    parser = argparse.ArgumentParser(description='DINOv3 SAT-493M + UPerNet LoveDA Training')
    parser.add_argument('--config', type=str, default='QuadHead/dinov3_loveda_config.py')
    parser.add_argument('--work-dir', type=str, default='QuadHead/work_dirs/dinov3_loveda')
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
    print('  DINOv3 ViT-L/16 SAT-493M + UPerNet')
    print('  LoveDA Only')
    print('  Backbone: FROZEN')
    print('  Train: domain=LoveDA, split=test')
    print('  Val:   domain=LoveDA, split=val')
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
