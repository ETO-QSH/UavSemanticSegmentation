import os
import sys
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
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet, ResnetBlocWithAttn

from mmengine.hooks import Hook
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.model import BaseModel
from mmengine.evaluator import BaseMetric
from mmengine.structures import PixelData
from mmengine.registry import MODELS, HOOKS

from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, METRICS
from mmseg.utils import register_all_modules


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
    def __init__(self, boundary_width=1, loss_weight=1.0, ignore_index=0, **kwargs):
        super().__init__()
        self.boundary_width = boundary_width
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.loss_name = 'loss_boundary'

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

        confidence_weight = 1.0 - target_prob
        confidence_weight = confidence_weight.detach()

        loss = ce * (1.0 + confidence_weight)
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
                gt = ds['gt_sem_seg']
                if not isinstance(gt, torch.Tensor):
                    gt = gt.data if hasattr(gt, 'data') else gt['data']
            else:
                pred = ds.pred_sem_seg.data
                gt = ds.gt_sem_seg.data

            if pred.dim() == 4:
                pred = pred.squeeze(0)

            if pred.dim() == 3 and pred.shape[0] == self.num_classes:
                pred = pred.argmax(dim=0)
            elif pred.dim() == 3 and pred.shape[0] == 1:
                pred = pred.squeeze(0)
            elif pred.dim() != 2:
                raise RuntimeError(f'Unexpected prediction shape: {tuple(pred.shape)}')

            if gt.dim() == 4:
                gt = gt.squeeze(0)

            if gt.dim() == 3 and gt.shape[0] == 1:
                gt = gt.squeeze(0)

            if gt.dim() != 2:
                raise RuntimeError(f'Unexpected GT shape: {tuple(gt.shape)}')

            pred = pred.detach().cpu().numpy().astype(np.int64)
            gt = gt.detach().cpu().numpy().astype(np.int64)

            if pred.shape != gt.shape:
                raise RuntimeError(f'Prediction/GT shape mismatch: pred={pred.shape}, gt={gt.shape}')

            self.results.append((pred, gt))

    def compute_metrics(self, results):
        if not results:
            return dict(mIoU=0.0, mAcc=0.0, aAcc=0.0)

        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

        for pred, gt in results:
            pred = pred.reshape(-1)
            gt = gt.reshape(-1)

            mask = gt != self.ignore_index
            pred = pred[mask]
            gt = gt[mask]

            valid = (pred >= 0) & (pred < self.num_classes) & (gt >= 0) & (gt < self.num_classes)
            pred = pred[valid]
            gt = gt[valid]

            cm += np.bincount(self.num_classes * gt + pred, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

        intersect = np.diag(cm)
        gt_counts = cm.sum(axis=1)
        pred_counts = cm.sum(axis=0)
        union = gt_counts + pred_counts - intersect

        iou = np.zeros(self.num_classes, dtype=np.float64)
        acc = np.zeros(self.num_classes, dtype=np.float64)

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue

            if gt_counts[c] == 0:
                iou[c] = 1.0 if pred_counts[c] == 0 else 0.0
                acc[c] = 1.0 if pred_counts[c] == 0 else 0.0
            else:
                iou[c] = intersect[c] / max(union[c], 1)
                acc[c] = intersect[c] / gt_counts[c]

        valid_classes = np.arange(self.num_classes) != self.ignore_index
        miou = float(iou[valid_classes].mean())
        macc = float(acc[valid_classes].mean())

        total_correct = intersect[valid_classes].sum()
        total_gt = gt_counts[valid_classes].sum()
        aacc = float(total_correct / total_gt) if total_gt > 0 else 0.0

        metrics = {}

        print('\n' + '=' * 70)
        print('  LoveDA Class-wise IoU (%)')
        print('=' * 70)

        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue

            name = self.class_names[c]
            metrics[f'{name}_IoU'] = round(float(iou[c]), 4)
            print(f'  {name:<15} {iou[c] * 100:>10.2f}')

        print('-' * 70)
        print(f'  {"mIoU":<15} {miou * 100:>10.2f}')
        print(f'  {"mAcc":<15} {macc * 100:>10.2f}')
        print(f'  {"aAcc":<15} {aacc * 100:>10.2f}')
        print('=' * 70 + '\n')

        metrics['mIoU'] = miou
        metrics['mAcc'] = macc
        metrics['aAcc'] = aacc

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


class DDPMFeatureExtractor(nn.Module):
    def __init__(self, model, n_timestep=2000):
        super().__init__()
        self.model = model
        self.n_timestep = n_timestep
        self.target_layers = {0: 'D1', 2: 'D2', 4: 'D3', 6: 'D4', 8: 'D5'}

        betas = self._cosine_beta_schedule(n_timestep)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))

    @staticmethod
    def _cosine_beta_schedule(timesteps, s=0.008):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)

        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-5, 0.999).float()

    def q_sample(self, x_start, t, noise):
        sqrt_alpha = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t]

        sqrt_alpha = sqrt_alpha.view(-1, 1, 1, 1)
        sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1, 1)

        return (sqrt_alpha * x_start + sqrt_one_minus * noise)

    def forward(self, image, timestep):
        noise = torch.randn_like(image)
        noisy_image = self.q_sample(image, timestep, noise)
        model_input = torch.cat([image, noisy_image], dim=1)

        t = self.model.noise_level_mlp(timestep)
        x = self.model.init_conv(model_input)

        features = {}
        for i in range(9):
            layer = self.model.downs[i]
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            if i in self.target_layers:
                features[self.target_layers[i]] = x
        return features


class DDPMProjection(nn.Module):
    def __init__(self):
        super().__init__()

        self.d12 = nn.Sequential(
            nn.Conv2d(256, 64, 1),
            nn.Conv2d(64, 64, 3, padding=1)
        )

        self.d3 = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.Conv2d(128, 128, 3, padding=1)
        )

        self.d4 = nn.Sequential(
            nn.Conv2d(512, 320, 1),
            nn.Conv2d(320, 320, 3, padding=1)
        )

        self.d5 = nn.Sequential(
            nn.Conv2d(512, 512, 1),
            nn.Conv2d(512, 512, 3, padding=1)
        )

    def forward(self, features):
        d1 = features['D1']
        d2 = features['D2']
        d3 = features['D3']
        d4 = features['D4']
        d5 = features['D5']

        d1 = F.avg_pool2d(d1, kernel_size=4, stride=4)
        d2 = F.avg_pool2d(d2, kernel_size=2, stride=2)

        d12 = torch.cat([d1, d2], dim=1)
        d12 = self.d12(d12)

        d3 = F.avg_pool2d(d3, 4, 4)
        d3 = self.d3(d3)

        d4 = F.avg_pool2d(d4, 4, 4)
        d4 = self.d4(d4)

        d5 = F.avg_pool2d(d5, 4, 4)
        d5 = self.d5(d5)   

        return {'D12': d12, 'D3': d3, 'D4': d4, 'D5': d5}


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=32):
        super().__init__()
        inner_dim = heads * dim_head

        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, query, context):
        b, c, h, w = query.shape

        q = query.flatten(2).transpose(1, 2)
        k = context.flatten(2).transpose(1, 2)
        v = context.flatten(2).transpose(1, 2)

        q = self.to_q(q)
        k = self.to_k(k)
        v = self.to_v(v)

        q = q.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, -1, self.heads, self.dim_head).transpose(1, 2)

        out = F.scaled_dot_product_attention(q, k, v)

        out = out.transpose(1, 2).contiguous()
        out = out.view(b, h * w, self.heads * self.dim_head)

        out = self.to_out(out)
        out = out.transpose(1, 2).reshape(b, c, h, w)

        return out


@MODELS.register_module()
class DDPMSegFormer(BaseModel):
    def __init__(
        self, data_preprocessor, backbone, decode_head, 
        cross_attention=None, ddpm=None, ddpm_timestep=None,
        train_cfg=None, test_cfg=None, init_cfg=None, **kwargs
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone = MODELS.build(backbone)
        self.decode_head = MODELS.build(decode_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.ddpm_cfg = ddpm or {}
        self.ddpm_timestep = ddpm_timestep if ddpm_timestep is not None else [0]

        if cross_attention is None:
            cross_attention = dict(heads=[8, 8, 8, 8], dim_head=32)

        heads = cross_attention['heads']
        dim_head = cross_attention.get('dim_head', 32)

        ddpm_model = UNet(
            in_channel=self.ddpm_cfg.get('in_channel', 3),
            out_channel=self.ddpm_cfg.get('out_channel', 3),
            inner_channel=self.ddpm_cfg.get('inner_channel', 128),
            channel_mults=self.ddpm_cfg.get('channel_mults', [1, 2, 4, 8, 8]),
            attn_res=self.ddpm_cfg.get('attn_res', [16]),
            res_blocks=self.ddpm_cfg.get('res_blocks', 2),
            dropout=self.ddpm_cfg.get('dropout', 0.2),
            image_size=self.ddpm_cfg.get('image_size', 256)
        )

        checkpoint_path = self.ddpm_cfg.get('checkpoint', None)

        if checkpoint_path is None:
            raise ValueError('DDPM checkpoint is not specified')

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        if 'model' in checkpoint:
            state_dict = checkpoint['model'].copy()

            if 'ema' in checkpoint:
                print('[DDPM] Loading adaptation checkpoint')
                print('[DDPM] Merging EMA weights into full model')

                ema_state = checkpoint['ema']

                ema_count = 0
                for key, value in ema_state.items():
                    if key in state_dict:
                        state_dict[key] = value
                        ema_count += 1

                print(f'[DDPM] EMA parameters merged: {ema_count}')

        elif 'params' in checkpoint:
            state_dict = checkpoint['params']
            print('[DDPM] Loading original DDPM params')

        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print('[DDPM] Loading state_dict')

        else:
            state_dict = checkpoint
            print('[DDPM] Loading direct state_dict')

        unet_state = {}

        for key, value in state_dict.items():
            if key.startswith('denoise_fn.'):
                key = key[len('denoise_fn.'):]
            elif key.startswith('module.'):
                key = key[len('module.'):]
            unet_state[key] = value

        result = ddpm_model.load_state_dict(unet_state, strict=True)

        print(f'[DDPM] Weight loading: {result}')

        self.ddpm_model = DDPMFeatureExtractor(ddpm_model, n_timestep=self.ddpm_cfg.get('n_timestep', 2000))

        for p in self.ddpm_model.parameters():
            p.requires_grad = False
            
        self.projection = DDPMProjection()

        self.attn1 = CrossAttention(64, 64, heads=heads[0], dim_head=dim_head)
        self.attn2 = CrossAttention(128, 128, heads=heads[1], dim_head=dim_head)
        self.attn3 = CrossAttention(320, 320, heads=heads[2], dim_head=dim_head)
        self.attn4 = CrossAttention(512, 512, heads=heads[3], dim_head=dim_head)

        self.fusion_norm1 = nn.BatchNorm2d(64)
        self.fusion_norm2 = nn.BatchNorm2d(128)
        self.fusion_norm3 = nn.BatchNorm2d(320)
        self.fusion_norm4 = nn.BatchNorm2d(512)

    def extract_feat(self, inputs):
        transformer_features = self.backbone(inputs)

        mean = inputs.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = inputs.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

        ddpm_inputs = inputs * std + mean
        ddpm_inputs = ddpm_inputs / 255.0
        ddpm_inputs = ddpm_inputs * 2.0 - 1.0

        ddpm_inputs = F.interpolate(ddpm_inputs, size=(256, 256), mode='bilinear', align_corners=False)

        ddpm_features_list = []

        with torch.inference_mode():
            for t in self.ddpm_timestep:
                timestep = torch.full((ddpm_inputs.shape[0],), t, device=ddpm_inputs.device, dtype=torch.long)
                ddpm_features_list.append(self.ddpm_model(ddpm_inputs, timestep))

        ddpm_features = {
            key: torch.stack([f[key] for f in ddpm_features_list], dim=0
            ).mean(dim=0) for key in ddpm_features_list[0]
        }

        projected = self.projection(ddpm_features)
        t1, t2, t3, t4 = transformer_features

        return (
            self.fusion_norm1(t1 + self.attn1(t1, projected['D12'])),
            self.fusion_norm2(t2 + self.attn2(t2, projected['D3'])),
            self.fusion_norm3(t3 + self.attn3(t3, projected['D4'])),
            self.fusion_norm4(t4 + self.attn4(t4, projected['D5']))
        )

    def extract_analysis_features(self, inputs):
        transformer_features = self.backbone(inputs)

        mean = inputs.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = inputs.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

        ddpm_inputs = inputs * std + mean
        ddpm_inputs = ddpm_inputs / 255.0
        ddpm_inputs = ddpm_inputs * 2.0 - 1.0

        ddpm_inputs = F.interpolate(ddpm_inputs, size=(256, 256), mode='bilinear', align_corners=False)

        ddpm_features_list = []

        with torch.inference_mode():
            for t in self.ddpm_timestep:
                timestep = torch.full((ddpm_inputs.shape[0],), t, device=ddpm_inputs.device, dtype=torch.long)
                ddpm_features_list.append(self.ddpm_model(ddpm_inputs, timestep))

        ddpm_features = {key: torch.stack([f[key] for f in ddpm_features_list], dim=0).mean(dim=0) for key in ddpm_features_list[0]}

        projected = self.projection(ddpm_features)
        t1, t2, t3, t4 = transformer_features

        fusion1 = self.fusion_norm1(t1 + self.attn1(t1, projected['D12']))
        fusion2 = self.fusion_norm2(t2 + self.attn2(t2, projected['D3']))
        fusion3 = self.fusion_norm3(t3 + self.attn3(t3, projected['D4']))
        fusion4 = self.fusion_norm4(t4 + self.attn4(t4, projected['D5']))

        return {
            'D12': projected['D12'], 'D3': projected['D3'], 'D4': projected['D4'], 'D5': projected['D5'],
            'T1': t1, 'T2': t2, 'T3': t3, 'T4': t4,
            'Fusion1': fusion1, 'Fusion2': fusion2, 'Fusion3': fusion3, 'Fusion4': fusion4
        }

    def loss(self, inputs, data_samples):
        x = self.extract_feat(inputs)
        losses = self.decode_head.loss(x, data_samples, self.train_cfg)
        return losses

    def predict(self, inputs, data_samples):
        x = self.extract_feat(inputs)
        batch_img_metas = [sample.metainfo for sample in data_samples]
        seg_logits = self.decode_head.predict(x, batch_img_metas, self.test_cfg)

        results = []
        for i, logits in enumerate(seg_logits):
            data_sample = data_samples[i].clone()
            data_sample.pred_sem_seg = PixelData(data=logits)
            results.append(data_sample)

        return results

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self.decode_head.forward(self.extract_feat(inputs))
        else:
            raise RuntimeError(f'Invalid mode: {mode}')


def main():
    parser = argparse.ArgumentParser(description='DDPM-SegFormer-B5 LoveDA Training')
    parser.add_argument('--config', type=str, default='DDPM-SegFormer/ddpm_sf5_config.py')
    parser.add_argument('--work-dir', type=str, default='DDPM-SegFormer/work_dirs/ddpm_sf5_loveda')
    parser.add_argument('--load-from', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--tta', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    cfg.model.type = 'DDPMSegFormer'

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
    print('  DDPM-SegFormer-B5 - LoveDA Only')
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

    if args.eval_only:
        if args.tta:
            cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
            cfg.tta_model.module = cfg.model
            cfg.model = cfg.tta_model
        runner.test()
    else:
        runner.train()


if __name__ == '__main__':
    main()
