import os
import re
import sys
import json
import math
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')
from utils.unet import UNet, ResnetBlocWithAttn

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
DDPM_DIR = Path('submit/work_dirs/ddpm_pretrained')


def find_best_checkpoint(directory):
    candidates = []

    for path in directory.glob('*.pth'):
        if re.match(r'^best.*\.pth$', path.name):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"未找到 best checkpoint: {directory}")

    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    print(f"[Find] {directory}")
    for path in candidates:
        print(f"  {path.name}")

    return candidates[0]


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


@METRICS.register_module()
class LoveDAIoUMetric(BaseMetric):
    default_prefix = 'loveda'

    def __init__(self, ignore_index=0, num_classes=NUM_CLASSES, class_names=None, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.class_names = class_names or CLASS_NAMES
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.prior_fg_inter = 0
        self.prior_fg_union = 0
        self.prior_bg_inter = 0
        self.prior_bg_union = 0
        self.prior_valid_px = 0
        self.prior_total_px = 0

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            if isinstance(ds, dict):
                pred = ds['pred_sem_seg']
                if not isinstance(pred, torch.Tensor):
                    pred = pred.data if hasattr(pred, 'data') else pred['data']
                gt = ds['gt_sem_seg']
                if not isinstance(gt, torch.Tensor):
                    gt = gt.data if hasattr(gt, 'data') else gt['data']
                prior_logits = ds.get('prior_logits', None)
                if prior_logits is not None and not isinstance(prior_logits, torch.Tensor):
                    prior_logits = prior_logits.data if hasattr(prior_logits, 'data') else prior_logits['data']
            else:
                pred = ds.pred_sem_seg.data
                gt = ds.gt_sem_seg.data
                prior_logits = getattr(ds, 'prior_logits', None)
                if prior_logits is not None:
                    prior_logits = prior_logits.data if hasattr(prior_logits, 'data') else prior_logits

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

            if pred.shape != gt.shape:
                raise RuntimeError(f'Prediction/GT shape mismatch: pred={tuple(pred.shape)}, gt={tuple(gt.shape)}')

            if prior_logits is not None:
                if prior_logits.dim() == 4:
                    prior_logits = prior_logits.squeeze(0)

                if prior_logits.dim() == 3 and prior_logits.shape[0] == 1:
                    prior_logits = prior_logits.squeeze(0)

                if prior_logits.dim() != 2:
                    raise RuntimeError(f'Unexpected PriorLogits shape: {tuple(prior_logits.shape)}')

                if prior_logits.shape != gt.shape:
                    prior_logits = F.interpolate(
                        prior_logits.unsqueeze(0).unsqueeze(0).float(),
                        size=gt.shape,
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0)

                prior_pred = (torch.sigmoid(prior_logits) > 0.5).detach().cpu().numpy().astype(np.int64)
            else:
                prior_pred = None

            pred = pred.detach().cpu().numpy().astype(np.int64)
            gt = gt.detach().cpu().numpy().astype(np.int64)

            pred = pred.reshape(-1)
            gt = gt.reshape(-1)

            valid = (gt != self.ignore_index) & (pred >= 0) & (pred < self.num_classes) & (gt >= 0) & (gt < self.num_classes)
            
            self.prior_total_px += int(gt.size)
            self.prior_valid_px += int(valid.sum())

            if valid.any():
                self.confusion_matrix += np.bincount(
                    self.num_classes * gt[valid] + pred[valid],
                    minlength=self.num_classes ** 2
                ).reshape(self.num_classes, self.num_classes)

                if prior_pred is not None:
                    prior_pred = prior_pred.reshape(-1)[valid]

                    fg_pred = prior_pred == 1
                    fg_gt = gt[valid] != 1
                    bg_pred = prior_pred == 0
                    bg_gt = gt[valid] == 1

                    self.prior_fg_inter += np.logical_and(fg_pred, fg_gt).sum()
                    self.prior_fg_union += np.logical_or(fg_pred, fg_gt).sum()
                    self.prior_bg_inter += np.logical_and(bg_pred, bg_gt).sum()
                    self.prior_bg_union += np.logical_or(bg_pred, bg_gt).sum()

        self.results.append(None)

    def compute_metrics(self, results):
        cm = self.confusion_matrix

        if cm.sum() == 0:
            return dict(mIoU=0.0, mAcc=0.0, aAcc=0.0, pIoU=0.0)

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

        prior_fg_iou = float(self.prior_fg_inter / max(self.prior_fg_union, 1))
        prior_bg_iou = float(self.prior_bg_inter / max(self.prior_bg_union, 1))

        valid_ratio = self.prior_valid_px / max(self.prior_total_px, 1)
        piou = valid_ratio * (prior_fg_iou + prior_bg_iou) / 2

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
        print(f'  {"pIoU":<15} {piou * 100:>10.2f}')
        print('=' * 70 + '\n')

        metrics['mIoU'] = miou
        metrics['mAcc'] = macc
        metrics['aAcc'] = aacc
        metrics['pIoU'] = piou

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


@HOOKS.register_module()
class FreezeDDPMPriorHook(Hook):
    priority = 'HIGH'

    def __init__(self, train_epochs=1):
        self.train_epochs = train_epochs

    def _freeze(self, runner):
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module

        for p in model.prior_fusion.parameters():
            p.requires_grad = False
        
        for p in model.prior_head.parameters():
            p.requires_grad = False
        
        model.prior_fusion.eval()
        model.prior_head.eval()
        model.prior_frozen = True

        runner.logger.info(f'[DDPM-Prior] Frozen after {self.train_epochs} epoch(s).')

    def before_train_epoch(self, runner):
        epoch = runner.epoch + 1

        if epoch > self.train_epochs:
            model = runner.model
            if hasattr(model, 'module'):
                model = model.module

            if not model.prior_frozen:
                self._freeze(runner)

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1

        if epoch >= self.train_epochs:
            model = runner.model
            if hasattr(model, 'module'):
                model = model.module

            if not model.prior_frozen:
                self._freeze(runner)


class DDPMFeatureExtractor(nn.Module):
    def __init__(self, model, n_timestep=2000):
        super().__init__()
        self.model = model
        self.n_timestep = n_timestep
        self.target_layers = [2, 5, 8, 11]

        timesteps = torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + 8e-3
        alphas = timesteps / (1 + 8e-3) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)

        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        self.register_buffer('sqrt_alphas_cumprod_prev', torch.sqrt(alphas_cumprod_prev.float()))

    def get_noise_level(self, timestep, batch_size, device):
        low = self.sqrt_alphas_cumprod_prev[timestep - 1]
        high = self.sqrt_alphas_cumprod_prev[timestep]
        noise_level = torch.rand(batch_size, device=device, dtype=low.dtype)
        noise_level = low.to(device) + (high.to(device) - low.to(device)) * noise_level
        return noise_level

    def q_sample(self, x_start, noise_level, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        noise_level = noise_level.to(x_start.dtype)
        return noise_level * x_start + (1.0 - noise_level ** 2).sqrt() * noise

    def forward(self, image, timestep):
        noise_level = self.get_noise_level(timestep, image.shape[0], image.device)
        noise = torch.randn_like(image)
        noisy_image = self.q_sample(image, noise_level, noise)

        x = self.model.init_conv(noisy_image)
        t = self.model.noise_level_mlp(noise_level.to(image.dtype))

        feats = [x]
        decoder_features = []

        for layer in self.model.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)

        x = self.model.mid[0](x, t)
        x = self.model.mid[1](x, t)

        for layer in self.model.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat((x, feats.pop()), dim=1), t)
                decoder_features.append(x)
            else:
                x = layer(x)

        decoder_features = list(reversed(decoder_features))

        features = {
            'D1': decoder_features[self.target_layers[0]],
            'D2': decoder_features[self.target_layers[1]],
            'D3': decoder_features[self.target_layers[2]],
            'D4': decoder_features[self.target_layers[3]]
        }

        return features, decoder_features[0]


class PriorFusionNet(nn.Module):
    def __init__(self, channels=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, p50, p100):
        avg = (p50 + p100) * 0.5
        delta = self.net(torch.cat([p50, p100], dim=1))
        return avg + self.scale * delta


class MultiScalePriorInjection(nn.Module):
    def __init__(self, in_channels=128, out_channels=(64, 128, 320, 512)):
        super().__init__()

        self.inject1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[0], 3, stride=1, padding=1, bias=False), 
            nn.BatchNorm2d(out_channels[0]), nn.GELU()
        )
        self.inject2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[1], 3, stride=2, padding=1, bias=False), 
            nn.BatchNorm2d(out_channels[1]), nn.GELU()
        )
        self.inject3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[2], 5, stride=4, padding=2, bias=False), 
            nn.BatchNorm2d(out_channels[2]), nn.GELU()
        )
        self.inject4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[3], 7, stride=8, padding=3, bias=False), 
            nn.BatchNorm2d(out_channels[3]), nn.GELU()
        )

        self.scale1 = nn.Parameter(torch.tensor(0.1))
        self.scale2 = nn.Parameter(torch.tensor(0.1))
        self.scale3 = nn.Parameter(torch.tensor(0.1))
        self.scale4 = nn.Parameter(torch.tensor(0.1))

    def forward(self, prior_feature, fusion1, fusion2, fusion3, fusion4):
        prior1 = self.inject1(prior_feature)
        prior2 = self.inject2(prior_feature)
        prior3 = self.inject3(prior_feature)
        prior4 = self.inject4(prior_feature)

        fusion1 = fusion1 + self.scale1 * prior1
        fusion2 = fusion2 + self.scale2 * prior2
        fusion3 = fusion3 + self.scale3 * prior3
        fusion4 = fusion4 + self.scale4 * prior4

        return fusion1, fusion2, fusion3, fusion4


class LocalCrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, embed_dim=None, num_heads=8):
        super().__init__()

        if embed_dim is None:
            embed_dim = query_dim

        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim={embed_dim} must be divisible by num_heads={num_heads}')

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Conv2d(query_dim, embed_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(embed_dim, query_dim, kernel_size=1, bias=False)

    def forward_local(self, query, key_value, window_size=3, chunk_rows=8):
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)

        b, d, h, w = q.shape

        if k.shape[-2:] != (h, w) or v.shape[-2:] != (h, w):
            raise ValueError(f'Local CA spatial mismatch: query={query.shape[-2:]}, key={k.shape[-2:]}, value={v.shape[-2:]}')

        if window_size % 2 == 0:
            raise ValueError(f'window_size={window_size} must be odd')

        pad = window_size // 2
        k = F.pad(k, (pad, pad, pad, pad))
        v = F.pad(v, (pad, pad, pad, pad))

        fused_output = torch.empty_like(q)

        for row_start in range(0, h, chunk_rows):
            row_end = min(row_start + chunk_rows, h)
            rows = row_end - row_start

            q_chunk = q[:, :, row_start:row_end, :]
            k_start = row_start
            k_end = row_end + 2 * pad
            k_chunk = k[:, :, k_start:k_end, :]
            v_chunk = v[:, :, k_start:k_end, :]

            k_windows = F.unfold(k_chunk, kernel_size=window_size, stride=1)
            v_windows = F.unfold(v_chunk, kernel_size=window_size, stride=1)

            n = rows * w

            k_windows = k_windows.view(b, self.num_heads, self.head_dim, window_size * window_size, n)
            v_windows = v_windows.view(b, self.num_heads, self.head_dim, window_size * window_size, n)

            q_chunk = q_chunk.permute(0, 2, 3, 1).contiguous().view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

            k_windows = k_windows.permute(0, 1, 4, 3, 2).contiguous()
            v_windows = v_windows.permute(0, 1, 4, 3, 2).contiguous()

            attention = torch.matmul(q_chunk.unsqueeze(-2), k_windows.transpose(-1, -2)).squeeze(-2) / np.sqrt(self.head_dim)
            attention = torch.softmax(attention, dim=-1)

            fused_chunk = torch.matmul(attention.unsqueeze(-2), v_windows).squeeze(-2)
            fused_chunk = fused_chunk.permute(0, 2, 1, 3).contiguous().view(b, rows, w, d).permute(0, 3, 1, 2).contiguous()

            fused_output[:, :, row_start:row_end, :] = self.out_proj(fused_chunk)

            del q_chunk, k_chunk, v_chunk, k_windows, v_windows, attention, fused_chunk

        return query + fused_output


@MODELS.register_module()
class DDPMSegFormer(BaseModel):
    def __init__(
        self, data_preprocessor, backbone, decode_head, 
        cross_attention=None, ddpm=None, ddpm_timestep=None, suppress_weight=0,
        train_cfg=None, test_cfg=None, init_cfg=None, **kwargs
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone = MODELS.build(backbone)
        self.decode_head = MODELS.build(decode_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.ddpm_cfg = ddpm or {}
        self.ddpm_timestep = ddpm_timestep if ddpm_timestep is not None else [50, 100]
        self.ddpm_timestep_count = len(self.ddpm_timestep)
        self.ddpm_size = self.ddpm_cfg.get('image_size', 256)
        self.suppress_weight = suppress_weight

        if cross_attention is None:
            cross_attention = dict(heads=[8, 8, 8, 8])

        heads = cross_attention['heads']

        ddpm_model = UNet(
            in_channel=self.ddpm_cfg.get('in_channel', 3),
            out_channel=self.ddpm_cfg.get('out_channel', 3),
            inner_channel=self.ddpm_cfg.get('inner_channel', 128),
            norm_groups=self.ddpm_cfg.get('norm_groups', 32),
            channel_mults=self.ddpm_cfg.get('channel_mults', [1, 2, 4, 8, 8]),
            attn_res=self.ddpm_cfg.get('attn_res', [16]),
            res_blocks=self.ddpm_cfg.get('res_blocks', 2),
            dropout=self.ddpm_cfg.get('dropout', 0.0),
            with_noise_level_emb=self.ddpm_cfg.get('with_noise_level_emb', True),
            image_size=self.ddpm_size
        )

        checkpoint_path = self.ddpm_cfg.get('checkpoint', None)

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            state_dict = checkpoint['state_dict']

            unet_state = {}

            for name, param in state_dict.items():
                if not torch.is_tensor(param):
                    continue

                name = name.removeprefix('module.')

                if name.startswith('unet.'):
                    unet_state[name[len('unet.'):]] = param

            if not unet_state:
                raise RuntimeError('Checkpoint 中未找到 unet 参数')

            print(f'[DDPM] Loading best U-Net: {len(unet_state)} keys')
            print(f'[DDPM] Best noise_loss: {checkpoint.get("best_noise_loss", "N/A")}')

            result = ddpm_model.load_state_dict(unet_state, strict=True)

            print(f'[DDPM] Weight loading: {result}')
            
        else:
            print('[DDPM] No external checkpoint, waiting for DPSFUP-Net checkpoint')

        print(f'[DDPM] Size: {self.ddpm_size} | timesteps={self.ddpm_timestep}')

        self.ddpm_model = DDPMFeatureExtractor(ddpm_model, n_timestep=self.ddpm_cfg.get('n_timestep', 2000))

        for p in self.ddpm_model.parameters():
            p.requires_grad = False

        self.ddpm_model.eval()

        ddpm_channels = {'D1': 128, 'D2': 256, 'D3': 512, 'D4': 1024}

        self.ddpm_timestep_fusion = nn.ModuleDict({
            key: nn.Sequential(nn.Conv2d(channels * self.ddpm_timestep_count, channels, 3, padding=1, bias=False), 
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True)) for key, channels in ddpm_channels.items()
        })

        self.prior_fusion = PriorFusionNet(128)
        self.prior_head = nn.Conv2d(128, 1, 1)

        self.prior_injection = MultiScalePriorInjection(in_channels=128, out_channels=(64, 128, 320, 512))

        for p in self.prior_fusion.parameters():
            p.requires_grad = True

        for p in self.prior_head.parameters():
            p.requires_grad = True

        self.prior_fusion.train()
        self.prior_head.train()

        self.prior_frozen = False

        print('[DDPM-Prior] Initialized randomly and will be trained for 3 epochs.')

        self.attn1 = LocalCrossAttention(64, 128, embed_dim=64, num_heads=heads[0])
        self.attn2 = LocalCrossAttention(128, 256, embed_dim=128, num_heads=heads[1])
        self.attn3 = LocalCrossAttention(320, 512, embed_dim=320, num_heads=heads[2])
        self.attn4 = LocalCrossAttention(512, 1024, embed_dim=512, num_heads=heads[3])

        self.fusion_norm1 = nn.BatchNorm2d(64)
        self.fusion_norm2 = nn.BatchNorm2d(128)
        self.fusion_norm3 = nn.BatchNorm2d(320)
        self.fusion_norm4 = nn.BatchNorm2d(512)

    def _extract_ddpm_features(self, inputs):
        mean = inputs.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = inputs.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

        ddpm_inputs = inputs * std + mean
        ddpm_inputs = ddpm_inputs[:, [2, 1, 0], :, :]
        ddpm_inputs = ddpm_inputs / 127.5 - 1.0
        ddpm_inputs = F.interpolate(ddpm_inputs, size=(self.ddpm_size, self.ddpm_size), mode='bilinear', align_corners=False)

        ddpm_features_list = []
        prior_features_list = []

        with torch.no_grad():
            self.ddpm_model.eval()
            for t in self.ddpm_timestep:
                timestep = torch.full((ddpm_inputs.shape[0],), t, device=ddpm_inputs.device, dtype=torch.long)
                ddpm_features, prior_feature = self.ddpm_model(ddpm_inputs, timestep)
                ddpm_features_list.append(ddpm_features)
                prior_features_list.append(prior_feature)

        ddpm_features = {key: self.ddpm_timestep_fusion[key](torch.cat([f[key] for f in ddpm_features_list], dim=1)) for key in ddpm_features_list[0]}

        return ddpm_features, prior_features_list

    def extract_feat(self, inputs):
        transformer_features = self.backbone(inputs)
        ddpm_features, prior_features = self._extract_ddpm_features(inputs)

        t1, t2, t3, t4 = transformer_features

        fusion1 = self.attn1.forward_local(t1, ddpm_features['D1'], window_size=15, chunk_rows=8)
        fusion2 = self.attn2.forward_local(t2, ddpm_features['D2'], window_size=15, chunk_rows=8)
        fusion3 = self.attn3.forward_local(t3, ddpm_features['D3'], window_size=15, chunk_rows=8)
        fusion4 = self.attn4.forward_local(t4, ddpm_features['D4'], window_size=15, chunk_rows=8)
        
        prior_feature = self.prior_fusion(prior_features[0], prior_features[1])

        fusion1, fusion2, fusion3, fusion4 = self.prior_injection(prior_feature, fusion1, fusion2, fusion3, fusion4)

        self._last_prior_feature = prior_feature
        self._last_logits = self.prior_head(prior_feature)

        return (
            self.fusion_norm1(fusion1),
            self.fusion_norm2(fusion2),
            self.fusion_norm3(fusion3),
            self.fusion_norm4(fusion4)
        )

    def extract_analysis_features(self, inputs):
        transformer_features = self.backbone(inputs)
        ddpm_features, prior_features = self._extract_ddpm_features(inputs)

        t1, t2, t3, t4 = transformer_features

        fusion1 = self.attn1.forward_local(t1, ddpm_features['D1'], window_size=15, chunk_rows=8)
        fusion2 = self.attn2.forward_local(t2, ddpm_features['D2'], window_size=15, chunk_rows=8)
        fusion3 = self.attn3.forward_local(t3, ddpm_features['D3'], window_size=15, chunk_rows=8)
        fusion4 = self.attn4.forward_local(t4, ddpm_features['D4'], window_size=15, chunk_rows=8)

        prior_feature = self.prior_fusion(prior_features[0], prior_features[1])
        prior_logits = self.prior_head(prior_feature)

        fusion1, fusion2, fusion3, fusion4 = self.prior_injection(prior_feature, fusion1, fusion2, fusion3, fusion4)

        return {
            'D1': ddpm_features['D1'], 'D2': ddpm_features['D2'], 
            'D3': ddpm_features['D3'], 'D4': ddpm_features['D4'],
            'T1': t1, 'T2': t2, 'T3': t3, 'T4': t4,
            'Fusion1': self.fusion_norm1(fusion1), 
            'Fusion2': self.fusion_norm2(fusion2), 
            'Fusion3': self.fusion_norm3(fusion3), 
            'Fusion4': self.fusion_norm4(fusion4),
            'PriorFeature': prior_feature,
            'PriorLogits': prior_logits
        }

    def apply_suppression(self, seg_logits, logits):
        prob = 1.0 - torch.sigmoid(logits)
        if prob.shape[-2:] != seg_logits.shape[-2:]:
            prob = F.interpolate(prob, size=seg_logits.shape[-2:], mode='bilinear', align_corners=False)
        seg_logits = seg_logits.clone()
        seg_logits[:, 1:2] = seg_logits[:, 1:2] - self.suppress_weight * prob
        return seg_logits

    def make_prior_target(self, gt):
        target = torch.full_like(gt, -1, dtype=torch.float32)
        target[torch.isin(gt, torch.tensor([2, 3, 4, 5, 6, 7, 8], device=gt.device))] = 1.0
        target[gt == 1] = 0.0
        return target

    def prior_loss(self, logits, target):
        if logits.shape[-2:] != target.shape[-2:]:
            logits = F.interpolate(logits, size=target.shape[-2:], mode='bilinear', align_corners=False)

        valid = target >= 0

        if not valid.any():
            return logits.sum() * 0.0

        logit = logits[:, 0][valid].float()
        y = target[valid].float()

        fg_weight = 0.7756
        bg_weight = 1.4072

        weight = torch.where(y > 0.5, torch.full_like(y, fg_weight), torch.full_like(y, bg_weight))

        bce = F.binary_cross_entropy_with_logits(logit, y, weight=weight)

        prob_fg = torch.sigmoid(logit)
        prob_bg = 1.0 - prob_fg

        inter_fg = (prob_fg * y).sum()
        inter_bg = (prob_bg * (1.0 - y)).sum()

        dice_fg = 1.0 - (2.0 * inter_fg + 1.0) / (prob_fg.sum() + y.sum() + 1.0)
        dice_bg = 1.0 - (2.0 * inter_bg + 1.0) / (prob_bg.sum() + (1.0 - y).sum() + 1.0)

        dice = (fg_weight * dice_fg + bg_weight * dice_bg) / (fg_weight + bg_weight)

        return 0.5 * bce + 0.5 * dice

    def loss(self, inputs, data_samples):
        x = self.extract_feat(inputs)
        seg_logits = self.decode_head.forward(x)
        losses = self.decode_head.loss_by_feat(seg_logits, data_samples)

        gt = torch.stack([sample.gt_sem_seg.data.squeeze(0) for sample in data_samples], dim=0)
        target = self.make_prior_target(gt)

        prior_logits = self.prior_head(self._last_prior_feature)

        if not self.prior_frozen:
            losses['loss_prior'] = self.prior_loss(prior_logits, target)

        return losses

    def predict(self, inputs, data_samples):
        x = self.extract_feat(inputs)
        batch_img_metas = [sample.metainfo for sample in data_samples]
        seg_logits = self.decode_head.forward(x)
        seg_logits = self.apply_suppression(seg_logits, self._last_logits)
        seg_logits = self.decode_head.predict_by_feat(seg_logits, batch_img_metas)

        results = []
        for i, logits in enumerate(seg_logits):
            data_sample = data_samples[i].clone()
            data_sample.pred_sem_seg = PixelData(data=logits)
            data_sample.prior_logits = PixelData(data=self._last_logits[i].detach())
            results.append(data_sample)

        return results

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            seg_logits = self.decode_head.forward(self.extract_feat(inputs))
            return self.apply_suppression(seg_logits, self._last_logits)
        else:
            raise RuntimeError(f'Invalid mode: {mode}')


def main():
    parser = argparse.ArgumentParser(description='DDPM-SegFormer-B5 LoveDA Training')
    parser.add_argument('--config', type=str, default='submit/Loveda/ddpm_sf5_config.py')
    parser.add_argument('--work-dir', type=str, default='submit/work_dirs/ddpm_sf5_loveda')
    parser.add_argument('--load-from', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)

    cfg.work_dir = args.work_dir
    cfg.model.ddpm.checkpoint = find_best_checkpoint(DDPM_DIR)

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
    print('  Train: domain=LoveDA, split=train')
    print('  Val:   domain=LoveDA, split=val')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  Work dir: {cfg.work_dir}')
    print(f'  DDPM size: {cfg.model.ddpm.get("image_size", 256)}')
    print(f'  DDPM timesteps: {cfg.model.ddpm_timestep}')
    print(f'  Max epochs: {cfg.train_cfg.max_epochs}')
    print(f'  Batch size: {cfg.train_dataloader.batch_size}')
    print(f'  Resume: {args.resume}')
    print(f'  AMP: {args.amp}')
    print('=' * 60)

    runner = Runner.from_cfg(cfg)
    runner.test() if args.eval_only else runner.train()


if __name__ == '__main__':
    main()
