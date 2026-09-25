import os
import sys
import json
import math
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')
from utils.unet import UNet

from mmengine.hooks import Hook
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.registry import HOOKS
from mmengine.model import BaseModel
from mmengine.evaluator import BaseMetric
from mmengine.registry import MODELS, METRICS, DATASETS

from mmseg.datasets import BaseSegDataset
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
class FGBGDDPMModel(BaseModel):
    def __init__(
        self, in_channel=6, out_channel=3, inner_channel=128, norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2,
        dropout=0.0, with_noise_level_emb=True, image_size=256, pretrained=None,
        num_timesteps=2000, train_timesteps=(50, 100), use_noise=False,
        fg_classes=(2, 3, 4, 5, 6, 7, 8), bg_classes=(1,),
        ignore_index=0, fg_weight=1.0, bg_weight=1.0
    ):
        super().__init__()

        self.unet = UNet(
            in_channel=in_channel,
            out_channel=out_channel,
            inner_channel=inner_channel,
            norm_groups=norm_groups,
            channel_mults=channel_mults,
            attn_res=attn_res,
            res_blocks=res_blocks,
            dropout=dropout,
            with_noise_level_emb=with_noise_level_emb,
            image_size=image_size
        )

        self.fg_bg_head = nn.Conv2d(inner_channel, 1, 1)

        self.train_timesteps = tuple(train_timesteps)
        self.num_timesteps = int(num_timesteps)
        self.fg_classes = tuple(fg_classes)
        self.bg_classes = tuple(bg_classes)
        self.ignore_index = ignore_index
        self.fg_weight = fg_weight
        self.bg_weight = bg_weight
        self.use_noise = use_noise

        timesteps = torch.arange(self.num_timesteps + 1, dtype=torch.float64) / self.num_timesteps + 8e-3
        alphas = timesteps / (1 + 8e-3) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]

        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)

        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        self.register_buffer('sqrt_alphas_cumprod_prev', torch.sqrt(alphas_cumprod_prev.float()))

        if pretrained:
            self.load_pretrained(pretrained)

    def load_pretrained(self, path):
        checkpoint = torch.load(path, map_location='cpu')

        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']

        new_state_dict = {}

        for key, value in checkpoint.items():
            if key.startswith('denoise_fn.'):
                new_state_dict[key[11:]] = value

        result = self.unet.load_state_dict(new_state_dict, strict=True)

        print(f'[DDPM] Loaded pretrained: {path}')
        print(f'[DDPM] Loaded keys: {len(new_state_dict)}')
        print(f'[DDPM] Missing keys: {len(result.missing_keys)}')
        print(f'[DDPM] Unexpected keys: {len(result.unexpected_keys)}')

        for p in self.unet.parameters():
            p.requires_grad = False

        for p in self.unet.ups.parameters():
            p.requires_grad = True

        for p in self.unet.final_conv.parameters():
            p.requires_grad = True

        print('[DDPM] Trainable: ups + final_conv + fg_bg_head')

    def normalize_input(self, x):
        if isinstance(x, list):
            x = torch.stack(x, dim=0)

        x = x.float()

        if x.max() > 1.5:
            x = x / 127.5 - 1.0

        return x

    def make_target(self, gt):
        target = torch.full_like(gt, -1, dtype=torch.float32)
        target[torch.isin(gt, torch.tensor(self.fg_classes, device=gt.device))] = 1.0
        target[torch.isin(gt, torch.tensor(self.bg_classes, device=gt.device))] = 0.0
        return target

    def get_image(self, inputs):
        return self.normalize_input(inputs)

    def get_gt(self, data_samples, size):
        gt = torch.stack([sample.gt_sem_seg.data.squeeze(0).long() for sample in data_samples], dim=0)
        gt = F.interpolate(gt.unsqueeze(1).float(), size=size, mode='nearest').squeeze(1).long()
        return gt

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

    def fg_bg_loss(self, logits, target):
        if logits.shape[-2:] != target.shape[-2:]:
            logits = F.interpolate(logits, size=target.shape[-2:], mode='bilinear', align_corners=False)

        valid = target >= 0

        if not valid.any():
            return logits.sum() * 0.0

        logit = logits[:, 0][valid].float()
        y = target[valid].float()

        weight = torch.where(y > 0.5, torch.full_like(y, self.fg_weight), torch.full_like(y, self.bg_weight))

        bce = F.binary_cross_entropy_with_logits(logit, y, weight=weight)

        prob_fg = torch.sigmoid(logit)
        prob_bg = 1.0 - prob_fg

        inter_fg = (prob_fg * y).sum()
        inter_bg = (prob_bg * (1.0 - y)).sum()

        dice_fg = 1.0 - (2.0 * inter_fg + 1.0) / (prob_fg.sum() + y.sum() + 1.0)
        dice_bg = 1.0 - (2.0 * inter_bg + 1.0) / (prob_bg.sum() + (1.0 - y).sum() + 1.0)

        dice = (self.fg_weight * dice_fg + self.bg_weight * dice_bg) / (self.fg_weight + self.bg_weight)

        return 0.5 * bce + 0.5 * dice

    def loss(self, inputs, data_samples):
        x = self.get_image(inputs)
        gt = self.get_gt(data_samples, x.shape[-2:])
        fg_bg_target = self.make_target(gt)

        total_loss = 0.0

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device)
            noise = torch.randn_like(x)

            if self.use_noise:
                x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1), noise=noise)
            else:
                x_input = x

            _, decoder_features, noise_pred = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
            features = decoder_features[0]

            fg_bg_logits = self.fg_bg_head(features)

            fg_bg_loss = self.fg_bg_loss(fg_bg_logits, fg_bg_target)
            noise_loss = F.mse_loss(noise_pred.float(), noise.float())

            total_loss = total_loss + 0.8 * fg_bg_loss + 0.2 * noise_loss

        return dict(loss=total_loss / len(self.train_timesteps))

    def predict(self, inputs, data_samples):
        x = self.get_image(inputs)
        noise_loss_sum = 0.0

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device)
            noise = torch.randn_like(x)

            if self.use_noise:
                x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1), noise=noise)
            else:
                x_input = x

            _, decoder_features, noise_pred = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
            noise_loss_sum = noise_loss_sum + F.mse_loss(noise_pred.float(), noise.float())

        noise_loss = noise_loss_sum / len(self.train_timesteps)

        for i, sample in enumerate(data_samples):
            sample.set_metainfo({'ddpm_noise_loss': float(noise_loss.detach().cpu())})

        return data_samples

    def _forward(self, inputs, data_samples=None):
        x = self.get_image(inputs)
        timestep = self.train_timesteps[0]
        noise_level = self.get_noise_level(timestep, x.shape[0], x.device)
        noise = torch.randn_like(x)

        if self.use_noise:
            x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1), noise=noise)
        else:
            x_input = x

        _, decoder_features, noise_pred = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
        features = decoder_features[0]

        return dict(
            fg_bg=self.fg_bg_head(features),
            noise_pred=noise_pred
        )

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples)
        raise RuntimeError(f'Invalid mode: {mode}')


@METRICS.register_module()
class DDPMNoiseMetric(BaseMetric):
    default_prefix = 'loveda'

    def __init__(self, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            if isinstance(sample, dict):
                noise_loss = sample.get('ddpm_noise_loss', 0.0)
            else:
                noise_loss = sample.metainfo.get('ddpm_noise_loss', 0.0)

            self.results.append(float(noise_loss))

    def compute_metrics(self, results):
        noise_loss = float(sum(results) / len(results)) if results else 0.0
        print('=' * 80)
        print(f'LoveDA Validation - noise_loss: {noise_loss:.6f}')
        print('=' * 80)
        return dict(noise_loss=noise_loss)


@HOOKS.register_module()
class BestNoiseCheckpointHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, filename='best_noise_loss.pth'):
        self.filename = filename
        self.best_noise_loss = float('inf')

    def before_run(self, runner):
        best_path = os.path.join(runner.work_dir, self.filename)

        if os.path.exists(best_path):
            try:
                checkpoint = torch.load(best_path, map_location='cpu')
                self.best_noise_loss = float(checkpoint.get('best_noise_loss', float('inf')))
                runner.logger.info(f'[BestNoise] Loaded previous best noise_loss={self.best_noise_loss:.4f}')
            except Exception:
                self.best_noise_loss = float('inf')

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            metrics = runner.message_hub.get_info('metrics') or {}

        noise_loss = metrics.get('loveda/noise_loss', metrics.get('noise_loss', None))

        if noise_loss is None:
            runner.logger.warning(f'[BestNoise] noise_loss not found in metrics: {metrics}')
            return

        if isinstance(noise_loss, torch.Tensor):
            noise_loss = noise_loss.item()

        noise_loss = round(float(noise_loss), 4)

        if noise_loss < self.best_noise_loss:
            self.best_noise_loss = noise_loss

            checkpoint = dict(
                meta=dict(
                    epoch=runner.epoch,
                    noise_loss=noise_loss
                ),
                best_noise_loss=noise_loss
            )

            model = runner.model

            if hasattr(model, 'module'):
                model = model.module

            checkpoint['state_dict'] = model.state_dict()

            torch.save(checkpoint, os.path.join(runner.work_dir, self.filename))

            runner.logger.info(f'[BestNoise] New best noise_loss={noise_loss:.4f}, saved to {os.path.join(runner.work_dir, self.filename)}')
        else:
            runner.logger.info(f'[BestNoise] noise_loss={noise_loss:.4f}, best={self.best_noise_loss:.4f}')


def main():
    parser = argparse.ArgumentParser(description='DDPM Adaptation')
    parser.add_argument('--config', type=str, default='submit/UNet/ddpm_pretrained_config.py')
    parser.add_argument('--work-dir', type=str, default='submit/work_dirs/ddpm_pretrained')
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
    print('  DDPM Adaptation')
    print('  Train: domain=LoveDA, split=train')
    print('  Val:   domain=LoveDA, split=val')
    print('  Loss:  80% FG/BG + 20% DDPM Noise')
    print('  Best:  DDPM Noise Loss (lower is better)')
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
