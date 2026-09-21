import os
import sys
import json
import math
import argparse
import numpy as np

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
from mmengine.model import BaseModel
from mmengine.evaluator import BaseMetric
from mmengine.structures import PixelData
from mmengine.registry import HOOKS, METRICS, MODELS, DATASETS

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
        self.fg_class_head = nn.Conv2d(inner_channel, 7, 1)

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
        state_dict = checkpoint
    
        new_state_dict = {}
    
        for key, value in state_dict.items():
            if key.startswith('denoise_fn.'):
                key = key[11:]
                new_state_dict[key] = value
    
        result = self.unet.load_state_dict(new_state_dict, strict=False)
    
        print(f'[DDPM] Loaded pretrained: {path}')
        print(f'[DDPM] Loaded keys: {len(new_state_dict)}')
        print(f'[DDPM] Missing keys: {len(result.missing_keys)}')
        print(f'[DDPM] Unexpected keys: {len(result.unexpected_keys)}')
    
        for key in result.missing_keys:
            print(f'  missing: {key}')
    
        for key in result.unexpected_keys:
            print(f'  unexpected: {key}')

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

    def make_fg_class_target(self, gt):
        target = gt.long() - 2
        valid = torch.isin(gt, torch.tensor(self.fg_classes, device=gt.device))
        target[~valid] = -1
        return target

    def get_image(self, inputs):
        x = self.normalize_input(inputs)
        return x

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
        valid = target >= 0

        if not valid.any():
            return logits.sum() * 0.0

        logit = logits[:, 0][valid].float()
        y = target[valid].float()

        weight = torch.where(
            y > 0.5,
            torch.full_like(y, self.fg_weight),
            torch.full_like(y, self.bg_weight)
        )

        bce = F.binary_cross_entropy_with_logits(logit, y, weight=weight)

        prob_fg = torch.sigmoid(logit)
        prob_bg = 1.0 - prob_fg

        inter_fg = (prob_fg * y).sum()
        inter_bg = (prob_bg * (1.0 - y)).sum()

        dice_fg = 1.0 - (2.0 * inter_fg + 1.0) / (prob_fg.sum() + y.sum() + 1.0)
        dice_bg = 1.0 - (2.0 * inter_bg + 1.0) / (prob_bg.sum() + (1.0 - y).sum() + 1.0)

        dice = (self.fg_weight * dice_fg + self.bg_weight * dice_bg) / (self.fg_weight + self.bg_weight)

        return 0.5 * bce + 0.5 * dice

    def fg_class_loss(self, logits, target):
        valid = target >= 0

        if not valid.any():
            return logits.sum() * 0.0

        logit = logits.float()
        target = target.long()

        ce = F.cross_entropy(logit, target, ignore_index=-1)

        prob = torch.softmax(logit, dim=1)
        target_onehot = F.one_hot(target.clamp_min(0), num_classes=7).permute(0, 3, 1, 2).float()
        valid_mask = valid.unsqueeze(1)

        prob = prob * valid_mask
        target_onehot = target_onehot * valid_mask

        inter = (prob * target_onehot).sum(dim=(0, 2, 3))
        denom = prob.sum(dim=(0, 2, 3)) + target_onehot.sum(dim=(0, 2, 3))

        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        dice = dice.mean()

        return 0.5 * ce + 0.5 * dice

    def loss(self, inputs, data_samples):
        x = self.get_image(inputs)
        gt = self.get_gt(data_samples, x.shape[-2:])
        fg_bg_target = self.make_target(gt)
        fg_class_target = self.make_fg_class_target(gt)

        total_loss = 0.0

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device)

            if self.use_noise:
                x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1))
            else:
                x_input = x

            _, decoder_features = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
            features = decoder_features[0]

            fg_bg_logits = self.fg_bg_head(features)
            fg_class_logits = self.fg_class_head(features)

            fg_bg_loss = self.fg_bg_loss(fg_bg_logits, fg_bg_target)
            fg_class_loss = self.fg_class_loss(fg_class_logits, fg_class_target)

            total_loss = total_loss + 0.5 * fg_bg_loss + 0.5 * fg_class_loss

        return dict(loss=total_loss / len(self.train_timesteps))

    def predict(self, inputs, data_samples):
        x = self.get_image(inputs)
        fg_bg_logits_sum = None
        fg_class_logits_sum = None

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device)

            if self.use_noise:
                x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1))
            else:
                x_input = x

            _, decoder_features = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
            features = decoder_features[0]

            fg_bg_logits = self.fg_bg_head(features)
            fg_class_logits = self.fg_class_head(features)

            fg_bg_logits_sum = fg_bg_logits if fg_bg_logits_sum is None else fg_bg_logits_sum + fg_bg_logits
            fg_class_logits_sum = fg_class_logits if fg_class_logits_sum is None else fg_class_logits_sum + fg_class_logits

        fg_bg_logits = fg_bg_logits_sum / len(self.train_timesteps)
        fg_class_logits = fg_class_logits_sum / len(self.train_timesteps)

        fg_bg_pred = (torch.sigmoid(fg_bg_logits[:, 0]) >= 0.5).long()
        fg_class_pred = torch.argmax(fg_class_logits, dim=1)

        pred = torch.where(fg_bg_pred == 1, fg_class_pred + 2, torch.ones_like(fg_bg_pred))

        for i, sample in enumerate(data_samples):
            sample.pred_sem_seg = PixelData(data=pred[i:i + 1])

        return data_samples

    def _forward(self, inputs, data_samples=None):
        x = self.get_image(inputs)
        timestep = self.train_timesteps[0]
        noise_level = self.get_noise_level(timestep, x.shape[0], x.device)

        if self.use_noise:
            x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1))
        else:
            x_input = x

        _, decoder_features = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
        features = decoder_features[0]

        return dict(
            fg_bg=self.fg_bg_head(features),
            fg_class=self.fg_class_head(features)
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
class FGBGMetric(BaseMetric):
    default_prefix = 'loveda'

    def __init__(self, ignore_index=0, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = ignore_index

    def process(self, data_batch, data_samples):
        for sample in data_samples:
            if isinstance(sample, dict):
                pred = sample['pred_sem_seg']['data']
                gt = sample['gt_sem_seg']['data']
            else:
                pred = sample.pred_sem_seg.data
                gt = sample.gt_sem_seg.data

            pred = pred.squeeze().detach().cpu().numpy()
            gt = gt.squeeze().detach().cpu().numpy()

            self.results.append((pred, gt))

    def compute_metrics(self, results):
        conf = np.zeros((8, 8), dtype=np.int64)

        for pred, gt in results:
            valid = gt != self.ignore_index
            p = pred[valid].astype(np.int64) - 1
            g = gt[valid].astype(np.int64) - 1

            for a, b in zip(g.reshape(-1), p.reshape(-1)):
                if 0 <= a < 8 and 0 <= b < 8:
                    conf[a, b] += 1

        iou = []
        acc = []

        for c in range(8):
            tp = conf[c, c]
            fp = conf[:, c].sum() - tp
            fn = conf[c, :].sum() - tp
            denom = tp + fp + fn

            iou.append(tp / denom if denom else 0.0)
            acc.append(tp / conf[c, :].sum() if conf[c, :].sum() else 0.0)

        miou = float(np.mean(iou))
        macc = float(np.mean(acc))
        aacc = float(np.trace(conf) / conf.sum()) if conf.sum() else 0.0

        print('=' * 80)
        print('LoveDA Validation')
        print(iou)
        print(f' - mIoU : {miou:.4f}')
        print(f' - mAcc : {macc:.4f}')
        print(f' - aAcc : {aacc:.4f}')
        print('=' * 80)

        return dict(mIoU=miou, mAcc=macc, aAcc=aacc)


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
    parser = argparse.ArgumentParser(description='DDPM Background / Foreground-Class Adaptation')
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
    print('  DDPM - Background / Foreground-Class Adaptation')
    print('  Train: domain=LoveDA, split=train+val')
    print('  Val:   domain=LoveDA, split=val')
    print('  Loss:  50% FG/BG + 50% FG-Class')
    print('  Metric: Original 8-Class mIoU')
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
