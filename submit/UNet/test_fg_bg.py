import os
import sys
import json
import math
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm
from pathlib import Path

sys.path.insert(0, 'submit')
from utils.unet import UNet

import mmcv
mmcv.__version__ = '2.0.0'
from mmcv import imread


INPUT_JSON = Path('submit/domain_labels_test.json')
GT_MASK_DIR = Path('cheater/TestOrganized/masks')
CHECKPOINT = Path('submit/work_dirs/ddpm_pretrained/best_noise_loss.pth')

FG_CLASSES = [2, 3, 4, 5, 6, 7, 8]
BG_CLASSES = [1]
IGNORE_INDEX = 0
TRAIN_TIMESTEPS = (50, 100)
NUM_TIMESTEPS = 2000


class FGBGDDPMModel(nn.Module):

    def __init__(self, in_channel=3, out_channel=3, inner_channel=128, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.0, with_noise_level_emb=True, image_size=256, num_timesteps=2000, train_timesteps=(50, 100), use_noise=True):
        super().__init__()

        self.unet = UNet(in_channel=in_channel, out_channel=out_channel, inner_channel=inner_channel, norm_groups=norm_groups, channel_mults=channel_mults, attn_res=attn_res, res_blocks=res_blocks, dropout=dropout, with_noise_level_emb=with_noise_level_emb, image_size=image_size)
        self.fg_bg_head = nn.Conv2d(inner_channel, 1, 1)

        self.num_timesteps = int(num_timesteps)
        self.train_timesteps = tuple(train_timesteps)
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

    def normalize_input(self, x):
        x = x.float()
        if x.max() > 1.5:
            x = x / 127.5 - 1.0
        return x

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

    def forward_fg_bg(self, x):
        x = self.normalize_input(x)
        fg_logits_list = []

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device)
            noise = torch.randn_like(x)

            if self.use_noise:
                x_input = self.q_sample(x, noise_level.view(-1, 1, 1, 1), noise=noise)
            else:
                x_input = x

            _, decoder_features, _ = self.unet(x_input, noise_level.to(x.dtype), feat_need=True)
            features = decoder_features[0]
            fg_logits = self.fg_bg_head(features)

            if fg_logits.shape[-2:] != x.shape[-2:]:
                fg_logits = F.interpolate(fg_logits, size=x.shape[-2:], mode='bilinear', align_corners=False)

            fg_logits_list.append(fg_logits)

        return torch.stack(fg_logits_list, dim=0).mean(dim=0)


def load_model(checkpoint_path, device):
    model = FGBGDDPMModel(in_channel=3, out_channel=3, inner_channel=128, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.0, with_noise_level_emb=True, image_size=256, num_timesteps=2000, train_timesteps=(50, 100), use_noise=True)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint

    result = model.load_state_dict(state_dict, strict=True)

    print('=' * 80)
    print('CHECKPOINT')
    print('=' * 80)
    print(f'Path            : {checkpoint_path}')
    print(f'Loaded keys     : {len(state_dict)}')
    print(f'Missing keys    : {len(result.missing_keys)}')
    print(f'Unexpected keys : {len(result.unexpected_keys)}')

    if isinstance(checkpoint, dict) and 'best_noise_loss' in checkpoint:
        print(f'Best noise loss : {checkpoint["best_noise_loss"]:.8f}')

    if isinstance(checkpoint, dict) and 'meta' in checkpoint:
        print(f'Meta            : {checkpoint["meta"]}')

    print('=' * 80)

    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    return model


def load_image(path):
    image = imread(str(path), channel_order='bgr')
    image = np.asarray(Image.fromarray(image).resize((256, 256), Image.BILINEAR), dtype=np.float32)
    image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    return image


def load_mask(path):
    mask = Image.open(path)
    mask = mask.resize((256, 256), Image.NEAREST)
    return torch.from_numpy(np.asarray(mask, dtype=np.int64))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=str(CHECKPOINT))
    parser.add_argument('--json', type=str, default=str(INPUT_JSON))
    parser.add_argument('--gt-dir', type=str, default=str(GT_MASK_DIR))
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)

    with open(args.json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = [s for s in data.get('samples', []) if s.get('domain') == 'loveda' and s.get('split') == 'test-2'][:100]

    print('=' * 80)
    print('Loveda TEST-2 FG/BG INFERENCE')
    print('=' * 80)
    print(f'JSON            : {args.json}')
    print(f'GT directory    : {args.gt_dir}')
    print(f'Samples         : {len(samples)}')
    print(f'FG classes      : {FG_CLASSES}')
    print(f'BG classes      : {BG_CLASSES}')
    print(f'Ignore           : {IGNORE_INDEX}')
    print(f'Timesteps       : {TRAIN_TIMESTEPS}')
    print('=' * 80)

    model = load_model(args.checkpoint, device)

    total_fg_inter = 0
    total_fg_union = 0
    total_bg_inter = 0
    total_bg_union = 0
    total_valid = 0
    total_correct = 0
    missing_image = 0
    missing_gt = 0

    gt_dir = Path(args.gt_dir)

    with torch.no_grad():
        for sample in tqdm(samples, desc='Loveda test-2'):
            image_path = Path(sample['image'])
            gt_path = gt_dir / sample['name']

            if not image_path.exists():
                print(f'[Warning] Image not found: {image_path}')
                missing_image += 1
                continue

            if not gt_path.exists():
                print(f'[Warning] GT not found: {gt_path}')
                missing_gt += 1
                continue

            image = load_image(image_path).unsqueeze(0).to(device, non_blocking=True)
            gt = load_mask(gt_path).to(device)

            fg_logits = model.forward_fg_bg(image)
            prob_fg = torch.sigmoid(fg_logits[:, 0])
            pred = (prob_fg >= 0.5).long()[0]

            if pred.shape != gt.shape:
                pred = F.interpolate(pred.unsqueeze(0).unsqueeze(0).float(), size=gt.shape, mode='nearest').squeeze(0).squeeze(0).long()

            valid = gt != IGNORE_INDEX
            gt_valid = gt[valid]
            pred_valid = pred[valid]

            target_fg = torch.isin(gt_valid, torch.tensor(FG_CLASSES, device=device))
            target_bg = torch.isin(gt_valid, torch.tensor(BG_CLASSES, device=device))
            pred_fg = pred_valid == 1
            pred_bg = pred_valid == 0

            fg_inter = (pred_fg & target_fg).sum().item()
            fg_union = (pred_fg | target_fg).sum().item()
            bg_inter = (pred_bg & target_bg).sum().item()
            bg_union = (pred_bg | target_bg).sum().item()

            total_fg_inter += fg_inter
            total_fg_union += fg_union
            total_bg_inter += bg_inter
            total_bg_union += bg_union
            total_valid += valid.sum().item()
            total_correct += ((pred_fg & target_fg) | (pred_bg & target_bg)).sum().item()

    if total_fg_union == 0:
        raise RuntimeError('FG union is zero.')

    if total_bg_union == 0:
        raise RuntimeError('BG union is zero.')

    fg_iou = total_fg_inter / total_fg_union
    bg_iou = total_bg_inter / total_bg_union
    miou = (fg_iou + bg_iou) / 2.0
    pixel_acc = total_correct / total_valid if total_valid > 0 else 0.0

    print()
    print('=' * 80)
    print('Loveda TEST-2 FINAL RESULT')
    print('=' * 80)
    print(f'Total samples  : {len(samples)}')
    print(f'Processed       : {len(samples) - missing_image - missing_gt}')
    print(f'Missing image   : {missing_image}')
    print(f'Missing GT      : {missing_gt}')
    print(f'Valid pixels    : {total_valid:,}')
    print('-' * 80)
    print(f'FG IoU          : {fg_iou:.6f} ({fg_iou * 100:.2f}%)')
    print(f'BG IoU          : {bg_iou:.6f} ({bg_iou * 100:.2f}%)')
    print(f'FG/BG mIoU      : {miou:.6f} ({miou * 100:.2f}%)')
    print(f'Pixel Accuracy  : {pixel_acc:.6f} ({pixel_acc * 100:.2f}%)')
    print('=' * 80)


if __name__ == '__main__':
    main()