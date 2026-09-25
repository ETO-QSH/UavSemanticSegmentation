import os
import re
import sys
import json
import argparse
import numpy as np

from pathlib import Path

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')
import ddpm_sf5_train

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


DDPM_DIR = Path('submit/work_dirs/ddpm_pretrained')


def find_best_checkpoint(directory):
    candidates = []

    for path in directory.glob('*.pth'):
        if re.match(r'^best.*\.pth$', path.name):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f'未找到 best checkpoint: {directory}')

    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    print(f'[Find] {directory}')
    for path in candidates:
        print(f'  {path.name}')

    return candidates[0]


def get_gt(data_samples):
    gt = torch.stack([sample.gt_sem_seg.data.squeeze(0).long() for sample in data_samples], dim=0)
    return gt


def get_seg_pred(data_samples):
    preds = []

    for sample in data_samples:
        pred = sample.pred_sem_seg.data

        if pred.dim() == 3:
            pred = pred.squeeze(0)

        preds.append(pred.long())

    return torch.stack(preds, dim=0)


def analyze_batch(gt, seg_pred, bg_logits):
    if bg_logits.shape[-2:] != gt.shape[-2:]:
        bg_logits = F.interpolate(bg_logits, size=gt.shape[-2:], mode='bilinear', align_corners=False)

    ddpm_fg_prob = torch.sigmoid(bg_logits).squeeze(1)
    ddpm_fg = ddpm_fg_prob < 0.5

    gt_valid = gt > 0
    gt_bg = gt == 1
    gt_fg = gt >= 2

    seg_bg = seg_pred == 1
    seg_fg = seg_pred >= 2

    ddpm_bg = ~ddpm_fg

    ddpm_bg_inter = (ddpm_bg & gt_bg).sum().item()
    ddpm_bg_union = (ddpm_bg | gt_bg).sum().item()

    ddpm_fg_inter = (ddpm_fg & gt_fg).sum().item()
    ddpm_fg_union = (ddpm_fg | gt_fg).sum().item()

    fg_bg_error = gt_fg & seg_bg

    ddpm_correct_fg = gt_fg & ddpm_fg

    ddpm_correct_but_seg_bg = gt_fg & ddpm_fg & seg_bg

    ddpm_wrong_bg_and_seg_bg = gt_fg & ddpm_bg & seg_bg

    gt_fg_count = gt_fg.sum().item()
    gt_bg_count = gt_bg.sum().item()

    seg_fg_on_gt_fg = (gt_fg & seg_fg).sum().item()
    seg_bg_on_gt_bg = (gt_bg & seg_bg).sum().item()

    return {
        'gt_fg': gt_fg_count,
        'gt_bg': gt_bg_count,
        'ddpm_fg_inter': ddpm_fg_inter,
        'ddpm_fg_union': ddpm_fg_union,
        'ddpm_bg_inter': ddpm_bg_inter,
        'ddpm_bg_union': ddpm_bg_union,
        'fg_to_bg': fg_bg_error.sum().item(),
        'ddpm_correct_fg': ddpm_correct_fg.sum().item(),
        'ddpm_correct_but_seg_bg': ddpm_correct_but_seg_bg.sum().item(),
        'ddpm_wrong_bg_and_seg_bg': ddpm_wrong_bg_and_seg_bg.sum().item(),
        'seg_correct_fg': seg_fg_on_gt_fg,
        'seg_correct_bg': seg_bg_on_gt_bg,
    }


def add_stats(total, current):
    for key in total:
        total[key] += current[key]


def main():
    parser = argparse.ArgumentParser(description='Analyze DDPM BG Prior usage')
    parser.add_argument('--config', type=str, default='submit/Loveda/ddpm_sf5_config.py')
    parser.add_argument('--checkpoint', type=str, default='submit/work_dirs/ddpm_sf5_loveda/epoch_2.pth')
    parser.add_argument('--work-dir', type=str, default='submit/work_dirs/ddpm_sf5_loveda')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)

    cfg.work_dir = args.work_dir

    if args.checkpoint:
        cfg.load_from = args.checkpoint

    if hasattr(cfg.model, 'ddpm') and cfg.model.ddpm.get('checkpoint', None) is None:
        cfg.model.ddpm.checkpoint = find_best_checkpoint(DDPM_DIR)

    print('=' * 80)
    print('  DDPM BG Prior Usage Analysis')
    print('=' * 80)
    print(f'Config     : {args.config}')
    print(f'Checkpoint : {cfg.load_from if hasattr(cfg, "load_from") else "None"}')
    print(f'Work dir   : {cfg.work_dir}')
    print('=' * 80)

    if hasattr(cfg, 'custom_hooks'):
        cfg.custom_hooks = [hook for hook in cfg.custom_hooks if hook.get('type', '') != 'EMAHook']
    
    runner = Runner.from_cfg(cfg)
    
    if getattr(cfg, 'load_from', None):
        runner.load_or_resume()

    model = runner.model

    if hasattr(model, 'module'):
        model = model.module

    model.eval()

    total = {
        'gt_fg': 0,
        'gt_bg': 0,
        'ddpm_fg_inter': 0,
        'ddpm_fg_union': 0,
        'ddpm_bg_inter': 0,
        'ddpm_bg_union': 0,
        'fg_to_bg': 0,
        'ddpm_correct_fg': 0,
        'ddpm_correct_but_seg_bg': 0,
        'ddpm_wrong_bg_and_seg_bg': 0,
        'seg_correct_fg': 0,
        'seg_correct_bg': 0,
    }

    dataloader = runner.test_dataloader

    with torch.inference_mode():
        for data_batch in dataloader:
            data_samples = data_batch['data_samples']

            results = model.test_step(data_batch)

            gt = get_gt(data_samples).to(next(model.parameters()).device)

            seg_pred = get_seg_pred(results).to(gt.device)

            bg_logits = model._last_logits

            stats = analyze_batch(gt, seg_pred, bg_logits)

            add_stats(total, stats)

    ddpm_fg_iou = total['ddpm_fg_inter'] / max(total['ddpm_fg_union'], 1)
    ddpm_bg_iou = total['ddpm_bg_inter'] / max(total['ddpm_bg_union'], 1)
    ddpm_miou = (ddpm_fg_iou + ddpm_bg_iou) / 2.0

    fg_to_bg_rate = total['fg_to_bg'] / max(total['gt_fg'], 1)

    ddpm_correct_fg_rate = total['ddpm_correct_fg'] / max(total['gt_fg'], 1)

    prior_use_failure_rate = total['ddpm_correct_but_seg_bg'] / max(total['fg_to_bg'], 1)

    prior_error_rate = total['ddpm_wrong_bg_and_seg_bg'] / max(total['fg_to_bg'], 1)

    seg_fg_recall = total['seg_correct_fg'] / max(total['gt_fg'], 1)

    seg_bg_recall = total['seg_correct_bg'] / max(total['gt_bg'], 1)

    print('\n' + '=' * 80)
    print('  DDPM BG / FG Prior')
    print('=' * 80)
    print(f'  DDPM BG IoU                    : {ddpm_bg_iou * 100:.2f}%')
    print(f'  DDPM FG IoU                    : {ddpm_fg_iou * 100:.2f}%')
    print(f'  DDPM BG/FG mIoU                : {ddpm_miou * 100:.2f}%')
    print('=' * 80)

    print('\n' + '=' * 80)
    print('  SegFormer FG -> BG Analysis')
    print('=' * 80)
    print(f'  GT FG pixels                   : {total["gt_fg"]:,}')
    print(f'  GT BG pixels                   : {total["gt_bg"]:,}')
    print(f'  SegFormer FG recall            : {seg_fg_recall * 100:.2f}%')
    print(f'  SegFormer BG recall            : {seg_bg_recall * 100:.2f}%')
    print(f'  FG -> BG errors                : {total["fg_to_bg"]:,}')
    print(f'  FG -> BG error rate            : {fg_to_bg_rate * 100:.2f}%')
    print('=' * 80)

    print('\n' + '=' * 80)
    print('  DDPM Prior vs SegFormer')
    print('=' * 80)
    print(f'  DDPM correctly predicts FG     : {total["ddpm_correct_fg"]:,}')
    print(f'  DDPM FG recall                 : {ddpm_correct_fg_rate * 100:.2f}%')
    print('-' * 80)
    print(f'  DDPM correct FG -> Seg BG      : {total["ddpm_correct_but_seg_bg"]:,}')
    print(f'  DDPM correct but Seg BG rate   : {prior_use_failure_rate * 100:.2f}%')
    print('-' * 80)
    print(f'  DDPM predicts BG -> Seg BG     : {total["ddpm_wrong_bg_and_seg_bg"]:,}')
    print(f'  DDPM error contribution        : {prior_error_rate * 100:.2f}%')
    print('=' * 80)

    print('\n' + '=' * 80)
    print('  Interpretation')
    print('=' * 80)

    if prior_use_failure_rate > 0.5:
        print('  [!] 大量 FG->BG 错误中，DDPM 已经正确判断为 FG。')
        print('      说明 Prior 信息可能没有被 SegFormer 充分利用。')
    else:
        print('  [OK] FG->BG 错误中，DDPM 本身判断错误占比较高。')
        print('       可以重点检查 DDPM BG/FG Prior 本身。')

    print('=' * 80)


if __name__ == '__main__':
    main()