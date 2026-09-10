import os
import json
import torch
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm

import mmcv
mmcv.__version__ = '2.0.0'
import sf5_uvdd_train

from mmseg.apis import init_model, inference_model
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


def load_samples(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    uvdd_samples = []
    loveda_samples = []

    for s in data.get('samples', []):
        if s.get('split') != 'val':
            continue

        domain = s.get('domain')

        if domain == 0:
            uvdd_samples.append(s)
        elif domain == 1:
            loveda_samples.append(s)

    return uvdd_samples, loveda_samples


def get_prediction(result):
    pred = result.pred_sem_seg.data

    if isinstance(pred, torch.Tensor):
        pred = pred.squeeze().detach().cpu().numpy()
    else:
        pred = np.asarray(pred).squeeze()

    return pred.astype(np.uint8)


def save_prediction(pred, save_path):
    color = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)

    for cls_id, cls_name in enumerate(CLASS_NAMES):
        color[pred == cls_id] = PALETTE[cls_name]

    Image.fromarray(color).save(save_path)


def update_confusion_matrix(cm, pred, gt):
    valid = gt != 0

    pred = pred[valid].astype(np.int64)
    gt = gt[valid].astype(np.int64)

    valid_pred = (pred >= 0) & (pred < NUM_CLASSES)
    pred = pred[valid_pred]
    gt = gt[valid_pred]

    cm += np.bincount(
        NUM_CLASSES * gt + pred,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    return cm


def compute_metrics(cm):
    intersect = np.diag(cm)
    gt_counts = cm.sum(axis=1)
    pred_counts = cm.sum(axis=0)

    union = gt_counts + pred_counts - intersect
    iou = intersect / (union + 1e-10)
    acc = intersect / (gt_counts + 1e-10)

    for c in range(NUM_CLASSES):
        if c == 0:
            continue

        if gt_counts[c] == 0:
            iou[c] = 1.0 if pred_counts[c] == 0 else 0.0
            acc[c] = 1.0 if pred_counts[c] == 0 else 0.0

    valid = np.arange(NUM_CLASSES) != 0

    miou = iou[valid].mean()
    macc = acc[valid].mean()
    total = cm.sum()
    aacc = intersect.sum() / (total + 1e-10)

    return iou, acc, miou, macc, aacc


def print_report(title, cm):
    iou, acc, miou, macc, aacc = compute_metrics(cm)

    print('\n' + '=' * 70)
    print(f'  {title}')
    print('=' * 70)

    for c in range(1, NUM_CLASSES):
        print(f'  {CLASS_NAMES[c]:<15}', f'IoU: {iou[c] * 100:>8.2f}% ', f'Acc: {acc[c] * 100:>8.2f}%')

    print('-' * 70)
    print(f'  {"mIoU":<15} {miou * 100:>8.2f}%')
    print(f'  {"mAcc":<15} {macc * 100:>8.2f}%')
    print(f'  {"aAcc":<15} {aacc * 100:>8.2f}%')
    print('=' * 70)

    return miou, macc, aacc


def process_domain(model, samples, domain_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    print('\n' + '=' * 70)
    print(f'  Processing {domain_name}')
    print(f'  Samples: {len(samples)}')
    print('=' * 70)

    for s in tqdm(samples, desc=domain_name):
        img_path = s['img_path']
        mask_path = s['mask_path']

        result = inference_model(model, img_path)
        pred = get_prediction(result)
        gt = np.array(Image.open(mask_path), dtype=np.uint8)

        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), resample=Image.Resampling.NEAREST))
        cm = update_confusion_matrix(cm, pred, gt)

        filename = os.path.splitext(os.path.basename(img_path))[0] + '.png'
        save_prediction(pred, os.path.join(output_dir, filename))

    return cm


def main():
    parser = argparse.ArgumentParser(description='Dual-domain validation inference')
    parser.add_argument('--json', type=str, default='Domain/work_dirs/domain_labels.json')
    parser.add_argument('--uvdd-config', type=str, default='QuadHead/unl_uvdd_config.py')
    parser.add_argument('--uvdd-checkpoint', type=str, default='QuadHead/work_dirs/unl_uvdd/best_uvdd_mIoU_epoch_26.pth')
    parser.add_argument('--loveda-config', type=str, default='QuadHead/sf5_loveda_config.py')
    parser.add_argument('--loveda-checkpoint', type=str, default='QuadHead/work_dirs/sf5_loveda/best_epoch_15_t2.pth')
    parser.add_argument('--output-dir', type=str, default='Domain/work_dirs/predictions')
    args = parser.parse_args()

    register_all_modules()

    print('=' * 70)
    print('  Dual-Domain Validation Inference')
    print('=' * 70)
    print(f'  JSON:             {args.json}')
    print(f'  UVDD config:      {args.uvdd_config}')
    print(f'  UVDD checkpoint:  {args.uvdd_checkpoint}')
    print(f'  LoveDA config:    {args.loveda_config}')
    print(f'  LoveDA checkpoint:{args.loveda_checkpoint}')
    print(f'  Output:           {args.output_dir}')
    print('=' * 70)

    uvdd_samples, loveda_samples = load_samples(args.json)

    print(f'\n[Dataset]')
    print(f'  UVDD   domain=0: {len(uvdd_samples)}')
    print(f'  LoveDA domain=1: {len(loveda_samples)}')
    print(f'  Total val:       {len(uvdd_samples) + len(loveda_samples)}')

    print('\n[1] Loading UVDD model...')
    uvdd_model = init_model(args.uvdd_config, args.uvdd_checkpoint, device='cuda:0')
    uvdd_model.cfg.test_pipeline = uvdd_model.cfg.val_dataloader.dataset.pipeline

    print('[2] Loading LoveDA model...')
    loveda_model = init_model(args.loveda_config, args.loveda_checkpoint, device='cuda:0')
    loveda_model.cfg.test_pipeline = loveda_model.cfg.val_dataloader.dataset.pipeline

    uvdd_output = os.path.join(args.output_dir, 'uvdd')
    loveda_output = os.path.join(args.output_dir, 'loveda')

    uvdd_cm = process_domain(uvdd_model, uvdd_samples, 'UVDD', uvdd_output)
    loveda_cm = process_domain(loveda_model, loveda_samples, 'LoveDA', loveda_output)
    total_cm = uvdd_cm + loveda_cm

    print_report('UVDD Validation Results', uvdd_cm)
    print_report('LoveDA Validation Results', loveda_cm)
    print_report('Overall Validation Results', total_cm)

    np.save(os.path.join(args.output_dir, 'uvdd_confusion_matrix.npy'), uvdd_cm)
    np.save(os.path.join(args.output_dir, 'loveda_confusion_matrix.npy'), loveda_cm)
    np.save(os.path.join(args.output_dir, 'total_confusion_matrix.npy'), total_cm)

    print('\nPrediction results saved to:')
    print(f'  UVDD:   {uvdd_output}')
    print(f'  LoveDA: {loveda_output}')
    print('=' * 70)


if __name__ == '__main__':
    main()
