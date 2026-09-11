import os
import sys
import json
import hashlib
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
import ddpm_sf5_train

from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules


NUM_CLASSES = 9
IGNORE_INDEX = 0

LOVE_DA_IMAGES = [
    r'resource/dataset/LoveDA/Train/Rural/images_png',
    r'resource/dataset/LoveDA/Train/Urban/images_png',
    r'resource/dataset/LoveDA/Val/Rural/images_png',
    r'resource/dataset/LoveDA/Val/Urban/images_png',
]

LOVE_DA_MASKS = [
    r'resource/dataset/LoveDA/Train/Rural/masks_png',
    r'resource/dataset/LoveDA/Train/Urban/masks_png',
    r'resource/dataset/LoveDA/Val/Rural/masks_png',
    r'resource/dataset/LoveDA/Val/Urban/masks_png',
]

JSON_PATH = r'Domain/work_dirs/domain_labels.json'
CONFIG = r'DDPM-SegFormer/ddpm_sf5_config.py'


def file_md5(path):
    md5 = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            md5.update(chunk)
    return md5.hexdigest()


def load_exclude_md5(json_path):
    exclude_md5 = set()
    records = []

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    records = data.get('samples', [])
    missing_source = 0

    test_loveda = [s for s in records if s.get('split') == 'test' and s.get('domain_name') == 'LoveDA']

    for s in tqdm(test_loveda, desc='计算 JSON 图片 MD5', ncols=100):
        img_path = s.get('img_path')

        if not img_path:
            missing_source += 1
            continue

        if not os.path.isabs(img_path):
            img_path = os.path.abspath(img_path)

        if not os.path.exists(img_path):
            missing_source += 1
            continue

        exclude_md5.add(file_md5(img_path))

    return exclude_md5


def collect_samples(exclude_md5):
    samples = []
    total_count = 0
    excluded_count = 0
    missing_mask_count = 0
    all_images = []

    for image_dir, mask_dir in zip(LOVE_DA_IMAGES, LOVE_DA_MASKS):
        image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith('.png')])
        for filename in image_files:
            all_images.append((image_dir, mask_dir, filename))

    for image_dir, mask_dir, filename in tqdm(all_images, desc='计算 LoveDA 图片 MD5', ncols=100):
        total_count += 1
        image_path = os.path.join(image_dir, filename)
        mask_path = os.path.join(mask_dir, filename)
        image_hash = file_md5(image_path)

        if image_hash in exclude_md5:
            excluded_count += 1
            continue

        if not os.path.exists(mask_path):
            missing_mask_count += 1
            continue

        samples.append((image_path, mask_path, filename))

    print('=' * 70)
    print(f'Total    : {total_count}')
    print(f'Excluded : {excluded_count}')
    print(f'Missing  : {missing_mask_count}')
    print(f'Test     : {len(samples)}')
    print('=' * 70)

    return samples


def evaluate_miou(samples, model):
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for image_path, mask_path, filename in tqdm(samples, desc='Inference', ncols=100):
        result = inference_model(model, image_path)
        pred_data = result.pred_sem_seg.data

        if pred_data.ndim == 3:
            pred = pred_data.argmax(dim=0).cpu().numpy().astype(np.uint8)
        else:
            pred = pred_data.squeeze().cpu().numpy().astype(np.uint8)

        gt = np.array(Image.open(mask_path), dtype=np.uint8)
        valid = (gt >= 0) & (gt < NUM_CLASSES) & (gt != IGNORE_INDEX)

        gt_valid = gt[valid]
        pred_valid = pred[valid]

        confusion += np.bincount(
            NUM_CLASSES * gt_valid + pred_valid,
            minlength=NUM_CLASSES ** 2
        ).reshape(NUM_CLASSES, NUM_CLASSES)

    evaluate_ious = []

    print('\n' + '=' * 60)
    print('LoveDA Evaluation Result')
    print('=' * 60)

    for c in range(1, NUM_CLASSES):
        tp = confusion[c, c]
        fn = confusion[c, :].sum() - tp
        fp = confusion[:, c].sum() - tp
        union = tp + fn + fp

        iou = tp / union if union > 0 else float('nan')
        acc = tp / confusion[c, :].sum() if confusion[c, :].sum() > 0 else float('nan')

        evaluate_ious.append(iou)

        print(f'{c:2d}: IoU={iou * 100:6.2f}  Acc={acc * 100:6.2f}')

    miou = np.nanmean(evaluate_ious) * 100

    print('-' * 60)
    print(f'\n最终 mIoU: {miou:.2f}')
    print('=' * 60)

    return miou


def main():
    parser = argparse.ArgumentParser(description='Final LoveDA Full Test')
    parser.add_argument('--config', type=str, default=CONFIG)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--no-train', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    print('=' * 70)
    print('  Final LoveDA Full Test')
    print('=' * 70)
    print(f'Config     : {args.config}')
    print(f'Checkpoint : {args.checkpoint}')
    print(f'Device     : {args.device}')
    print('=' * 70)

    exclude_md5 = set()

    if not args.no_train:
        exclude_md5 = load_exclude_md5(JSON_PATH)

    samples = collect_samples(exclude_md5)
    model = init_model(args.config, args.checkpoint, device=args.device)
    evaluate_miou(samples, model)


if __name__ == '__main__':
    main()
