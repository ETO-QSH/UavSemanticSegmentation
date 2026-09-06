import os
import cv2
import sys
import json
import random
import argparse
import warnings
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import ddpm_sf5_train

from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules


CLASS_NAMES = {
    0: 'ignore',
    1: 'background',
    2: 'building',
    3: 'road',
    4: 'water',
    5: 'barren',
    6: 'vegetation',
    7: 'agricultural',
    8: 'vehicle'
}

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

NUM_CLASSES = 9
IGNORE_INDEX = 0


def parse_args():
    parser = argparse.ArgumentParser(description='DDPM-SegFormer independent inference and bottleneck analysis')
    parser.add_argument('--config', default='DDPM-SegFormer/ddpm_sf5_config.py', help='Segmentation config')
    parser.add_argument('--checkpoint', required=True, help='Segmentation checkpoint')
    parser.add_argument('--json-path', default='DDPM-SegFormer/metrics/domain_labels.json', help='Dataset JSON')
    parser.add_argument('--split', default='val', help='Dataset split')
    parser.add_argument('--domain', type=int, default=1, help='Dataset domain')
    parser.add_argument('--output-dir', default='DDPM-SegFormer/work_dirs/ddpm_sf5_analysis', help='Output directory')
    parser.add_argument('--save-mask', action='store_true', help='Save prediction masks')
    parser.add_argument('--save-pdf', action='store_true', help='Generate feature visualization PDF')
    parser.add_argument('--pdf-name', default='ddpm_sf5_features.pdf', help='PDF filename')
    parser.add_argument('--sample', type=int, default=0, help='Number of images to analyze, 0 means all')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--boundary-width', type=int, default=3, help='Boundary width')
    parser.add_argument('--device', default='cuda:0', help='Inference device')
    parser.add_argument('--ema', action='store_true', help='Use EMA state_dict from segmentation checkpoint')
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def load_ema_weights(model, checkpoint_path):
    print('\n' + '=' * 80)
    print('EMA WEIGHT LOADING')
    print('=' * 80)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'ema_state_dict' not in checkpoint:
        print('[EMA] No ema_state_dict found, keeping normal state_dict')
        return

    ema_state = checkpoint['ema_state_dict']
    model_state = model.state_dict()

    normalized = {}

    for key, value in ema_state.items():
        candidates = [key]
        prefixes = ['module.', 'ema_model.', 'ema.', 'model.']

        for prefix in prefixes:
            if key.startswith(prefix):
                candidates.append(key[len(prefix):])

        matched = None

        for candidate in candidates:
            if candidate in model_state:
                matched = candidate
                break

        if matched is not None:
            normalized[matched] = value

    if len(normalized) == 0:
        print('[EMA] Could not match EMA weights to model')
        print('[EMA] Keeping normal state_dict')
        return

    result = model.load_state_dict(normalized, strict=False)

    print(f'[EMA] Checkpoint EMA keys: {len(ema_state)}')
    print(f'[EMA] Matched keys: {len(normalized)}')
    print(f'[EMA] Missing keys: {len(result.missing_keys)}')
    print(f'[EMA] Unexpected keys: {len(result.unexpected_keys)}')


def collect_images(image_dir):
    image_dir = Path(image_dir)
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    images = sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions])
    return images


def collect_json_samples(json_path, split, domain):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = [s for s in data.get('samples', []) if s.get('split') == split and s.get('domain') == domain]

    if len(samples) == 0:
        raise RuntimeError(f'No samples found in {json_path} with split={split}, domain={domain}')

    images = [Path(s['img_path']) for s in samples]
    gt_paths = {Path(s['img_path']).name: Path(s['mask_path']) for s in samples}

    return images, gt_paths


def load_gt(gt_path):
    gt = np.array(Image.open(gt_path), dtype=np.uint8)
    return gt


def load_image_tensor(image_path, device):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f'Cannot read image: {image_path}')

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(image).permute(2, 0, 1).float().unsqueeze(0).to(device)

    mean = image.new_tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = image.new_tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    image = (image - mean) / std
    return image


def predict_single(model, image_path):
    result = inference_model(model, str(image_path))
    pred = result.pred_sem_seg.data.detach().cpu().numpy()

    if pred.ndim == 4:
        pred = pred[0]

    if pred.ndim == 3:
        if pred.shape[0] == NUM_CLASSES:
            pred = np.argmax(pred, axis=0)
        elif pred.shape[0] == 1:
            pred = pred[0]
        else:
            raise RuntimeError(f'Unexpected prediction shape: {pred.shape}')

    if pred.ndim != 2:
        raise RuntimeError(f'Unexpected prediction shape: {pred.shape}')

    return pred.astype(np.uint8)


def extract_features(model, image_path, device):
    model = unwrap_model(model)
    inputs = load_image_tensor(image_path, device)
    model.eval()

    with torch.inference_mode():
        features = model.extract_analysis_features(inputs)

    return features


def feature_heatmap(feature, target_hw=None):
    x = feature.detach().float().abs().mean(dim=1)[0].cpu().numpy()

    if target_hw is not None and x.shape != target_hw:
        x = cv2.resize(x, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)

    low, high = np.percentile(x, [1, 99])

    if high <= low:
        return np.zeros_like(x, dtype=np.float32)

    x = np.clip((x - low) / (high - low), 0, 1)

    return x.astype(np.float32)


def feature_statistics(features):
    stats = {}

    for name, feature in features.items():
        x = feature.detach().float()

        stats[name] = {
            'mean': float(x.mean().item()),
            'std': float(x.std().item()),
            'mean_abs': float(x.abs().mean().item()),
            'max_abs': float(x.abs().max().item()),
            'energy': float((x ** 2).mean().sqrt().item())
        }

    return stats


def save_feature_pdf(image_paths, model, device, pdf_path, gt_paths):
    print('\n' + '=' * 80)
    print('GENERATING FEATURE VISUALIZATION PDF')
    print('=' * 80)

    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    palette = np.array(list(PALETTE.values()), dtype=np.uint8)

    def colorize_mask(mask):
        mask = np.asarray(mask).astype(np.int64)
        mask = np.clip(mask, 0, NUM_CLASSES - 1)
        return palette[mask]

    with PdfPages(pdf_path) as pdf:
        for image_path in tqdm(image_paths, desc='PDF'):
            features = extract_features(model, image_path, device)

            gt_path = gt_paths.get(image_path.name)
            pred = predict_single(model, image_path)

            image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            gt = load_gt(gt_path) if gt_path is not None else None

            fig = plt.figure(figsize=(8.27, 11.69))

            gs = fig.add_gridspec(
                10, 3, left=0.06, right=0.94, top=0.94, bottom=0.025, hspace=0.32, wspace=0.08, 
                height_ratios=[1.0, 0.08, 1.0, 0.08, 1.0, 0.08, 1.0, 0.08, 1.0, 0.08]
            )

            ax_img = fig.add_subplot(gs[0, 0])
            ax_gt = fig.add_subplot(gs[0, 1])
            ax_pred = fig.add_subplot(gs[0, 2])

            ax_img.imshow(image)
            if gt is not None:
                ax_gt.imshow(colorize_mask(gt))
            else:
                ax_gt.text(0.5, 0.5, 'No GT', ha='center', va='center')
            ax_pred.imshow(colorize_mask(pred))

            ax_img.set_title('Original Image', fontsize=9, pad=3)
            ax_gt.set_title('Ground Truth Mask', fontsize=9, pad=3)
            ax_pred.set_title('Prediction', fontsize=9, pad=3)

            for ax in [ax_img, ax_gt, ax_pred]:
                ax.axis('off')
                ax.set_aspect('equal')
                ax.set_box_aspect(1)

            stage_info = [
                ('D12', 'T1', 'Fusion1', 'Stage 1'),
                ('D3', 'T2', 'Fusion2', 'Stage 2'),
                ('D4', 'T3', 'Fusion3', 'Stage 3'),
                ('D5', 'T4', 'Fusion4', 'Stage 4')
            ]

            title_rows = [1, 3, 5, 7]
            feature_rows = [2, 4, 6, 8]

            for title_row, feature_row, (ddpm_name, sf_name, fusion_name, title) in zip(title_rows, feature_rows, stage_info):
                title_ax = fig.add_subplot(gs[title_row, :])
                title_ax.text(0.5, 0.5, title, ha='center', va='center', fontsize=9, fontweight='normal')
                title_ax.axis('off')

                target_hw = features[sf_name].shape[-2:]

                ddpm_map = feature_heatmap(features[ddpm_name], target_hw)
                sf_map = feature_heatmap(features[sf_name])
                fusion_map = feature_heatmap(features[fusion_name])

                ax1 = fig.add_subplot(gs[feature_row, 0])
                ax2 = fig.add_subplot(gs[feature_row, 1])
                ax3 = fig.add_subplot(gs[feature_row, 2])

                ax1.imshow(ddpm_map, cmap='magma')
                ax2.imshow(sf_map, cmap='magma')
                ax3.imshow(fusion_map, cmap='magma')

                ax1.set_title(f'DDPM {ddpm_name}', fontsize=8, pad=3)
                ax2.set_title(f'SegFormer {sf_name}', fontsize=8, pad=3)
                ax3.set_title(f'Fusion {fusion_name}', fontsize=8, pad=3)

                ax1.axis('off')
                ax2.axis('off')
                ax3.axis('off')

                ax1.set_aspect('equal')
                ax2.set_aspect('equal')
                ax3.set_aspect('equal')

                ax1.set_box_aspect(1)
                ax2.set_box_aspect(1)
                ax3.set_box_aspect(1)

            fig.text(0.5, 0.975, image_path.name, ha='center', va='top', fontsize=10)

            pdf.savefig(fig)
            plt.close(fig)

    print(f'[PDF] Saved: {pdf_path}')


def update_confusion_matrix(confusion, gt, pred):
    valid = (gt >= 0) & (gt < NUM_CLASSES) & (gt != IGNORE_INDEX) & (pred >= 0) & (pred < NUM_CLASSES)

    gt_valid = gt[valid]
    pred_valid = pred[valid]

    if len(gt_valid) == 0:
        return

    values = NUM_CLASSES * gt_valid + pred_valid
    confusion += np.bincount(values, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def calculate_metrics(confusion_matrix):
    intersect = np.diag(confusion_matrix).astype(np.float64)
    pred_counts = confusion_matrix.sum(axis=0).astype(np.float64)
    gt_counts = confusion_matrix.sum(axis=1).astype(np.float64)
    union = gt_counts + pred_counts - intersect

    iou = np.zeros(NUM_CLASSES, dtype=np.float64)
    acc = np.zeros(NUM_CLASSES, dtype=np.float64)

    for c in range(NUM_CLASSES):
        if c == IGNORE_INDEX:
            continue

        if gt_counts[c] == 0:
            iou[c] = 1.0 if pred_counts[c] == 0 else 0.0
            acc[c] = 1.0 if pred_counts[c] == 0 else 0.0
        else:
            iou[c] = intersect[c] / max(union[c], 1)
            acc[c] = intersect[c] / gt_counts[c]

    valid_classes = np.arange(NUM_CLASSES) != IGNORE_INDEX
    miou = float(iou[valid_classes].mean())
    macc = float(acc[valid_classes].mean())

    return iou, acc, miou, macc


def print_metrics(confusion):
    ious, accuracies, miou, macc = calculate_metrics(confusion)

    print('\n' + '=' * 80)
    print('SEGMENTATION METRICS')
    print('=' * 80)
    print(f'mIoU: {miou * 100:.2f}%')
    print(f'mAcc: {macc * 100:.2f}%')

    print(f'\n{"Class":<15} {"IoU":>10} {"Acc":>10} {"GT Pixels":>15}')

    for cls in range(NUM_CLASSES):
        if cls == IGNORE_INDEX:
            continue

        gt_pixels = confusion[cls, :].sum()

        print(f'{CLASS_NAMES[cls]:<15} {ious[cls] * 100:>9.2f}% {accuracies[cls] * 100:>9.2f}% {gt_pixels:>15,d}')

    return ious, accuracies, miou, macc


def print_confusion_pairs(confusion, top_k=15):
    pairs = []

    for gt_cls in range(NUM_CLASSES):
        if gt_cls == IGNORE_INDEX:
            continue

        for pred_cls in range(NUM_CLASSES):
            if pred_cls == IGNORE_INDEX or pred_cls == gt_cls:
                continue

            count = int(confusion[gt_cls, pred_cls])

            if count > 0:
                pairs.append((count, gt_cls, pred_cls))

    pairs.sort(reverse=True)

    print('\n' + '=' * 80)
    print(f'TOP {top_k} CONFUSION PAIRS')
    print('=' * 80)

    for count, gt_cls, pred_cls in pairs[:top_k]:
        gt_total = confusion[gt_cls, :].sum()
        ratio = count / gt_total if gt_total > 0 else 0.0

        print(f'{CLASS_NAMES[gt_cls]:<15} -> {CLASS_NAMES[pred_cls]:<15} {count:>12,d} pixels ({ratio * 100:.2f}%)')


def calculate_boundary_mask(gt, width=3):
    gt_binary = (gt != IGNORE_INDEX).astype(np.uint8)
    kernel = np.ones((width * 2 + 1, width * 2 + 1), np.uint8)
    dilated = cv2.dilate(gt_binary, kernel, iterations=1)
    eroded = cv2.erode(gt_binary, kernel, iterations=1)
    boundary = dilated != eroded

    class_boundary = np.zeros_like(gt_binary, dtype=bool)

    for cls in range(1, NUM_CLASSES):
        mask = (gt == cls).astype(np.uint8)
        dilated = cv2.dilate(mask, kernel, iterations=1)
        eroded = cv2.erode(mask, kernel, iterations=1)
        class_boundary |= dilated.astype(bool) != eroded.astype(bool)

    return boundary | class_boundary


def boundary_analysis(image_paths, gt_paths, predictions, boundary_width):
    boundary_total = 0
    boundary_wrong = 0
    interior_total = 0
    interior_wrong = 0

    for image_path in tqdm(image_paths, desc='Boundary analysis'):
        gt_path = gt_paths.get(image_path.name)

        if gt_path is None or image_path.name not in predictions:
            continue

        gt = load_gt(gt_path)
        pred = predictions[image_path.name]

        if gt.shape != pred.shape:
            print(f'[WARNING] Boundary shape mismatch: {image_path.name} GT={gt.shape}, Pred={pred.shape}')
            continue

        boundary = calculate_boundary_mask(gt, boundary_width)
        valid = (gt != IGNORE_INDEX) & (gt < NUM_CLASSES)

        boundary_valid = boundary & valid
        interior_valid = (~boundary) & valid

        boundary_total += int(boundary_valid.sum())
        boundary_wrong += int(((pred != gt) & boundary_valid).sum())

        interior_total += int(interior_valid.sum())
        interior_wrong += int(((pred != gt) & interior_valid).sum())

    boundary_error = boundary_wrong / boundary_total if boundary_total > 0 else 0.0
    interior_error = interior_wrong / interior_total if interior_total > 0 else 0.0

    print('\n' + '=' * 80)
    print('BOUNDARY / INTERIOR ERROR')
    print('=' * 80)
    print(f'Boundary error : {boundary_error * 100:.2f}%')
    print(f'Interior error : {interior_error * 100:.2f}%')
    print(f'Boundary pixels: {boundary_total:,}')
    print(f'Interior pixels: {interior_total:,}')

    if boundary_error > interior_error * 1.2:
        print('[Diagnosis] Boundary error is significantly higher.')
        print('[Diagnosis] The model likely has difficulty with object boundaries and small structures.')
    else:
        print('[Diagnosis] Boundary error is not dramatically higher than interior error.')


def print_bottleneck_diagnosis(confusion):
    ious, accuracies, miou, macc = calculate_metrics(confusion)

    print('\n' + '=' * 80)
    print('AUTOMATIC BOTTLENECK ANALYSIS')
    print('=' * 80)

    valid_classes = [cls for cls in range(1, NUM_CLASSES) if confusion[cls, :].sum() > 0]

    sorted_classes = sorted(valid_classes, key=lambda cls: ious[cls])

    print('\nWeakest classes:')

    for cls in sorted_classes[:3]:
        print(f'  {CLASS_NAMES[cls]:<15} IoU={ious[cls] * 100:.2f}% Acc={accuracies[cls] * 100:.2f}%')

    confusion_pairs = []

    for gt_cls in range(1, NUM_CLASSES):
        for pred_cls in range(1, NUM_CLASSES):
            if gt_cls == pred_cls:
                continue

            count = confusion[gt_cls, pred_cls]

            if count > 0:
                confusion_pairs.append((count, gt_cls, pred_cls))

    confusion_pairs.sort(reverse=True)

    if confusion_pairs:
        print('\nStrongest confusion:')
        for count, gt_cls, pred_cls in confusion_pairs[:5]:
            print(f'  {CLASS_NAMES[gt_cls]} -> {CLASS_NAMES[pred_cls]}: {count:,} pixels')

    class_pixel_counts = {cls: int(confusion[cls, :].sum()) for cls in valid_classes}

    small_classes = sorted(class_pixel_counts.items(), key=lambda x: x[1])

    print('\nSmallest classes by GT pixel count:')

    for cls, count in small_classes[:3]:
        print(f'  {CLASS_NAMES[cls]:<15} {count:,} pixels')

    print('\nOverall diagnosis:')

    if miou < 0.60:
        print('  [HIGH] Overall mIoU is below 60%. The model still has a major segmentation bottleneck.')
    elif miou < 0.70:
        print('  [MEDIUM] Overall mIoU is 60-70%. The model is usable but class confusion remains significant.')
    else:
        print('  [LOW] Overall mIoU is above 70%. The main issue is likely concentrated in individual classes.')

    weak_iou = np.mean([ious[cls] for cls in valid_classes if ious[cls] < 0.50])

    if weak_iou > 0:
        weak_count = sum(1 for cls in valid_classes if ious[cls] < 0.50)
        print(f'  [CLASS] {weak_count} classes have IoU below 50%.')

    if confusion_pairs:
        total_confusion = sum(x[0] for x in confusion_pairs)
        total_valid = confusion.sum() - confusion[0, :].sum()

        if total_valid > 0 and total_confusion / total_valid > 0.20:
            print('  [CONFUSION] Cross-class confusion is a major source of error.')

    vehicle_gt = confusion[8, :].sum()

    if vehicle_gt > 0:
        vehicle_iou = ious[8]
        print(f'  [VEHICLE] Vehicle IoU={vehicle_iou * 100:.2f}%.')

        if vehicle_iou < 0.50:
            print('  [VEHICLE] Vehicle is a clear weak class and may need dedicated small-object handling.')


def save_confusion_matrix(confusion, output_path):
    matrix = confusion[1:, 1:].astype(np.float64)
    row_sum = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sum, out=np.zeros_like(matrix), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax)

    labels = [CLASS_NAMES[i] for i in range(1, NUM_CLASSES)]

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Ground Truth')
    ax.set_title('Normalized Confusion Matrix')

    for i in range(normalized.shape[0]):
        for j in range(normalized.shape[1]):
            ax.text(j, i, f'{normalized[i, j] * 100:.1f}%', ha='center', va='center', fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_metrics_json(confusion, stats, output_path):
    ious, accuracies, miou, macc = calculate_metrics(confusion)
    result = {'mIoU': miou, 'mAcc': macc, 'class_metrics': {}, 'feature_statistics': stats}

    for cls in range(NUM_CLASSES):
        if cls == IGNORE_INDEX:
            continue

        result['class_metrics'][CLASS_NAMES[cls]] = {
            'class_id': cls,
            'IoU': float(ious[cls]),
            'Acc': float(accuracies[cls]),
            'gt_pixels': int(confusion[cls, :].sum())
        }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def save_prediction(pred, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred, mode='L').save(output_path)


def validate_prediction(pred):
    if pred.ndim != 2:
        return False
    if pred.min() < 0 or pred.max() >= NUM_CLASSES:
        return False
    return True


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = output_dir / 'pred_masks'
    feature_pdf = output_dir / args.pdf_name
    metrics_json = output_dir / 'analysis.json'
    confusion_png = output_dir / 'confusion_matrix.png'

    register_all_modules()

    print('\n' + '=' * 80)
    print('DDPM-SEGFORMER INDEPENDENT ANALYSIS')
    print('=' * 80)
    print(f'Config     : {args.config}')
    print(f'Checkpoint : {args.checkpoint}')
    print(f'JSON       : {args.json_path}')
    print(f'Split      : {args.split}')
    print(f'Domain     : {args.domain}')
    print(f'Output dir : {output_dir}')
    print(f'EMA        : {args.ema}')
    print(f'Device     : {args.device}')

    print('\n[1/6] Loading model...')

    model = init_model(args.config, args.checkpoint, device=args.device)
    model.eval()

    if args.ema:
        load_ema_weights(model, args.checkpoint)
        model.eval()

    images, gt_paths = collect_json_samples(args.json_path, args.split, args.domain)

    if args.sample > 0 and args.sample < len(images):
        rng = random.Random(args.seed)
        images = rng.sample(images, args.sample)
        images = sorted(images)

    print(f'\nImages: {len(images)}')

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    feature_stats_all = {}
    predictions = {}

    print('\n[2/6] Running inference...')

    for image_path in tqdm(images, desc='Inference'):
        pred = predict_single(model, image_path)

        if not validate_prediction(pred):
            print(f'[WARNING] Invalid prediction: {image_path.name}')
            continue

        predictions[image_path.name] = pred

        if args.save_mask:
            save_prediction(pred, mask_dir / image_path.name)

        gt_path = gt_paths.get(image_path.name)

        if gt_path is not None and gt_path.exists():
            gt = load_gt(gt_path)

            if gt.shape != pred.shape:
                print(f'[WARNING] Shape mismatch: {image_path.name} GT={gt.shape}, Pred={pred.shape}')
            else:
                update_confusion_matrix(confusion, gt, pred)

    print('\n[3/6] Calculating metrics...')

    ious, accuracies, miou, macc = print_metrics(confusion)
    print_confusion_pairs(confusion)
    print_bottleneck_diagnosis(confusion)
    save_confusion_matrix(confusion, confusion_png)

    boundary_analysis(images, gt_paths, predictions, args.boundary_width)

    print('\n[4/6] Analyzing feature statistics...')

    feature_sample_count = min(len(images), 20)
    feature_sample = images[:feature_sample_count]

    for image_path in tqdm(feature_sample, desc='Feature analysis'):
        features = extract_features(model, image_path, args.device)
        stats = feature_statistics(features)

        for name, values in stats.items():
            if name not in feature_stats_all:
                feature_stats_all[name] = {'mean': [], 'std': [], 'mean_abs': [], 'max_abs': [], 'energy': []}

            for key in feature_stats_all[name]:
                feature_stats_all[name][key].append(values[key])

    feature_stats_mean = {}

    for name, values in feature_stats_all.items():
        feature_stats_mean[name] = {key: float(np.mean(value)) for key, value in values.items()}

    print('\nFeature statistics:')

    print(f'{"Feature":<12} {"MeanAbs":>12} {"Std":>12} {"Energy":>12}')

    for name, values in feature_stats_mean.items():
        print(f'{name:<12} {values["mean_abs"]:>12.5f} {values["std"]:>12.5f} {values["energy"]:>12.5f}')

    save_metrics_json(confusion, feature_stats_mean, metrics_json)
    print(f'\n[Analysis] Saved: {metrics_json}')

    print('\n[5/6] Feature PDF...')

    if args.save_pdf:
        save_feature_pdf(images, model, args.device, feature_pdf, gt_paths)
    else:
        print('[PDF] Disabled. Use --save-pdf to generate it.')

    print('\n[6/6] Finished.')

    print('\n' + '=' * 80)
    print('OUTPUT')
    print('=' * 80)

    if args.save_mask:
        print(f'Prediction masks : {mask_dir}')

    print(f'Metrics JSON      : {metrics_json}')
    print(f'Confusion Matrix  : {confusion_png}')

    if args.save_pdf:
        print(f'Feature PDF       : {feature_pdf}')

    print('=' * 80)


if __name__ == '__main__':
    main()
