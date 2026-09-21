import os
import sys
import json
import hashlib
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'QuadHead')
import sf5_loveda_train

from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmengine.dataset import Compose

from mmseg.registry import DATASETS
from mmseg.utils import register_all_modules


CLASS_NAMES = {
    1: 'background',
    2: 'building',
    3: 'road',
    4: 'water',
    5: 'barren',
    6: 'vegetation',
    7: 'agricultural',
    8: 'vehicle'
}

VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7]
EVAL_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8]
FULL_NUM_CLASSES = 9
NUM_CLASSES = 7
RANDOM_SEED = 42
IGNORE_INDEX = 0

SAMPLES_PER_IMAGE = 65536
VAL_SAMPLES_PER_IMAGE = 4096

TOP1_THRESHOLD = 0.80

FILTER_DOMAIN = 1
FILTER_SPLIT = 'val'

JSON_PATH = 'Domain/work_dirs/domain_labels.json'
CONFIG_PATH = 'QuadHead/sf5_loveda_config.py'
CHECKPOINT_PATH = 'checkpoints/sf5_loveda/best_t1_e15.pth'

TRAIN_OUTPUT_PATH = 'scripts/work_dirs/rerank_xgboost/loveda_train_pixel_candidates.npz'
VAL_OUTPUT_PATH = 'scripts/work_dirs/rerank_xgboost/loveda_val_pixel_candidates.npz'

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


def file_md5(path):
    md5 = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            md5.update(chunk)
    return md5.hexdigest()


def load_samples_from_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    for s in data.get('samples', []):
        if s.get('split') != FILTER_SPLIT:
            continue
        if FILTER_DOMAIN is not None and s.get('domain') != FILTER_DOMAIN:
            continue

        samples.append({
            'img_path': s['img_path'],
            'mask_path': s['mask_path'],
            'domain': s['domain'],
            'domain_name': s['domain_name']
        })

    print(f"[JSON] split='{FILTER_SPLIT}' domain='{FILTER_DOMAIN}' | {len(samples)} samples")

    return samples


def load_exclude_md5(json_path):
    exclude_md5 = set()

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    records = data.get('samples', [])
    test_loveda = [s for s in records if s.get('split') == 'test' and s.get('domain_name') == 'LoveDA']

    for s in tqdm(test_loveda, desc='Calculating JSON image MD5', ncols=100):
        img_path = s.get('img_path')

        if not img_path:
            continue

        if not os.path.isabs(img_path):
            img_path = os.path.abspath(img_path)

        if not os.path.exists(img_path):
            continue

        exclude_md5.add(file_md5(img_path))

    print(f"[JSON] LoveDA test images excluded by MD5: {len(exclude_md5)}")

    return exclude_md5


def collect_large_val_samples(exclude_md5):
    samples = []
    total_count = 0
    excluded_count = 0
    missing_mask_count = 0
    all_images = []

    for image_dir, mask_dir in zip(LOVE_DA_IMAGES, LOVE_DA_MASKS):
        image_files = sorted([f for f in os.listdir(image_dir) if f.lower().endswith('.png')])
        for filename in image_files:
            all_images.append((image_dir, mask_dir, filename))

    for image_dir, mask_dir, filename in tqdm(all_images, desc='Collecting large Val', ncols=100):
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
    print(f'Val      : {len(samples)}')
    print('=' * 70)

    if len(samples) != 1669:
        raise ValueError(f'Expected 1669 large Val samples, but found {len(samples)}.')

    return samples


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    model = sf5_loveda_train.MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location='cpu')

    model = model.to(device)
    model.eval()

    return model, cfg


def build_dataset(cfg, json_path):
    dataset_cfg = dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split=FILTER_SPLIT,
        domain_filter=FILTER_DOMAIN,
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=cfg.val_pipeline
    )

    dataset = DATASETS.build(dataset_cfg)

    return dataset


def build_inference_pipeline(cfg):
    pipeline_cfg = []

    for transform in cfg.val_pipeline:
        transform = dict(transform)
        transform_type = transform.get('type')

        if transform_type == 'LoadAnnotations':
            continue

        pipeline_cfg.append(transform)

    return Compose(pipeline_cfg)


@torch.no_grad()
def infer_probability(model, data, device):
    data_batch = {
        'inputs': data['inputs'].unsqueeze(0) if data['inputs'].dim() == 3 else data['inputs'],
        'data_samples': [data['data_samples']]
    }

    data_batch = model.data_preprocessor(data_batch, False)

    outputs = model.forward(**data_batch, mode='tensor')

    if isinstance(outputs, (list, tuple)):
        outputs = outputs[0]

    if outputs.dim() != 4:
        raise RuntimeError(f'Unexpected model output shape: {tuple(outputs.shape)}')

    outputs = F.interpolate(outputs, size=(1024, 1024), mode='bilinear', align_corners=False)

    probability = F.softmax(outputs.float(), dim=1)

    return probability[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


@torch.no_grad()
def infer_probability_from_image(model, image_path, infer_pipeline):
    data = infer_pipeline({'img_path': str(image_path)})

    if 'inputs' not in data:
        raise RuntimeError(f'Inference pipeline produced no inputs: {image_path}')

    data_batch = {
        'inputs': data['inputs'].unsqueeze(0) if data['inputs'].dim() == 3 else data['inputs'],
        'data_samples': [data.get('data_samples', None)]
    }

    data_batch = model.data_preprocessor(data_batch, False)

    outputs = model.forward(**data_batch, mode='tensor')

    if isinstance(outputs, (list, tuple)):
        outputs = outputs[0]

    if outputs.dim() != 4:
        raise RuntimeError(f'Unexpected model output shape: {tuple(outputs.shape)}')

    outputs = F.interpolate(outputs, size=(1024, 1024), mode='bilinear', align_corners=False)

    probability = F.softmax(outputs.float(), dim=1)

    return probability[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def calculate_pixel_confusion(confusion, gt_mask, pred_mask):
    if gt_mask.shape != pred_mask.shape:
        raise ValueError(f'GT mask shape {gt_mask.shape} does not match prediction mask shape {pred_mask.shape}')

    valid = (gt_mask >= 0) & (gt_mask < FULL_NUM_CLASSES) & (gt_mask != IGNORE_INDEX)

    gt = gt_mask[valid].astype(np.int64, copy=False)
    pred = pred_mask[valid].astype(np.int64, copy=False)

    np.add.at(confusion, (gt, pred), 1)


def calculate_filtered_confusion(confusion, gt_mask, probability, top1_threshold):
    if gt_mask.shape != probability.shape[:2]:
        raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape}')

    top1_confidence = np.max(probability, axis=2)
    pred_mask = np.argmax(probability, axis=2)

    valid = (gt_mask >= 1) & (gt_mask <= 7) & (top1_confidence <= top1_threshold)

    gt = gt_mask[valid].astype(np.int64, copy=False)
    pred = pred_mask[valid].astype(np.int64, copy=False)

    np.add.at(confusion, (gt, pred), 1)

    return int(np.count_nonzero(valid))


def calculate_global_iou(confusion, class_ids):
    ious = {}

    for class_id in class_ids:
        tp = confusion[class_id, class_id]
        fn = confusion[class_id, :].sum() - tp
        fp = confusion[:, class_id].sum() - tp
        union = tp + fn + fp

        if union > 0:
            ious[class_id] = tp / union

    return ious


def sample_one_image_random(gt_mask, probability, rng, samples_per_image, top1_threshold):
    if gt_mask.shape[:2] != probability.shape[:2]:
        raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape}')

    if probability.shape[-1] != FULL_NUM_CLASSES:
        raise ValueError(f'Expected probability with 9 channels, got {probability.shape}')

    flat_gt = gt_mask.reshape(-1)
    flat_probability = probability.reshape(-1, FULL_NUM_CLASSES)

    top1_confidence = np.max(flat_probability, axis=1)

    valid_indices = np.flatnonzero((flat_gt >= 1) & (flat_gt <= 7) & (top1_confidence <= top1_threshold))

    if len(valid_indices) < samples_per_image:
        return None, None, len(valid_indices)

    selected_indices = rng.choice(valid_indices, size=samples_per_image, replace=False)

    X = flat_probability[selected_indices, 1:8].astype(np.float32, copy=False)
    y = flat_gt[selected_indices].astype(np.int8, copy=False)

    if not np.all((y >= 1) & (y <= 7)):
        raise RuntimeError(f'Invalid sampled labels detected: {np.unique(y).tolist()}')

    return X, y, len(valid_indices)


def print_iou_result(title, ious, class_ids):
    print(f'\n{title}:')
    miou = []

    for class_id in class_ids:
        if class_id in ious:
            iou = ious[class_id]
            miou.append(iou)
            print(f'  {class_id} {CLASS_NAMES[class_id]:<12}: {iou * 100:.4f}%')
        else:
            print(f'  {class_id} {CLASS_NAMES[class_id]:<12}: N/A')

    if miou:
        print(f'  {"mIoU":<15}: {np.mean(miou) * 100:.4f}%')

    return np.mean(miou) if miou else float('nan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-path', type=str, default=JSON_PATH)
    parser.add_argument('--config', type=str, default=CONFIG_PATH)
    parser.add_argument('--checkpoint', type=str, default=CHECKPOINT_PATH)
    parser.add_argument('--train-output', type=str, default=TRAIN_OUTPUT_PATH)
    parser.add_argument('--val-output', type=str, default=VAL_OUTPUT_PATH)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--top1-threshold', type=float, default=TOP1_THRESHOLD)
    args = parser.parse_args()

    if not 0.0 < args.top1_threshold <= 1.0:
        raise ValueError(f'--top1-threshold must be in (0, 1], got {args.top1_threshold}')

    json_path = Path(args.json_path)
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    train_output_path = Path(args.train_output)
    val_output_path = Path(args.val_output)

    print('=' * 80)
    print('  Build XGBoost Train / Validation Samples')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  Checkpoint      : {checkpoint_path}')
    print(f'  Train sampling  : RANDOM')
    print(f'  Train samples   : {SAMPLES_PER_IMAGE:,} / image')
    print(f'  Val sampling    : RANDOM')
    print(f'  Val samples     : {VAL_SAMPLES_PER_IMAGE:,} / image')
    print(f'  Random seed     : {RANDOM_SEED}')
    print(f'  Top-1 threshold : {args.top1_threshold:.2f}')
    print(f'  Train filter    : GT classes 1-7 AND Top-1 <= {args.top1_threshold:.2f}')
    print(f'  Val filter      : GT classes 1-7 AND Top-1 <= {args.top1_threshold:.2f}')
    print(f'  Train output    : {train_output_path}')
    print(f'  Val output      : {val_output_path}')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Checkpoint file not found: {checkpoint_path}')

    train_samples = load_samples_from_json(json_path)

    if len(train_samples) != 212:
        raise ValueError(f'Expected 212 LoveDA train samples, but found {len(train_samples)}.')

    exclude_md5 = load_exclude_md5(json_path)
    val_samples = collect_large_val_samples(exclude_md5)

    print(f'Train target samples: {len(train_samples) * SAMPLES_PER_IMAGE:,}')
    print(f'Val target samples  : {len(val_samples) * VAL_SAMPLES_PER_IMAGE:,}')

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f'[Model] Loading SegFormer-B5 on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building LoveDA train dataset for deterministic inference...')
    dataset = build_dataset(cfg, json_path)

    if len(dataset) != len(train_samples):
        raise ValueError(f'Dataset/sample count mismatch: dataset={len(dataset)}, json={len(train_samples)}')

    print('[Model] Building LoveDA validation inference pipeline...')
    infer_pipeline = build_inference_pipeline(cfg)

    train_rng = np.random.RandomState(RANDOM_SEED)
    val_rng = np.random.RandomState(RANDOM_SEED)

    X_train_list = []
    y_train_list = []

    X_val_list = []
    y_val_list = []

    train_used_images = 0
    train_skipped_images = 0
    val_used_images = 0
    val_skipped_images = 0

    train_skipped_names = []
    val_skipped_names = []

    train_available_pixels = 0
    train_total_valid_pixels = 0
    val_available_pixels = 0
    val_total_valid_pixels = 0

    train_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    val_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    train_filtered_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    val_filtered_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    train_filtered_pixels = 0
    val_filtered_pixels = 0

    print()
    print('=' * 80)
    print('  Building XGBoost Training Samples')
    print('=' * 80)

    for idx in tqdm(range(len(dataset)), desc='Train inference + random sampling'):
        data = dataset[idx]

        if 'data_samples' not in data:
            raise RuntimeError(f'Dataset sample {idx} has no data_samples.')

        data_sample = data['data_samples']

        if not hasattr(data_sample, 'gt_sem_seg'):
            raise RuntimeError(f'Dataset sample {idx} has no gt_sem_seg.')

        gt_mask = data_sample.gt_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)

        probability = infer_probability(model, data, device)

        if probability.shape[-1] != FULL_NUM_CLASSES:
            raise ValueError(f'Expected 9-class probability, got {probability.shape}')

        if gt_mask.shape != probability.shape[:2]:
            raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape[:2]} at dataset index {idx}')

        pred_mask = np.argmax(probability, axis=2).astype(np.uint8)

        calculate_pixel_confusion(train_confusion, gt_mask, pred_mask)

        filtered_pixels = calculate_filtered_confusion(train_filtered_confusion, gt_mask, probability, args.top1_threshold)
        train_filtered_pixels += filtered_pixels

        total_valid_pixels = int(np.count_nonzero((gt_mask >= 1) & (gt_mask <= 7)))

        X, y, available_pixels = sample_one_image_random(gt_mask, probability, train_rng, SAMPLES_PER_IMAGE, args.top1_threshold)

        train_total_valid_pixels += total_valid_pixels
        train_available_pixels += available_pixels

        if X is None:
            train_skipped_images += 1
            train_skipped_names.append(train_samples[idx]['img_path'])
            continue

        X_train_list.append(X)
        y_train_list.append(y)
        train_used_images += 1

    print()
    print('=' * 80)
    print('  Building XGBoost Validation Samples')
    print('=' * 80)

    for image_path, mask_path, filename in tqdm(val_samples, desc='Val inference + random sampling'):
        image_path = Path(image_path)
        mask_path = Path(mask_path)

        if not image_path.exists():
            raise FileNotFoundError(f'Image not found: {image_path}')

        if not mask_path.exists():
            raise FileNotFoundError(f'Mask not found: {mask_path}')

        mask = np.asarray(Image.open(mask_path), dtype=np.uint8)

        probability = infer_probability_from_image(model, str(image_path), infer_pipeline)

        if probability.shape[-1] != FULL_NUM_CLASSES:
            raise ValueError(f'Expected 9-class probability, got {probability.shape}: {image_path}')

        if mask.shape != probability.shape[:2]:
            raise ValueError(f'Mask shape {mask.shape} does not match probability shape {probability.shape[:2]}: {image_path}')

        pred_mask = np.argmax(probability, axis=2).astype(np.uint8)

        calculate_pixel_confusion(val_confusion, mask, pred_mask)

        filtered_pixels = calculate_filtered_confusion(val_filtered_confusion, mask, probability, args.top1_threshold)
        val_filtered_pixels += filtered_pixels

        total_valid_pixels = int(np.count_nonzero((mask >= 1) & (mask <= 7)))

        X, y, available_pixels = sample_one_image_random(mask, probability, val_rng, VAL_SAMPLES_PER_IMAGE, args.top1_threshold)

        val_total_valid_pixels += total_valid_pixels
        val_available_pixels += available_pixels

        if X is None:
            val_skipped_images += 1
            val_skipped_names.append(str(image_path))
            continue

        X_val_list.append(X)
        y_val_list.append(y)
        val_used_images += 1

    if not X_train_list:
        raise RuntimeError('No training images passed the Top-1 threshold filter.')

    if not X_val_list:
        raise RuntimeError('No validation images passed the Top-1 threshold filter.')

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)

    X_val = np.concatenate(X_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)

    expected_train_samples = train_used_images * SAMPLES_PER_IMAGE
    expected_val_samples = val_used_images * VAL_SAMPLES_PER_IMAGE

    if len(X_train) != expected_train_samples:
        raise RuntimeError(f'Final train sample count mismatch: {len(X_train)} != {expected_train_samples}')

    if len(X_val) != expected_val_samples:
        raise RuntimeError(f'Final val sample count mismatch: {len(X_val)} != {expected_val_samples}')

    train_output_path.parent.mkdir(parents=True, exist_ok=True)
    val_output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        train_output_path,
        X=X_train,
        y=y_train,
        seed=np.int64(RANDOM_SEED),
        samples_per_image=np.int64(SAMPLES_PER_IMAGE),
        num_images=np.int64(train_used_images),
        skipped_images=np.int64(train_skipped_images),
        top1_threshold=np.float32(args.top1_threshold)
    )

    np.savez_compressed(
        val_output_path,
        X=X_val,
        y=y_val,
        seed=np.int64(RANDOM_SEED),
        samples_per_image=np.int64(VAL_SAMPLES_PER_IMAGE),
        num_images=np.int64(val_used_images),
        skipped_images=np.int64(val_skipped_images),
        top1_threshold=np.float32(args.top1_threshold)
    )

    train_skipped_path = train_output_path.with_suffix('.skipped.txt')
    val_skipped_path = val_output_path.with_suffix('.skipped.txt')

    with open(train_skipped_path, 'w', encoding='utf-8') as f:
        for name in train_skipped_names:
            f.write(str(name) + '\n')

    with open(val_skipped_path, 'w', encoding='utf-8') as f:
        for name in val_skipped_names:
            f.write(str(name) + '\n')

    train_ious = calculate_global_iou(train_confusion, EVAL_CLASSES)
    val_ious = calculate_global_iou(val_confusion, EVAL_CLASSES)

    train_ious_7 = calculate_global_iou(train_confusion, VALID_CLASSES)
    val_ious_7 = calculate_global_iou(val_confusion, VALID_CLASSES)

    train_filtered_ious = calculate_global_iou(train_filtered_confusion, VALID_CLASSES)
    val_filtered_ious = calculate_global_iou(val_filtered_confusion, VALID_CLASSES)

    train_filter_ratio = train_available_pixels / train_total_valid_pixels if train_total_valid_pixels > 0 else 0.0
    val_filter_ratio = val_available_pixels / val_total_valid_pixels if val_total_valid_pixels > 0 else 0.0

    train_filtered_ratio = train_filtered_pixels / train_total_valid_pixels if train_total_valid_pixels > 0 else 0.0
    val_filtered_ratio = val_filtered_pixels / val_total_valid_pixels if val_total_valid_pixels > 0 else 0.0

    print()
    print('=' * 80)
    print('  Sampling completed')
    print('=' * 80)

    print('\nTraining set:')
    print(f'  Original images         : {len(dataset):,}')
    print(f'  Used images             : {train_used_images:,}')
    print(f'  Skipped images          : {train_skipped_images:,}')
    print(f'  Sampling               : RANDOM')
    print(f'  Samples/image          : {SAMPLES_PER_IMAGE:,}')
    print(f'  Actual samples          : {len(X_train):,}')
    print(f'  X shape                : {X_train.shape}')
    print(f'  X dtype                : {X_train.dtype}')
    print(f'  y shape                : {y_train.shape}')
    print(f'  y dtype                : {y_train.dtype}')
    print(f'  Top-1 threshold        : {args.top1_threshold:.2f}')
    print(f'  Valid GT pixels 1-7    : {train_total_valid_pixels:,}')
    print(f'  Eligible pixels        : {train_available_pixels:,}')
    print(f'  Eligible ratio         : {train_filter_ratio * 100:.4f}%')
    print(f'  Filtered eval pixels   : {train_filtered_pixels:,}')
    print(f'  Filtered eval ratio    : {train_filtered_ratio * 100:.4f}%')
    print(f'  Output                 : {train_output_path}')
    print(f'  Skipped list           : {train_skipped_path}')

    print('\nValidation set:')
    print(f'  Original images         : {len(val_samples):,}')
    print(f'  Used images             : {val_used_images:,}')
    print(f'  Skipped images          : {val_skipped_images:,}')
    print(f'  Sampling               : RANDOM')
    print(f'  Samples/image          : {VAL_SAMPLES_PER_IMAGE:,}')
    print(f'  Actual samples          : {len(X_val):,}')
    print(f'  X shape                : {X_val.shape}')
    print(f'  X dtype                : {X_val.dtype}')
    print(f'  y shape                : {y_val.shape}')
    print(f'  y dtype                : {y_val.dtype}')
    print(f'  Top-1 threshold        : {args.top1_threshold:.2f}')
    print(f'  Valid GT pixels 1-7    : {val_total_valid_pixels:,}')
    print(f'  Eligible pixels        : {val_available_pixels:,}')
    print(f'  Eligible ratio         : {val_filter_ratio * 100:.4f}%')
    print(f'  Filtered eval pixels   : {val_filtered_pixels:,}')
    print(f'  Filtered eval ratio    : {val_filtered_ratio * 100:.4f}%')
    print(f'  Output                 : {val_output_path}')
    print(f'  Skipped list           : {val_skipped_path}')

    print_iou_result('Training global pixel IoU (classes 1-8, same as final evaluator)', train_ious, EVAL_CLASSES)
    print_iou_result('Validation global pixel IoU (classes 1-8, same as final evaluator)', val_ious, EVAL_CLASSES)

    print_iou_result('Training global pixel IoU (classes 1-7, XGBoost classes)', train_ious_7, VALID_CLASSES)
    print_iou_result('Validation global pixel IoU (classes 1-7, XGBoost classes)', val_ious_7, VALID_CLASSES)

    print_iou_result(f'Training SegFormer IoU on filtered pixels (GT 1-7, Top-1 <= {args.top1_threshold:.2f})', train_filtered_ious, VALID_CLASSES)
    print_iou_result(f'Validation SegFormer IoU on filtered pixels (GT 1-7, Top-1 <= {args.top1_threshold:.2f})', val_filtered_ious, VALID_CLASSES)

    print('=' * 80)


if __name__ == '__main__':
    main()
