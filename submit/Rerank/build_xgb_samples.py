import os
import re
import sys
import json
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')
from Loveda import ddpm_sf5_train

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint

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
EVAL_CLASSES = [1, 2, 3, 4, 5, 6, 7]
FULL_NUM_CLASSES = 9
NUM_CLASSES = 7
RANDOM_SEED = 42
IGNORE_INDEX = 0

SAMPLES_PER_IMAGE = 4096
VAL_SAMPLES_PER_IMAGE = 16384

FILTER_DOMAIN = 1

TRAIN_SPLIT = 'train'
VAL_SPLIT = 'val'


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


def load_samples_from_json(json_path, split='train', domain_filter=1):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    domain_map = {
        0: 'uvdd',
        1: 'loveda',
    }

    domain_filter = domain_map.get(domain_filter, domain_filter)

    for s in data.get('samples', []):
        if s.get('split') != split:
            continue
        if domain_filter is not None and s.get('domain') != domain_filter:
            continue

        samples.append({
            'image': s['image'],
            'mask': s['mask'],
            'domain': s['domain']
        })

    print(f"[JSON] split='{split}' domain='{domain_filter}' | {len(samples)} samples")

    return samples


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    cfg.model.ddpm.checkpoint = str(find_best_checkpoint(Path('submit/work_dirs/ddpm_pretrained')))

    model = ddpm_sf5_train.MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location='cpu')

    model = model.to(device)
    model.eval()

    return model, cfg


def build_dataset(cfg, json_path, split):
    dataset_cfg = dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split=split,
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


def calculate_pixel_confusion(confusion, gt_mask, pred_mask):
    if gt_mask.shape != pred_mask.shape:
        raise ValueError(f'GT mask shape {gt_mask.shape} does not match prediction mask shape {pred_mask.shape}')

    valid = (gt_mask >= 0) & (gt_mask < FULL_NUM_CLASSES) & (gt_mask != IGNORE_INDEX)

    gt = gt_mask[valid].astype(np.int64, copy=False)
    pred = pred_mask[valid].astype(np.int64, copy=False)

    np.add.at(confusion, (gt, pred), 1)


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


def sample_one_image_random(gt_mask, probability, rng, samples_per_image):
    if gt_mask.shape[:2] != probability.shape[:2]:
        raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape}')

    if probability.shape[-1] != FULL_NUM_CLASSES:
        raise ValueError(f'Expected probability with 9 channels, got {probability.shape}')

    flat_gt = gt_mask.reshape(-1)
    flat_probability = probability.reshape(-1, FULL_NUM_CLASSES)

    valid_indices = np.flatnonzero((flat_gt >= 1) & (flat_gt <= 7))

    selected_indices = rng.choice(valid_indices, size=samples_per_image, replace=False)

    X = flat_probability[selected_indices, 1:8].astype(np.float32, copy=False)
    y = flat_gt[selected_indices].astype(np.int8, copy=False)

    if not np.all((y >= 1) & (y <= 7)):
        raise RuntimeError(f'Invalid sampled labels detected: {np.unique(y).tolist()}')

    return X, y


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
    json_path = Path('submit/domain_labels.json')
    config_path = Path('submit/Loveda/ddpm_sf5_config.py')

    checkpoint_path = find_best_checkpoint(Path('submit/work_dirs/ddpm_sf5_loveda'))

    train_output_path = Path('submit/work_dirs/rerank_xgboost/loveda_train_pixel_candidates.npz')
    val_output_path = Path('submit/work_dirs/rerank_xgboost/loveda_val_pixel_candidates.npz')

    print('=' * 80)
    print('  Build XGBoost Train / Validation Samples')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  Checkpoint      : {checkpoint_path}')
    print(f'  Train split     : {TRAIN_SPLIT}')
    print(f'  Val split       : {VAL_SPLIT}')
    print(f'  Domain          : loveda')
    print(f'  Train sampling  : RANDOM')
    print(f'  Train samples   : {SAMPLES_PER_IMAGE:,} / image')
    print(f'  Val sampling    : RANDOM')
    print(f'  Val samples     : {VAL_SAMPLES_PER_IMAGE:,} / image')
    print(f'  Random seed     : {RANDOM_SEED}')
    print(f'  Train GT        : classes 1-7')
    print(f'  Val GT          : classes 1-7')
    print(f'  Train output    : {train_output_path}')
    print(f'  Val output      : {val_output_path}')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Checkpoint file not found: {checkpoint_path}')

    train_samples = load_samples_from_json(json_path, TRAIN_SPLIT, FILTER_DOMAIN)
    val_samples = load_samples_from_json(json_path, VAL_SPLIT, FILTER_DOMAIN)

    if len(train_samples) != 2400:
        raise ValueError(f'Expected 2400 LoveDA train samples, but found {len(train_samples)}.')

    print(f'Train target samples: {len(train_samples) * SAMPLES_PER_IMAGE:,}')
    print(f'Val target samples  : {len(val_samples) * VAL_SAMPLES_PER_IMAGE:,}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'[Model] Loading SegFormer-B5 on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building LoveDA train dataset for deterministic inference...')
    train_dataset = build_dataset(cfg, json_path, TRAIN_SPLIT)

    if len(train_dataset) != len(train_samples):
        raise ValueError(f'Train dataset/sample count mismatch: dataset={len(train_dataset)}, json={len(train_samples)}')

    print('[Model] Building LoveDA val dataset for deterministic inference...')
    val_dataset = build_dataset(cfg, json_path, VAL_SPLIT)

    if len(val_dataset) != len(val_samples):
        raise ValueError(f'Val dataset/sample count mismatch: dataset={len(val_dataset)}, json={len(val_samples)}')

    train_rng = np.random.RandomState(RANDOM_SEED)
    val_rng = np.random.RandomState(RANDOM_SEED)

    X_train_list = []
    y_train_list = []

    X_val_list = []
    y_val_list = []

    train_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    val_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    print()
    print('=' * 80)
    print('  Building XGBoost Training Samples')
    print('=' * 80)

    for idx in tqdm(range(len(train_dataset)), desc='Train inference + random sampling'):
        data = train_dataset[idx]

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

        X, y = sample_one_image_random(gt_mask, probability, train_rng, SAMPLES_PER_IMAGE)

        X_train_list.append(X)
        y_train_list.append(y)

    print()
    print('=' * 80)
    print('  Building XGBoost Validation Samples')
    print('=' * 80)

    for idx in tqdm(range(len(val_dataset)), desc='Val inference + random sampling'):
        data = val_dataset[idx]

        if 'data_samples' not in data:
            raise RuntimeError(f'Val dataset sample {idx} has no data_samples.')

        data_sample = data['data_samples']

        if not hasattr(data_sample, 'gt_sem_seg'):
            raise RuntimeError(f'Val dataset sample {idx} has no gt_sem_seg.')

        gt_mask = data_sample.gt_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)

        probability = infer_probability(model, data, device)

        if probability.shape[-1] != FULL_NUM_CLASSES:
            raise ValueError(f'Expected 9-class probability, got {probability.shape}')

        if gt_mask.shape != probability.shape[:2]:
            raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape[:2]} at val dataset index {idx}')

        pred_mask = np.argmax(probability, axis=2).astype(np.uint8)

        calculate_pixel_confusion(val_confusion, gt_mask, pred_mask)

        X, y = sample_one_image_random(gt_mask, probability, val_rng, VAL_SAMPLES_PER_IMAGE)

        X_val_list.append(X)
        y_val_list.append(y)

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)

    X_val = np.concatenate(X_val_list, axis=0)
    y_val = np.concatenate(y_val_list, axis=0)

    expected_train_samples = len(train_dataset) * SAMPLES_PER_IMAGE
    expected_val_samples = len(val_dataset) * VAL_SAMPLES_PER_IMAGE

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
        num_images=np.int64(len(train_dataset))
    )

    np.savez_compressed(
        val_output_path,
        X=X_val,
        y=y_val,
        seed=np.int64(RANDOM_SEED),
        samples_per_image=np.int64(VAL_SAMPLES_PER_IMAGE),
        num_images=np.int64(len(val_dataset))
    )

    train_ious = calculate_global_iou(train_confusion, EVAL_CLASSES)
    val_ious = calculate_global_iou(val_confusion, EVAL_CLASSES)

    train_ious_7 = calculate_global_iou(train_confusion, VALID_CLASSES)
    val_ious_7 = calculate_global_iou(val_confusion, VALID_CLASSES)

    print()
    print('=' * 80)
    print('  Sampling completed')
    print('=' * 80)

    print('\nTraining set:')
    print(f'  Images                  : {len(train_dataset):,}')
    print(f'  Sampling                : RANDOM')
    print(f'  Samples/image           : {SAMPLES_PER_IMAGE:,}')
    print(f'  Actual samples          : {len(X_train):,}')
    print(f'  X shape                 : {X_train.shape}')
    print(f'  X dtype                 : {X_train.dtype}')
    print(f'  y shape                 : {y_train.shape}')
    print(f'  y dtype                 : {y_train.dtype}')
    print(f'  GT classes              : 1-7')
    print(f'  Output                  : {train_output_path}')

    print('\nValidation set:')
    print(f'  Images                  : {len(val_dataset):,}')
    print(f'  Sampling                : RANDOM')
    print(f'  Samples/image           : {VAL_SAMPLES_PER_IMAGE:,}')
    print(f'  Actual samples          : {len(X_val):,}')
    print(f'  X shape                 : {X_val.shape}')
    print(f'  X dtype                 : {X_val.dtype}')
    print(f'  y shape                 : {y_val.shape}')
    print(f'  y dtype                 : {y_val.dtype}')
    print(f'  GT classes              : 1-7')
    print(f'  Output                  : {val_output_path}')

    print_iou_result('Training global pixel IoU (classes 1-8, same as final evaluator)', train_ious, EVAL_CLASSES)
    print_iou_result('Validation global pixel IoU (classes 1-8, same as final evaluator)', val_ious, EVAL_CLASSES)

    print_iou_result('Training global pixel IoU (classes 1-7, XGBoost classes)', train_ious_7, VALID_CLASSES)
    print_iou_result('Validation global pixel IoU (classes 1-7, XGBoost classes)', val_ious_7, VALID_CLASSES)

    print('=' * 80)


if __name__ == '__main__':
    main()
