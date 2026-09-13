import os
import sys
import json
import hashlib
import argparse
import time
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

from numba import cuda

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
IGNORE_INDEX = 0

FILTER_DOMAIN = 1
FILTER_SPLIT = 'val'

JSON_PATH = 'Domain/work_dirs/domain_labels.json'
CONFIG_PATH = 'QuadHead/sf5_loveda_config.py'
CHECKPOINT_PATH = 'checkpoints/sf5_loveda/best_t1_e15.pth'

FP16_MODEL = 'scripts/work_dirs/rerank_xgboost/xgboost_depth8_lr0.025_mcw1_180_fp16.npz'
OUTPUT_PATH = 'scripts/work_dirs/rerank_xgboost/final_loveda_rerank_result.txt'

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


def load_small_val_samples(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    for s in data.get('samples', []):
        if s.get('split') != FILTER_SPLIT:
            continue
        if FILTER_DOMAIN is not None and s.get('domain') != FILTER_DOMAIN:
            continue

        image_path = s.get('img_path')
        mask_path = s.get('mask_path')

        if not image_path or not mask_path:
            continue

        if not os.path.isabs(image_path):
            image_path = os.path.abspath(image_path)

        if not os.path.isabs(mask_path):
            mask_path = os.path.abspath(mask_path)

        if not os.path.exists(image_path):
            raise FileNotFoundError(f'Image not found: {image_path}')

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f'Mask not found: {mask_path}')

        samples.append((image_path, mask_path, os.path.basename(image_path)))

    print(f"[JSON] split='{FILTER_SPLIT}' domain='{FILTER_DOMAIN}' | {len(samples)} small Val samples")

    if len(samples) != 212:
        raise ValueError(f'Expected 212 small Val samples, but found {len(samples)}.')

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
def infer_probability(model, data):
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


def load_fp16_model(model_path):
    data = np.load(model_path, allow_pickle=False)

    model = {
        'thresholds': data['thresholds'],
        'left': data['left'],
        'right': data['right'],
        'default_left': data['default_left'],
        'leaf': data['leaf'],
        'base_score': data['base_score'],
        'tree_class': data['tree_class'],
        'tree_root': data['tree_root']
    }

    print('=' * 80)
    print('  FP16 XGBoost Model')
    print('=' * 80)
    print(f'  Model          : {model_path}')
    print(f'  Trees          : {len(model["tree_root"]):,}')
    print(f'  Nodes          : {len(model["thresholds"]):,}')
    print(f'  Threshold dtype: {model["thresholds"].dtype}')
    print(f'  Leaf dtype     : {model["leaf"].dtype}')
    print('=' * 80)

    return model


@cuda.jit
def custom_tree_predict_fp16_kernel(X, thresholds, left, right, default_left, leaf, tree_root, tree_class, margins):
    row = cuda.grid(1)

    if row >= X.shape[0]:
        return

    num_trees = tree_root.shape[0]

    for tree_idx in range(num_trees):
        node = tree_root[tree_idx]

        while True:
            threshold = thresholds[node]

            if threshold != threshold:
                margins[row, tree_class[tree_idx]] += leaf[node]
                break

            feature = right[node]

            if feature < 0:
                margins[row, tree_class[tree_idx]] += leaf[node]
                break

            value = X[row, feature]

            if value < threshold:
                node = left[node]
            else:
                node = right[node]


def move_model_to_gpu(model):
    gpu_model = {
        'thresholds': cuda.to_device(model['thresholds']),
        'left': cuda.to_device(model['left']),
        'right': cuda.to_device(model['right']),
        'default_left': cuda.to_device(model['default_left']),
        'leaf': cuda.to_device(model['leaf']),
        'tree_root': cuda.to_device(model['tree_root']),
        'tree_class': cuda.to_device(model['tree_class'])
    }

    return gpu_model


def gpu_predict_fp16(X, model, gpu_model):
    X_gpu = cuda.to_device(np.ascontiguousarray(X, dtype=np.float32))

    margins = np.zeros((X.shape[0], NUM_CLASSES), dtype=np.float32)
    margins += model['base_score'].astype(np.float32)

    margins_gpu = cuda.to_device(margins)

    threads = 128
    blocks = (X.shape[0] + threads - 1) // threads

    custom_tree_predict_fp16_kernel[blocks, threads](
        X_gpu,
        gpu_model['thresholds'],
        gpu_model['left'],
        gpu_model['right'],
        gpu_model['default_left'],
        gpu_model['leaf'],
        gpu_model['tree_root'],
        gpu_model['tree_class'],
        margins_gpu
    )

    cuda.synchronize()

    return margins_gpu.copy_to_host()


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


def calculate_pixel_accuracy(confusion):
    total = confusion.sum()
    correct = np.trace(confusion)

    if total == 0:
        return float('nan')

    return correct / total


def print_metrics(title, original_ious, original_miou, original_pixel_acc, rerank_ious, rerank_miou, rerank_pixel_acc):
    print()
    print('=' * 100)
    print(f'  {title}')
    print('=' * 100)
    print(f'{"Class":15s} {"SegFormer":>15s} {"XGBoost":>15s} {"Improvement":>15s}')
    print('-' * 100)

    for class_id in EVAL_CLASSES:
        original = original_ious.get(class_id, float('nan')) * 100
        rerank = rerank_ious.get(class_id, float('nan')) * 100

        if np.isfinite(original) and np.isfinite(rerank):
            improvement = rerank - original
            print(f'{CLASS_NAMES[class_id]:15s} {original:14.4f}% {rerank:14.4f}% {improvement:+14.4f}%')
        else:
            print(f'{CLASS_NAMES[class_id]:15s} {"N/A":>14s} {"N/A":>14s} {"N/A":>14s}')

    print('-' * 100)
    print(f'{"mIoU":15s} {original_miou * 100:14.4f}% {rerank_miou * 100:14.4f}% {(rerank_miou - original_miou) * 100:+14.4f}%')
    print(f'{"Pixel Accuracy":15s} {original_pixel_acc * 100:14.4f}% {rerank_pixel_acc * 100:14.4f}% {(rerank_pixel_acc - original_pixel_acc) * 100:+14.4f}%')
    print('=' * 100)


def evaluate_samples(title, samples, model, infer_pipeline, gpu_model, xgb_model, use_dataset=False, dataset=None):
    original_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    rerank_confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    total_time = 0.0
    xgb_time = 0.0

    print()
    print('=' * 80)
    print(f'  Evaluating {title}')
    print(f'  Images: {len(samples)}')
    print('=' * 80)

    if use_dataset:
        iterator = enumerate(dataset)
        progress_desc = f'{title} SegFormer + XGBoost'
    else:
        iterator = enumerate(samples)
        progress_desc = f'{title} SegFormer + XGBoost'

    for idx, item in tqdm(iterator, total=len(samples), desc=progress_desc, ncols=100):
        start_time = time.time()

        if use_dataset:
            data = item

            if 'data_samples' not in data:
                raise RuntimeError(f'Dataset sample {idx} has no data_samples.')

            data_sample = data['data_samples']

            if not hasattr(data_sample, 'gt_sem_seg'):
                raise RuntimeError(f'Dataset sample {idx} has no gt_sem_seg.')

            gt_mask = data_sample.gt_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)
            probability = infer_probability(model, data)
        else:
            image_path, mask_path, filename = item

            image_path = Path(image_path)
            mask_path = Path(mask_path)

            if not image_path.exists():
                raise FileNotFoundError(f'Image not found: {image_path}')

            if not mask_path.exists():
                raise FileNotFoundError(f'Mask not found: {mask_path}')

            gt_mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
            probability = infer_probability_from_image(model, str(image_path), infer_pipeline)

        if probability.shape[-1] != FULL_NUM_CLASSES:
            raise ValueError(f'Expected 9-class probability, got {probability.shape}')

        if gt_mask.shape != probability.shape[:2]:
            raise ValueError(f'GT mask shape {gt_mask.shape} does not match probability shape {probability.shape[:2]} at index {idx}')

        pred_mask = np.argmax(probability, axis=2).astype(np.uint8)

        calculate_pixel_confusion(original_confusion, gt_mask, pred_mask)

        xgb_input = probability[:, :, 1:8].reshape(-1, NUM_CLASSES).astype(np.float32, copy=False)

        xgb_start = time.time()
        margins = gpu_predict_fp16(xgb_input, xgb_model, gpu_model)
        xgb_time += time.time() - xgb_start

        rerank_pred = np.argmax(margins, axis=1).astype(np.uint8) + 1
        rerank_pred = rerank_pred.reshape(1024, 1024)

        calculate_pixel_confusion(rerank_confusion, gt_mask, rerank_pred)

        total_time += time.time() - start_time

    original_ious = calculate_global_iou(original_confusion, EVAL_CLASSES)
    rerank_ious = calculate_global_iou(rerank_confusion, EVAL_CLASSES)

    original_miou = np.mean([original_ious[c] for c in EVAL_CLASSES if c in original_ious])
    rerank_miou = np.mean([rerank_ious[c] for c in EVAL_CLASSES if c in rerank_ious])

    original_pixel_acc = calculate_pixel_accuracy(original_confusion)
    rerank_pixel_acc = calculate_pixel_accuracy(rerank_confusion)

    print_metrics(
        title,
        original_ious,
        original_miou,
        original_pixel_acc,
        rerank_ious,
        rerank_miou,
        rerank_pixel_acc
    )

    print(f'\n{title} timing:')
    print(f'  Total time       : {total_time:.3f} s')
    print(f'  Average/image    : {total_time / len(samples) * 1000:.3f} ms')
    print(f'  FPS              : {len(samples) / total_time:.3f}')
    print(f'  XGBoost time     : {xgb_time:.3f} s')
    print(f'  XGBoost/image    : {xgb_time / len(samples) * 1000:.3f} ms')
    print(f'  XGBoost FPS      : {len(samples) / xgb_time:.3f}')

    return {
        'title': title,
        'num_images': len(samples),
        'original_ious': original_ious,
        'rerank_ious': rerank_ious,
        'original_miou': original_miou,
        'rerank_miou': rerank_miou,
        'original_pixel_acc': original_pixel_acc,
        'rerank_pixel_acc': rerank_pixel_acc,
        'total_time': total_time,
        'xgb_time': xgb_time
    }


def save_results(output_path, small_result, large_result):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=' * 110 + '\n')
        f.write('SegFormer vs FP16 XGBoost Rerank - LoveDA Validation Comparison\n')
        f.write('=' * 110 + '\n')
        f.write('XGBoost model: xgboost_depth8_lr0.025_mcw1_180_fp16.npz\n')
        f.write('\n')

        for result in [small_result, large_result]:
            f.write('=' * 110 + '\n')
            f.write(f'{result["title"]}\n')
            f.write('=' * 110 + '\n')
            f.write(f'Images: {result["num_images"]}\n')
            f.write(f'Total time: {result["total_time"]:.3f} s\n')
            f.write(f'Average time/image: {result["total_time"] / result["num_images"] * 1000:.3f} ms\n')
            f.write(f'FPS: {result["num_images"] / result["total_time"]:.3f}\n')
            f.write(f'XGBoost time: {result["xgb_time"]:.3f} s\n')
            f.write(f'XGBoost/image: {result["xgb_time"] / result["num_images"] * 1000:.3f} ms\n')
            f.write(f'XGBoost FPS: {result["num_images"] / result["xgb_time"]:.3f}\n')
            f.write('\n')
            f.write(f'{"Class":15s} {"SegFormer IoU":>18s} {"XGBoost IoU":>18s} {"Improvement":>18s}\n')
            f.write('-' * 110 + '\n')

            for class_id in EVAL_CLASSES:
                original = result['original_ious'].get(class_id, float('nan')) * 100
                rerank = result['rerank_ious'].get(class_id, float('nan')) * 100

                if np.isfinite(original) and np.isfinite(rerank):
                    improvement = rerank - original
                    f.write(f'{CLASS_NAMES[class_id]:15s} {original:17.4f}% {rerank:17.4f}% {improvement:+17.4f}%\n')
                else:
                    f.write(f'{CLASS_NAMES[class_id]:15s} {"N/A":>17s} {"N/A":>17s} {"N/A":>17s}\n')

            f.write('-' * 110 + '\n')
            f.write(f'{"mIoU":15s} {result["original_miou"] * 100:17.4f}% {result["rerank_miou"] * 100:17.4f}% {(result["rerank_miou"] - result["original_miou"]) * 100:+17.4f}%\n')
            f.write(f'{"Pixel Accuracy":15s} {result["original_pixel_acc"] * 100:17.4f}% {result["rerank_pixel_acc"] * 100:17.4f}% {(result["rerank_pixel_acc"] - result["original_pixel_acc"]) * 100:+17.4f}%\n')
            f.write('=' * 110 + '\n')
            f.write('\n')

        f.write('=' * 110 + '\n')
        f.write('Small Val vs Large Val Summary\n')
        f.write('=' * 110 + '\n')
        f.write(f'{"Dataset":20s} {"Images":>10s} {"SegFormer mIoU":>18s} {"XGBoost mIoU":>18s} {"Improvement":>18s}\n')
        f.write('-' * 110 + '\n')
        f.write(f'{"Small Val":20s} {small_result["num_images"]:10d} {small_result["original_miou"] * 100:17.4f}% {small_result["rerank_miou"] * 100:17.4f}% {(small_result["rerank_miou"] - small_result["original_miou"]) * 100:+.4f}%\n')
        f.write(f'{"Large Val":20s} {large_result["num_images"]:10d} {large_result["original_miou"] * 100:17.4f}% {large_result["rerank_miou"] * 100:17.4f}% {(large_result["rerank_miou"] - large_result["original_miou"]) * 100:+.4f}%\n')
        f.write('=' * 110 + '\n')

    print(f'\nResult saved to: {output_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-path', type=str, default=JSON_PATH)
    parser.add_argument('--config', type=str, default=CONFIG_PATH)
    parser.add_argument('--checkpoint', type=str, default=CHECKPOINT_PATH)
    parser.add_argument('--xgb-model', type=str, default=FP16_MODEL)
    parser.add_argument('--output', type=str, default=OUTPUT_PATH)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    json_path = Path(args.json_path)
    config_path = Path(args.config)
    checkpoint_path = Path(args.checkpoint)
    xgb_model_path = Path(args.xgb_model)
    output_path = Path(args.output)

    print('=' * 90)
    print('  LoveDA SegFormer + FP16 XGBoost Full Comparison')
    print('=' * 90)
    print(f'  JSON             : {json_path}')
    print(f'  Config           : {config_path}')
    print(f'  Checkpoint       : {checkpoint_path}')
    print(f'  XGBoost          : {xgb_model_path}')
    print(f'  Output           : {output_path}')
    print('=' * 90)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Checkpoint file not found: {checkpoint_path}')

    if not xgb_model_path.exists():
        raise FileNotFoundError(f'XGBoost model not found: {xgb_model_path}')

    small_val_samples = load_small_val_samples(json_path)

    exclude_md5 = load_exclude_md5(json_path)
    large_val_samples = collect_large_val_samples(exclude_md5)

    print()
    print('=' * 90)
    print('  Dataset Summary')
    print('=' * 90)
    print(f'  Small Val : {len(small_val_samples)} images')
    print(f'  Large Val : {len(large_val_samples)} images')
    print('=' * 90)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f'\n[Model] Loading SegFormer-B5 on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building LoveDA JSON dataset...')
    dataset = build_dataset(cfg, json_path)

    if len(dataset) != len(small_val_samples):
        raise ValueError(f'Dataset/sample count mismatch: dataset={len(dataset)}, json={len(small_val_samples)}')

    print('[Model] Building image inference pipeline...')
    infer_pipeline = build_inference_pipeline(cfg)

    print('[XGBoost] Loading FP16 model...')
    xgb_model = load_fp16_model(str(xgb_model_path))

    print('[XGBoost] Moving model to GPU...')
    gpu_model = move_model_to_gpu(xgb_model)

    cuda.synchronize()

    small_result = evaluate_samples(
        'Small Val (212)',
        small_val_samples,
        model,
        infer_pipeline,
        gpu_model,
        xgb_model,
        use_dataset=True,
        dataset=dataset
    )

    large_result = evaluate_samples(
        'Large Val (1669)',
        large_val_samples,
        model,
        infer_pipeline,
        gpu_model,
        xgb_model,
        use_dataset=False,
        dataset=None
    )

    save_results(
        output_path,
        small_result,
        large_result
    )

    print()
    print('=' * 110)
    print('  Final Comparison')
    print('=' * 110)
    print(f'{"Dataset":20s} {"Images":>10s} {"SegFormer mIoU":>18s} {"XGBoost mIoU":>18s} {"Improvement":>18s}')
    print('-' * 110)
    print(f'{"Small Val":20s} {small_result["num_images"]:10d} {small_result["original_miou"] * 100:17.4f}% {small_result["rerank_miou"] * 100:17.4f}% {(small_result["rerank_miou"] - small_result["original_miou"]) * 100:+17.4f}%')
    print(f'{"Large Val":20s} {large_result["num_images"]:10d} {large_result["original_miou"] * 100:17.4f}% {large_result["rerank_miou"] * 100:17.4f}% {(large_result["rerank_miou"] - large_result["original_miou"]) * 100:+17.4f}%')
    print('=' * 110)
    print(f'\nResults saved to: {output_path}')


if __name__ == '__main__':
    main()
    