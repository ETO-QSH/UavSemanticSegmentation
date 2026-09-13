import os
import sys
import time
import math
import json
import torch
import numpy as np

from PIL import Image
from tqdm import tqdm
from numba import cuda

import mmcv
mmcv.__version__ = '2.0.0'

import final_loveda_submit


NUM_CLASSES = 9
IGNORE_INDEX = 0

FP16_MODEL = r'scripts/work_dirs/rerank_xgboost/xgboost_depth8_lr0.025_mcw1_180_fp16.npz'
OUTPUT = r'scripts/work_dirs/rerank_xgboost/final_loveda_rerank_result.txt'
CHECKPOINT = r'checkpoints/sf5_loveda/best_t1_e15.pth'
CONFIG = r'QuadHead/sf5_loveda_config.py'

VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7]

CLASS_NAMES = {
    1: 'background',
    2: 'building',
    3: 'road',
    4: 'water',
    5: 'barren',
    6: 'vegetation',
    7: 'agricultural'
}

FILTER_DOMAIN = 1
FILTER_SPLIT = 'val'


@cuda.jit
def custom_tree_predict_fp16_kernel(X, feature, threshold, left, right, default, leaf, tree_offsets, tree_classes, predictions, num_classes):
    sample_idx = cuda.grid(1)

    if sample_idx >= X.shape[0]:
        return

    n_trees = tree_classes.shape[0]

    for tree_id in range(n_trees):
        tree_class = tree_classes[tree_id]

        if tree_class < 0 or tree_class >= num_classes:
            continue

        begin = tree_offsets[tree_id]
        node = 0

        while True:
            global_node = begin + node
            split_feature = feature[global_node]

            if split_feature < 0:
                predictions[sample_idx, tree_class] += float(leaf[global_node])
                break

            value = X[sample_idx, split_feature]

            if math.isnan(value) or math.isinf(value):
                node = default[global_node]
            elif value < float(threshold[global_node]):
                node = left[global_node]
            else:
                node = right[global_node]


def load_small_val_samples(json_path):
    print('=' * 70)
    print('Loading Small Val samples from JSON')
    print('=' * 70)
    print(f'JSON path : {json_path}')
    print(f'Split     : {FILTER_SPLIT}')
    print(f'Domain    : {FILTER_DOMAIN}')

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    for s in data.get('samples', []):
        if s.get('split') != FILTER_SPLIT:
            continue

        if s.get('domain') != FILTER_DOMAIN:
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

    print(f'Small Val samples: {len(samples)}')

    if len(samples) != 212:
        raise ValueError(f'Expected 212 Small Val samples, but got {len(samples)}.')

    print('=' * 70)

    return samples


def load_fp16_model(path):
    print('=' * 70)
    print('Loading FP16 XGBoost model')
    print('=' * 70)
    print(f'Path: {path}')

    data = np.load(path, allow_pickle=False)

    required = [
        'feature',
        'threshold',
        'left',
        'right',
        'default',
        'leaf',
        'tree_offsets',
        'tree_classes'
    ]

    for key in required:
        if key not in data:
            raise KeyError(f'FP16 model missing field: {key}')

    model = {
        'feature': data['feature'].astype(np.int16),
        'threshold': data['threshold'].astype(np.float16),
        'left': data['left'].astype(np.int32),
        'right': data['right'].astype(np.int32),
        'default': data['default'].astype(np.int32),
        'leaf': data['leaf'].astype(np.float16),
        'tree_offsets': data['tree_offsets'].astype(np.int64),
        'tree_classes': data['tree_classes'].astype(np.int16),
        'base_score': data['base_score'].astype(np.float32) if 'base_score' in data else np.zeros(7, dtype=np.float32),
        'num_classes': int(np.asarray(data['num_classes']).item()) if 'num_classes' in data else 7
    }

    if model['base_score'].shape[0] != model['num_classes']:
        raise RuntimeError(f"Unexpected base_score shape: {model['base_score'].shape}, num_classes={model['num_classes']}")

    print(f"Trees      : {len(model['tree_classes']):,}")
    print(f"Nodes      : {len(model['feature']):,}")
    print(f"Threshold  : {model['threshold'].dtype}")
    print(f"Leaf       : {model['leaf'].dtype}")
    print(f"Classes    : {model['num_classes']}")
    print(f"Base score : {model['base_score']}")
    print('=' * 70)

    return model


def move_model_to_gpu(model):
    print('Uploading XGBoost tree model to GPU...')

    gpu_model = {
        'feature': cuda.to_device(model['feature']),
        'threshold': cuda.to_device(model['threshold']),
        'left': cuda.to_device(model['left']),
        'right': cuda.to_device(model['right']),
        'default': cuda.to_device(model['default']),
        'leaf': cuda.to_device(model['leaf']),
        'tree_offsets': cuda.to_device(model['tree_offsets']),
        'tree_classes': cuda.to_device(model['tree_classes'])
    }

    cuda.synchronize()

    print('XGBoost model uploaded.')
    return gpu_model


def gpu_predict_fp16(X, model, gpu_model):
    X_gpu = cuda.to_device(X.astype(np.float16, copy=False))

    predictions_gpu = cuda.device_array((X.shape[0], model['num_classes']), dtype=np.float32)
    predictions_gpu[:] = 0

    blocks = (X.shape[0] + 255) // 256

    custom_tree_predict_fp16_kernel[blocks, 256](
        X_gpu,
        gpu_model['feature'],
        gpu_model['threshold'],
        gpu_model['left'],
        gpu_model['right'],
        gpu_model['default'],
        gpu_model['leaf'],
        gpu_model['tree_offsets'],
        gpu_model['tree_classes'],
        predictions_gpu,
        model['num_classes']
    )

    cuda.synchronize()

    margins = predictions_gpu.copy_to_host()
    margins += model['base_score'][None, :]

    return margins


def update_confusion(confusion, pred, gt):
    valid = (gt >= 0) & (gt < NUM_CLASSES) & (gt != IGNORE_INDEX)

    gt_valid = gt[valid].astype(np.int64)
    pred_valid = pred[valid].astype(np.int64)

    confusion += np.bincount(
        NUM_CLASSES * gt_valid + pred_valid,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def calculate_metrics(confusion):
    ious = {}

    for c in VALID_CLASSES:
        tp = confusion[c, c]
        fn = confusion[c, :].sum() - tp
        fp = confusion[:, c].sum() - tp
        union = tp + fn + fp

        iou = tp / union if union > 0 else float('nan')
        ious[c] = iou

    miou = np.nanmean([ious[c] for c in VALID_CLASSES]) * 100

    total_correct = sum(confusion[c, c] for c in VALID_CLASSES)
    total_pixels = sum(confusion[c, :].sum() for c in VALID_CLASSES)
    pixel_acc = total_correct / total_pixels * 100 if total_pixels > 0 else 0

    return ious, miou, pixel_acc


def print_metrics(title, ious, miou, pixel_acc):
    print()
    print('=' * 70)
    print(title)
    print('=' * 70)

    for c in VALID_CLASSES:
        print(f'{c:2d} {CLASS_NAMES[c]:15s} IoU={ious[c] * 100:7.3f}%')

    print('-' * 70)
    print(f'Pixel Accuracy: {pixel_acc:.3f}%')
    print(f'mIoU:          {miou:.3f}%')
    print('=' * 70)


def print_comparison(title, original_ious, original_miou, original_pixel_acc, rerank_ious, rerank_miou, rerank_pixel_acc):
    print()
    print('=' * 90)
    print(title)
    print('=' * 90)

    print(f'{"Class":15s} {"Original IoU":>15s} {"Rerank IoU":>15s} {"Improvement":>15s}')
    print('-' * 90)

    for c in VALID_CLASSES:
        original = original_ious[c] * 100
        rerank = rerank_ious[c] * 100
        improvement = rerank - original

        print(f'{CLASS_NAMES[c]:15s} {original:14.3f}% {rerank:14.3f}% {improvement:+14.3f}%')

    print('-' * 90)
    print(f'{"mIoU":15s} {original_miou:14.3f}% {rerank_miou:14.3f}% {rerank_miou - original_miou:+14.3f}%')
    print(f'{"Pixel Accuracy":15s} {original_pixel_acc:14.3f}% {rerank_pixel_acc:14.3f}% {rerank_pixel_acc - original_pixel_acc:+14.3f}%')
    print('=' * 90)


def evaluate_dataset(title, samples, model, xgb_model, gpu_model):
    original_confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    rerank_confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    total_time = 0.0
    xgb_time = 0.0

    print()
    print('=' * 90)
    print(f'  Start inference: {title}')
    print(f'  Images: {len(samples)}')
    print('=' * 90)

    for image_path, mask_path, filename in tqdm(samples, desc=f'Inference {title}', ncols=100):
        start = time.perf_counter()

        result = final_loveda_submit.inference_model(model, image_path)

        seg_logits = result.seg_logits.data

        if seg_logits.ndim == 4:
            seg_logits = seg_logits.squeeze(0)

        if seg_logits.shape[0] != NUM_CLASSES:
            raise RuntimeError(f'Unexpected logits shape: {tuple(seg_logits.shape)}')

        probability = torch.softmax(seg_logits.float(), dim=0)

        original_pred = probability.argmax(dim=0).cpu().numpy().astype(np.uint8)

        h, w = probability.shape[1], probability.shape[2]

        xgb_input = probability[1:8].permute(1, 2, 0).contiguous().cpu().numpy().reshape(-1, 7)

        torch.cuda.synchronize()

        xgb_start = time.perf_counter()

        margins = gpu_predict_fp16(xgb_input, xgb_model, gpu_model)

        xgb_elapsed = time.perf_counter() - xgb_start
        xgb_time += xgb_elapsed

        rerank_pred = np.argmax(margins, axis=1).astype(np.uint8) + 1
        rerank_pred = rerank_pred.reshape(h, w)

        gt = np.array(Image.open(mask_path), dtype=np.uint8)

        if gt.shape != original_pred.shape:
            raise RuntimeError(f'GT shape {gt.shape} does not match prediction shape {original_pred.shape}: {image_path}')

        update_confusion(original_confusion, original_pred, gt)
        update_confusion(rerank_confusion, rerank_pred, gt)

        torch.cuda.synchronize()

        total_time += time.perf_counter() - start

    original_ious, original_miou, original_pixel_acc = calculate_metrics(original_confusion)
    rerank_ious, rerank_miou, rerank_pixel_acc = calculate_metrics(rerank_confusion)

    print_metrics(f'{title} - Original SegFormer Result', original_ious, original_miou, original_pixel_acc)
    print_metrics(f'{title} - SegFormer + FP16 XGBoost Rerank Result', rerank_ious, rerank_miou, rerank_pixel_acc)

    print_comparison(
        f'{title} - SegFormer vs FP16 XGBoost Rerank',
        original_ious,
        original_miou,
        original_pixel_acc,
        rerank_ious,
        rerank_miou,
        rerank_pixel_acc
    )

    num_images = len(samples)

    print()
    print('=' * 70)
    print(f'{title} - Speed')
    print('=' * 70)
    print(f'Images             : {num_images}')
    print(f'Total time         : {total_time:.3f} s')
    print(f'Average time/image : {total_time / num_images * 1000:.3f} ms')
    print(f'FPS                : {num_images / total_time:.3f}')
    print()
    print(f'XGBoost time       : {xgb_time:.3f} s')
    print(f'XGBoost/image      : {xgb_time / num_images * 1000:.3f} ms')
    print(f'XGBoost FPS        : {num_images / xgb_time:.3f}')
    print('=' * 70)

    return {
        'title': title,
        'num_images': num_images,
        'original_ious': original_ious,
        'original_miou': original_miou,
        'original_pixel_acc': original_pixel_acc,
        'rerank_ious': rerank_ious,
        'rerank_miou': rerank_miou,
        'rerank_pixel_acc': rerank_pixel_acc,
        'total_time': total_time,
        'xgb_time': xgb_time
    }


def save_one_result(f, result):
    f.write('=' * 90 + '\n')
    f.write(f'{result["title"]}\n')
    f.write('=' * 90 + '\n')
    f.write(f'Images: {result["num_images"]}\n')
    f.write(f'Total time: {result["total_time"]:.3f} s\n')
    f.write(f'Average time/image: {result["total_time"] / result["num_images"] * 1000:.3f} ms\n')
    f.write(f'FPS: {result["num_images"] / result["total_time"]:.3f}\n')
    f.write(f'XGBoost time: {result["xgb_time"]:.3f} s\n')
    f.write(f'XGBoost/image: {result["xgb_time"] / result["num_images"] * 1000:.3f} ms\n')
    f.write(f'XGBoost FPS: {result["num_images"] / result["xgb_time"]:.3f}\n')
    f.write('\n')

    f.write(f'{"Class":15s} {"Original IoU":>15s} {"Rerank IoU":>15s} {"Improvement":>15s}\n')
    f.write('-' * 90 + '\n')

    for c in VALID_CLASSES:
        original = result['original_ious'][c] * 100
        rerank = result['rerank_ious'][c] * 100
        improvement = rerank - original

        f.write(f'{CLASS_NAMES[c]:15s} {original:14.3f}% {rerank:14.3f}% {improvement:+14.3f}%\n')

    f.write('-' * 90 + '\n')
    f.write(f'{"mIoU":15s} {result["original_miou"]:14.3f}% {result["rerank_miou"]:14.3f}% {result["rerank_miou"] - result["original_miou"]:+14.3f}%\n')
    f.write(f'{"Pixel Accuracy":15s} {result["original_pixel_acc"]:14.3f}% {result["rerank_pixel_acc"]:14.3f}% {result["rerank_pixel_acc"] - result["original_pixel_acc"]:+14.3f}%\n')
    f.write('=' * 90 + '\n')
    f.write('\n')


def save_results(output_path, small_result, large_result):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('=' * 90 + '\n')
        f.write('SegFormer vs FP16 XGBoost Rerank - LoveDA Validation Comparison\n')
        f.write('=' * 90 + '\n')
        f.write(f'XGBoost model: {FP16_MODEL}\n')
        f.write('\n')

        save_one_result(f, small_result)
        save_one_result(f, large_result)

        f.write('=' * 90 + '\n')
        f.write('Small Val vs Large Val Summary\n')
        f.write('=' * 90 + '\n')
        f.write(f'{"Dataset":15s} {"Images":>10s} {"Original mIoU":>18s} {"Rerank mIoU":>18s} {"Improvement":>18s}\n')
        f.write('-' * 90 + '\n')

        f.write(f'{"Small Val":15s} {small_result["num_images"]:10d} {small_result["original_miou"]:17.3f}% {small_result["rerank_miou"]:17.3f}% {small_result["rerank_miou"] - small_result["original_miou"]:+17.3f}%\n')
        f.write(f'{"Large Val":15s} {large_result["num_images"]:10d} {large_result["original_miou"]:17.3f}% {large_result["rerank_miou"]:17.3f}% {large_result["rerank_miou"] - large_result["original_miou"]:+17.3f}%\n')

        f.write('-' * 90 + '\n')
        f.write(f'{"Small Val":15s} Pixel Accuracy {small_result["original_pixel_acc"]:10.3f}% -> {small_result["rerank_pixel_acc"]:10.3f}% ({small_result["rerank_pixel_acc"] - small_result["original_pixel_acc"]:+10.3f}%)\n')
        f.write(f'{"Large Val":15s} Pixel Accuracy {large_result["original_pixel_acc"]:10.3f}% -> {large_result["rerank_pixel_acc"]:10.3f}% ({large_result["rerank_pixel_acc"] - large_result["original_pixel_acc"]:+10.3f}%)\n')

        f.write('=' * 90 + '\n')

    print(f'\nResult saved to: {output_path}')


def main():
    print('=' * 70)
    print('  SegFormer + FP16 XGBoost Rerank Validation')
    print('=' * 70)

    if not os.path.exists(FP16_MODEL):
        raise FileNotFoundError(FP16_MODEL)

    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(CHECKPOINT)

    final_loveda_submit.register_all_modules()

    print(f'Config     : {CONFIG}')
    print(f'Checkpoint : {CHECKPOINT}')
    print(f'XGBoost    : {FP16_MODEL}')
    print(f'Domain JSON: {final_loveda_submit.JSON_PATH}')
    print()

    print('=' * 70)
    print('Loading 212 Small Val samples')
    print('=' * 70)

    small_samples = load_small_val_samples(final_loveda_submit.JSON_PATH)

    print('=' * 70)
    print('Loading 1669 Large Val samples')
    print('=' * 70)

    exclude_md5 = final_loveda_submit.load_exclude_md5(final_loveda_submit.JSON_PATH)
    large_samples = final_loveda_submit.collect_samples(exclude_md5)

    print()
    print('=' * 80)
    print('Dataset Summary')
    print('=' * 80)
    print(f'Small Val : {len(small_samples)}')
    print(f'Large Val : {len(large_samples)}')
    print('=' * 80)

    if len(small_samples) != 212:
        raise ValueError(f'Expected 212 Small Val samples, got {len(small_samples)}')

    if len(large_samples) != 1669:
        raise ValueError(f'Expected 1669 Large Val samples, got {len(large_samples)}')

    model = final_loveda_submit.init_model(CONFIG, CHECKPOINT, device='cuda:0')

    xgb_model = load_fp16_model(FP16_MODEL)
    gpu_model = move_model_to_gpu(xgb_model)

    print()
    print('CUDA warmup...')

    warmup_x = np.zeros((1024, 7), dtype=np.float16)
    gpu_predict_fp16(warmup_x, xgb_model, gpu_model)

    print('Warmup done.')

    print()
    print('#' * 100)
    print('# 1. Small Val 212 - XGBoost Training Set')
    print('#' * 100)

    small_result = evaluate_dataset(
        'Small Val (212)',
        small_samples,
        model,
        xgb_model,
        gpu_model
    )

    print()
    print('#' * 100)
    print('# 2. Large Val 1669 - Independent Validation Set')
    print('#' * 100)

    large_result = evaluate_dataset(
        'Large Val (1669)',
        large_samples,
        model,
        xgb_model,
        gpu_model
    )

    print()
    print('#' * 100)
    print('# Final Comparison')
    print('#' * 100)

    print(f'{"Dataset":20s} {"Images":>10s} {"SegFormer":>15s} {"XGBoost":>15s} {"Improvement":>15s}')
    print('-' * 100)

    print(f'{"Small Val (212)":20s} {small_result["num_images"]:10d} {small_result["original_miou"]:14.3f}% {small_result["rerank_miou"]:14.3f}% {small_result["rerank_miou"] - small_result["original_miou"]:+14.3f}%')

    print(f'{"Large Val (1669)":20s} {large_result["num_images"]:10d} {large_result["original_miou"]:14.3f}% {large_result["rerank_miou"]:14.3f}% {large_result["rerank_miou"] - large_result["original_miou"]:+14.3f}%')

    print('-' * 100)

    print(f'{"Small Val Pixel Acc":20s} {"":10s} {small_result["original_pixel_acc"]:14.3f}% {small_result["rerank_pixel_acc"]:14.3f}% {small_result["rerank_pixel_acc"] - small_result["original_pixel_acc"]:+14.3f}%')

    print(f'{"Large Val Pixel Acc":20s} {"":10s} {large_result["original_pixel_acc"]:14.3f}% {large_result["rerank_pixel_acc"]:14.3f}% {large_result["rerank_pixel_acc"] - large_result["original_pixel_acc"]:+14.3f}%')

    print('#' * 100)

    save_results(
        OUTPUT,
        small_result,
        large_result
    )


if __name__ == '__main__':
    main()
