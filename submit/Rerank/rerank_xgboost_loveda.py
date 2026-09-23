import gc
import os
import json
import math
import time
import ijson
import numba
import hashlib
import argparse
import tempfile
import numpy as np
import pandas as pd
import xgboost as xgb

from PIL import Image
from tqdm import tqdm
from numba import cuda
from pathlib import Path


CLASS_NAMES = {
    1: 'background',
    2: 'building',
    3: 'road',
    4: 'water',
    5: 'barren',
    6: 'vegetation',
    7: 'agricultural'
}

XGB_NUM_CLASSES = 7
XGB_FEATURES = 7

VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7]


def calculate_iou(gt, pred):
    ious = {}
    for class_id in VALID_CLASSES:
        gt_mask = gt == class_id
        pred_mask = pred == class_id
        intersection = np.logical_and(gt_mask, pred_mask).sum()
        union = np.logical_or(gt_mask, pred_mask).sum()
        ious[class_id] = float(intersection / union) if union > 0 else 0.0
    return ious


def calculate_miou(gt, pred):
    ious = calculate_iou(gt, pred)
    return float(np.mean(list(ious.values()))), ious


def print_metrics(gt, pred, name):
    miou, ious = calculate_miou(gt, pred)
    valid = np.isin(gt, VALID_CLASSES)
    pixel_acc = float((gt[valid] == pred[valid]).mean()) if valid.any() else 0.0

    print('\n' + '=' * 70)
    print(f'  {name}')
    print('=' * 70)

    for class_id in VALID_CLASSES:
        print(f'{class_id:2d} {CLASS_NAMES[class_id]:12s} IoU: {ious[class_id] * 100:.4f}%')

    print(f'\nPixel Accuracy: {pixel_acc * 100:.4f}%')
    print(f'mIoU:          {miou * 100:.4f}%')

    return miou, ious, pixel_acc


def model_file_signature(model_path):
    model_path = Path(model_path)
    stat = model_path.stat()
    raw = f'{model_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}'
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()


def get_cache_paths(fp32_model):
    fp32_model = Path(fp32_model)
    stem = fp32_model.stem

    if stem.endswith('_fp32'):
        stem = stem[:-5]

    output_dir = fp32_model.parent

    cache_path = output_dir / f'{stem}_tree_cache.npz'
    cache_meta = output_dir / f'{stem}_tree_cache_meta.json'
    fp16_path = output_dir / f'{stem}_fp16.npz'

    return cache_path, cache_meta, fp16_path


def stream_extract_xgboost_json(fp32_model_path, cache_path, cache_meta_path, num_classes=7):
    print('\n' + '=' * 70)
    print('  Streaming XGBoost JSON Tree Extraction')
    print('=' * 70)

    fp32_model_path = Path(fp32_model_path)
    cache_path = Path(cache_path)
    cache_meta_path = Path(cache_meta_path)

    print(f'FP32 JSON: {fp32_model_path}')
    print(f'JSON size: {fp32_model_path.stat().st_size / 1024 / 1024:.2f} MB')
    print('Using streaming parser. The 4GB JSON will NOT be loaded into RAM.')

    start_time = time.time()

    temp_dir = Path(tempfile.mkdtemp(prefix='xgb_tree_extract_', dir=str(cache_path.parent)))

    feature_raw = temp_dir / 'feature.bin'
    threshold_raw = temp_dir / 'threshold.bin'
    left_raw = temp_dir / 'left.bin'
    right_raw = temp_dir / 'right.bin'
    default_raw = temp_dir / 'default.bin'
    leaf_raw = temp_dir / 'leaf.bin'

    raw_files = {
        'feature': open(feature_raw, 'wb'),
        'threshold': open(threshold_raw, 'wb'),
        'left': open(left_raw, 'wb'),
        'right': open(right_raw, 'wb'),
        'default': open(default_raw, 'wb'),
        'leaf': open(leaf_raw, 'wb')
    }

    tree_offsets = [0]
    total_nodes = 0
    total_leaves = 0
    tree_count = 0
    tree_info = []
    base_score = None

    tree_prefix = 'learner.gradient_booster.model.trees.item'
    tree_info_prefix = 'learner.gradient_booster.model.tree_info.item'
    base_score_prefix = 'learner.learner_model_param.base_score'

    current_tree = None

    try:
        with open(fp32_model_path, 'rb') as f:
            parser = ijson.parse(f, use_float=True)

            for prefix, event, value in parser:
                if prefix == tree_info_prefix and event in ('number', 'integer'):
                    tree_info.append(int(value))
                    continue

                if prefix == base_score_prefix and event not in ('start_array', 'end_array'):
                    if event in ('string', 'number', 'double', 'integer'):
                        if isinstance(value, str):
                            text = value.strip().replace('[', '').replace(']', '').replace(',', ' ')
                            base_score = np.asarray([float(x) for x in text.split() if x], dtype=np.float32)
                        else:
                            base_score = np.asarray([float(value)], dtype=np.float32)
                    continue

                if prefix.startswith(base_score_prefix + '.item') and event in ('string', 'number', 'double', 'integer'):
                    if base_score is None:
                        base_score = np.empty(0, dtype=np.float32)
                    base_score = np.append(base_score, np.float32(value))
                    continue

                if prefix == tree_prefix and event == 'start_map':
                    current_tree = {
                        'id': None,
                        'left_children': [],
                        'right_children': [],
                        'default_left': [],
                        'split_conditions': [],
                        'split_indices': [],
                        'split_type': []
                    }
                    continue

                if current_tree is None:
                    continue

                if prefix == tree_prefix + '.id' and event in ('number', 'integer'):
                    current_tree['id'] = int(value)
                    continue

                if prefix == tree_prefix + '.left_children.item' and event in ('number', 'integer'):
                    current_tree['left_children'].append(int(value))
                    continue

                if prefix == tree_prefix + '.right_children.item' and event in ('number', 'integer'):
                    current_tree['right_children'].append(int(value))
                    continue

                if prefix == tree_prefix + '.default_left.item' and event in ('number', 'integer', 'boolean'):
                    current_tree['default_left'].append(int(value))
                    continue

                if prefix == tree_prefix + '.split_conditions.item' and event in ('number', 'double', 'integer'):
                    current_tree['split_conditions'].append(float(value))
                    continue

                if prefix == tree_prefix + '.split_indices.item' and event in ('number', 'integer'):
                    current_tree['split_indices'].append(int(value))
                    continue

                if prefix == tree_prefix + '.split_type.item' and event in ('number', 'integer'):
                    current_tree['split_type'].append(int(value))
                    continue

                if prefix == tree_prefix and event == 'end_map':
                    tree_id = current_tree['id']

                    left_children = np.asarray(current_tree['left_children'], dtype=np.int32)
                    right_children = np.asarray(current_tree['right_children'], dtype=np.int32)
                    default_left = np.asarray(current_tree['default_left'], dtype=np.uint8)
                    split_conditions = np.asarray(current_tree['split_conditions'], dtype=np.float32)
                    split_indices = np.asarray(current_tree['split_indices'], dtype=np.int32)
                    split_type = np.asarray(current_tree['split_type'], dtype=np.uint8)

                    if tree_id is None:
                        raise RuntimeError(f'Tree {tree_count} has no id.')

                    if tree_id != tree_count:
                        raise RuntimeError(f'Unexpected tree id: expected {tree_count}, got {tree_id}.')

                    n_nodes = len(left_children)

                    if len(right_children) != n_nodes or len(default_left) != n_nodes or len(split_conditions) != n_nodes or len(split_indices) != n_nodes or len(split_type) != n_nodes:
                        raise RuntimeError(f'Tree {tree_id} node array length mismatch.')

                    categorical_mask = split_type != 0
                    branch_mask = left_children >= 0

                    if np.any(categorical_mask & branch_mask):
                        raise RuntimeError(f'Categorical split found in tree {tree_id}. This converter only supports numerical splits.')

                    feature = split_indices.astype(np.int16)
                    feature[~branch_mask] = -1

                    default_child = np.where(default_left != 0, left_children, right_children).astype(np.int32)
                    leaf_values = split_conditions.astype(np.float32)

                    feature.tofile(raw_files['feature'])
                    split_conditions.tofile(raw_files['threshold'])
                    left_children.tofile(raw_files['left'])
                    right_children.tofile(raw_files['right'])
                    default_child.tofile(raw_files['default'])
                    leaf_values.tofile(raw_files['leaf'])

                    tree_offsets.append(tree_offsets[-1] + n_nodes)

                    total_nodes += n_nodes
                    total_leaves += int(np.sum(~branch_mask))
                    tree_count += 1

                    if tree_count % 100 == 0:
                        elapsed = (time.time() - start_time) / 60
                        print(f'  Parsed trees: {tree_count:,} | Nodes: {total_nodes:,} | Time: {elapsed:.2f} min')

                    current_tree = None

    finally:
        for f in raw_files.values():
            f.close()

    if len(tree_info) != tree_count:
        raise RuntimeError(f'tree_info length mismatch: tree_info={len(tree_info)}, trees={tree_count}')

    if base_score is None:
        raise RuntimeError('XGBoost JSON does not contain learner_model_param.base_score.')
    if base_score.size == 1:
        base_score = np.repeat(base_score, num_classes).astype(np.float32)
    if base_score.size != num_classes:
        raise RuntimeError(f'Invalid base_score length: expected {num_classes}, got {base_score.size}.')

    tree_classes = np.asarray(tree_info, dtype=np.int16)
    tree_offsets = np.asarray(tree_offsets, dtype=np.int64)

    if np.any(tree_classes < 0) or np.any(tree_classes >= num_classes):
        raise RuntimeError(f'Invalid tree class found: min={tree_classes.min()}, max={tree_classes.max()}')

    print(f'\nTotal trees:  {tree_count:,}')
    print(f'Total nodes:  {total_nodes:,}')
    print(f'Total leaves: {total_leaves:,}')
    print(f'Tree extraction time: {(time.time() - start_time) / 60:.2f} min')

    print('\nLoading streamed raw arrays for final compressed cache...')

    feature = np.fromfile(feature_raw, dtype=np.int16, count=total_nodes)
    threshold = np.fromfile(threshold_raw, dtype=np.float32, count=total_nodes)
    left = np.fromfile(left_raw, dtype=np.int32, count=total_nodes)
    right = np.fromfile(right_raw, dtype=np.int32, count=total_nodes)
    default = np.fromfile(default_raw, dtype=np.int32, count=total_nodes)
    leaf = np.fromfile(leaf_raw, dtype=np.float32, count=total_nodes)

    if len(feature) != total_nodes or len(threshold) != total_nodes or len(left) != total_nodes or len(right) != total_nodes or len(default) != total_nodes or len(leaf) != total_nodes:
        raise RuntimeError('Raw tree array size mismatch.')

    print('Saving compressed tree cache...')

    np.savez_compressed(
        cache_path,
        feature=feature,
        threshold=threshold,
        left=left,
        right=right,
        default=default,
        leaf=leaf,
        tree_offsets=tree_offsets,
        tree_classes=tree_classes,
        base_score=base_score,
        num_features=np.asarray([XGB_FEATURES], dtype=np.int16),
        num_classes=np.asarray([num_classes], dtype=np.int16)
    )

    meta = {
        'model_signature': model_file_signature(fp32_model_path),
        'num_classes': num_classes,
        'num_trees': int(tree_count),
        'num_nodes': int(total_nodes),
        'num_leaves': int(total_leaves),
        'format_version': 5,
        'base_score': base_score.tolist(),
        'source_format': 'xgboost_native_json_streaming'
    }

    with open(cache_meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print(f'Tree cache saved: {cache_path}')
    print(f'Cache size: {cache_path.stat().st_size / 1024 / 1024:.2f} MB')

    for path in [feature_raw, threshold_raw, left_raw, right_raw, default_raw, leaf_raw]:
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    try:
        temp_dir.rmdir()
    except OSError:
        pass

    return {
        'feature': feature,
        'threshold': threshold,
        'left': left,
        'right': right,
        'default': default,
        'leaf': leaf,
        'tree_offsets': tree_offsets,
        'tree_classes': tree_classes,
        'base_score': base_score,
        'num_features': XGB_FEATURES,
        'num_classes': num_classes
    }


def load_tree_cache(cache_path, cache_meta_path, fp32_model, num_classes=7):
    print('\n' + '=' * 70)
    print('  Loading Tree Cache')
    print('=' * 70)

    if not cache_path.exists():
        return None

    expected_signature = model_file_signature(fp32_model)

    if not cache_meta_path.exists():
        print('Tree cache metadata not found.')
        return None

    with open(cache_meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    if meta.get('model_signature') != expected_signature:
        print('Tree cache belongs to another FP32 model.')
        print('Cache will be rebuilt.')
        return None

    if int(meta.get('num_classes', -1)) != num_classes:
        print('Tree cache class count mismatch.')
        return None

    if int(meta.get('format_version', 0)) < 5:
        print('Old tree cache format detected.')
        print('Cache will be rebuilt.')
        return None

    print(f'Loading: {cache_path}')

    start_time = time.time()

    data = np.load(cache_path, allow_pickle=False)

    model = {
        'feature': data['feature'],
        'threshold': data['threshold'],
        'left': data['left'],
        'right': data['right'],
        'default': data['default'],
        'leaf': data['leaf'],
        'tree_offsets': data['tree_offsets'],
        'tree_classes': data['tree_classes'],
        'base_score': data['base_score'].astype(np.float32),
        'num_features': int(data['num_features'][0]),
        'num_classes': int(data['num_classes'][0])
    }

    if model['num_features'] != XGB_FEATURES:
        raise RuntimeError(f'Invalid num_features: expected {XGB_FEATURES}, got {model["num_features"]}')

    print(f'Loaded nodes: {len(model["feature"]):,}')
    print(f'Loaded trees: {len(model["tree_classes"]):,}')
    print(f'Load time: {time.time() - start_time:.2f}s')

    return model


def load_or_extract_tree_model(fp32_model, cache_path, cache_meta_path, num_classes=7):
    cached = load_tree_cache(cache_path, cache_meta_path, fp32_model, num_classes)

    if cached is not None:
        return cached

    return stream_extract_xgboost_json(fp32_model, cache_path, cache_meta_path, num_classes)


@cuda.jit
def custom_tree_predict_kernel(X, feature, threshold, left, right, default, leaf, tree_offsets, tree_classes, base_score, predictions, num_classes):
    sample_idx = cuda.grid(1)

    if sample_idx >= X.shape[0]:
        return

    for class_id in range(num_classes):
        predictions[sample_idx, class_id] = base_score[class_id]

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
                predictions[sample_idx, tree_class] += leaf[global_node]
                break

            value = X[sample_idx, split_feature]

            if math.isnan(value) or math.isinf(value):
                node = default[global_node]
            elif value < threshold[global_node]:
                node = left[global_node]
            else:
                node = right[global_node]


@cuda.jit
def custom_tree_predict_fp16_kernel(X, feature, threshold, left, right, default, leaf, tree_offsets, tree_classes, base_score, predictions, num_classes):
    sample_idx = cuda.grid(1)

    if sample_idx >= X.shape[0]:
        return

    for class_id in range(num_classes):
        predictions[sample_idx, class_id] = base_score[class_id]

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


def _check_cuda():
    if not cuda.is_available():
        raise RuntimeError('CUDA is not available. This version requires a CUDA-capable GPU.')

    device = cuda.get_current_device()

    print('\n' + '=' * 70)
    print('  CUDA Tree Predictor')
    print('=' * 70)
    print(f'GPU:       {device.name.decode() if isinstance(device.name, bytes) else device.name}')
    print(f'CUDA:      {numba.__version__} / CUDA available')
    print('=' * 70)


def _gpu_tree_predict(X, tree_model, num_classes=7):
    X = np.asarray(X, dtype=np.float32)

    d_X = cuda.to_device(X)
    d_feature = cuda.to_device(np.asarray(tree_model['feature'], dtype=np.int16))
    d_threshold = cuda.to_device(np.asarray(tree_model['threshold'], dtype=np.float32))
    d_left = cuda.to_device(np.asarray(tree_model['left'], dtype=np.int32))
    d_right = cuda.to_device(np.asarray(tree_model['right'], dtype=np.int32))
    d_default = cuda.to_device(np.asarray(tree_model['default'], dtype=np.int32))
    d_leaf = cuda.to_device(np.asarray(tree_model['leaf'], dtype=np.float32))
    d_offsets = cuda.to_device(np.asarray(tree_model['tree_offsets'], dtype=np.int64))
    d_classes = cuda.to_device(np.asarray(tree_model['tree_classes'], dtype=np.int16))
    d_base_score = cuda.to_device(np.asarray(tree_model['base_score'], dtype=np.float32))

    predictions = np.zeros((len(X), num_classes), dtype=np.float32)
    d_predictions = cuda.to_device(predictions)

    threads = 128
    blocks = (len(X) + threads - 1) // threads

    custom_tree_predict_kernel[blocks, threads](
        d_X,
        d_feature,
        d_threshold,
        d_left,
        d_right,
        d_default,
        d_leaf,
        d_offsets,
        d_classes,
        d_base_score,
        d_predictions,
        num_classes
    )

    cuda.synchronize()

    d_predictions.copy_to_host(predictions)

    return predictions


def _gpu_tree_predict_fp16(X, tree_model, num_classes=7):
    X = np.asarray(X, dtype=np.float32)

    d_X = cuda.to_device(X)
    d_feature = cuda.to_device(np.asarray(tree_model['feature'], dtype=np.int16))
    d_threshold = cuda.to_device(np.asarray(tree_model['threshold'], dtype=np.float16))
    d_left = cuda.to_device(np.asarray(tree_model['left'], dtype=np.int32))
    d_right = cuda.to_device(np.asarray(tree_model['right'], dtype=np.int32))
    d_default = cuda.to_device(np.asarray(tree_model['default'], dtype=np.int32))
    d_leaf = cuda.to_device(np.asarray(tree_model['leaf'], dtype=np.float16))
    d_offsets = cuda.to_device(np.asarray(tree_model['tree_offsets'], dtype=np.int64))
    d_classes = cuda.to_device(np.asarray(tree_model['tree_classes'], dtype=np.int16))
    d_base_score = cuda.to_device(np.asarray(tree_model['base_score'], dtype=np.float32))

    predictions = np.zeros((len(X), num_classes), dtype=np.float32)
    d_predictions = cuda.to_device(predictions)

    threads = 128
    blocks = (len(X) + threads - 1) // threads

    custom_tree_predict_fp16_kernel[blocks, threads](
        d_X,
        d_feature,
        d_threshold,
        d_left,
        d_right,
        d_default,
        d_leaf,
        d_offsets,
        d_classes,
        d_base_score,
        d_predictions,
        num_classes
    )

    cuda.synchronize()

    d_predictions.copy_to_host(predictions)

    return predictions


def custom_tree_predict(X, tree_model, num_classes=7):
    return _gpu_tree_predict(X, tree_model, num_classes)


def margins_to_prediction(margins):
    return np.argmax(margins, axis=1).astype(np.int32) + 1


def native_xgb_prediction(booster, X):
    dmatrix = xgb.DMatrix(X)
    probabilities = booster.predict(dmatrix)
    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(-1, XGB_NUM_CLASSES)
    return probabilities


def native_xgb_margin_prediction(booster, X):
    dmatrix = xgb.DMatrix(X)
    margins = booster.predict(dmatrix, output_margin=True)
    if margins.ndim == 1:
        margins = margins.reshape(-1, XGB_NUM_CLASSES)
    return margins.astype(np.float32)


def custom_margins_to_probability(margins):
    margins = margins.astype(np.float32)
    max_margin = np.max(margins, axis=1, keepdims=True)
    exp_margin = np.exp(margins - max_margin)
    probabilities = exp_margin / np.sum(exp_margin, axis=1, keepdims=True)
    return probabilities


def validate_custom_fp32(booster, tree_model, X, gt, check_size=20000):
    print('\n' + '=' * 70)
    print('  FP32 Custom GPU Inference Validation')
    print('=' * 70)

    check_size = min(check_size, len(X))
    rng = np.random.RandomState(42)
    indices = rng.choice(len(X), size=check_size, replace=False)
    X_check = X[indices]
    gt_check = gt[indices]
    print(f'Validation pixels: {check_size:,}')

    native_margin = native_xgb_margin_prediction(booster, X_check)
    native_prob = native_xgb_prediction(booster, X_check)
    native_pred = np.argmax(native_prob, axis=1).astype(np.int32)

    start_time = time.time()
    custom_margin = custom_tree_predict(X_check, tree_model, num_classes=XGB_NUM_CLASSES)
    custom_prob = custom_margins_to_probability(custom_margin)
    custom_pred = np.argmax(custom_prob, axis=1).astype(np.int32)
    cuda.synchronize()
    print(f'Custom GPU FP32 time: {time.time() - start_time:.2f}s')

    margin_diff = np.abs(native_margin - custom_margin)
    prob_diff = np.abs(native_prob - custom_prob)
    agreement = float(np.mean(native_pred == custom_pred))
    max_margin_diff = float(margin_diff.max())
    mean_margin_diff = float(margin_diff.mean())
    max_prob_diff = float(prob_diff.max())
    mean_prob_diff = float(prob_diff.mean())

    print(f'Prediction agreement: {agreement * 100:.6f}%')
    print(f'Max margin diff:      {max_margin_diff:.8f}')
    print(f'Mean margin diff:     {mean_margin_diff:.8f}')
    print(f'Max probability diff: {max_prob_diff:.8f}')
    print(f'Mean probability diff:{mean_prob_diff:.8f}')
    print(f'Native base score:    {tree_model["base_score"]}')

    native_seg = native_pred + 1
    custom_seg = custom_pred + 1
    native_miou, _, _ = print_metrics(gt_check, native_seg, 'Native XGBoost validation')
    custom_miou, _, _ = print_metrics(gt_check, custom_seg, 'Custom GPU FP32 validation')
    miou_diff = abs(native_miou - custom_miou)
    print(f'\nmIoU difference: {miou_diff * 100:.8f}%')

    if agreement < 0.999:
        raise RuntimeError(f'Custom FP32 inference does not match native XGBoost: agreement={agreement:.8f}. Quantization has been stopped.')
    if max_margin_diff > 1e-4:
        raise RuntimeError(f'Custom FP32 margin mismatch is too large: max_diff={max_margin_diff:.8f}. Quantization has been stopped.')
    if miou_diff > 0.0001:
        raise RuntimeError(f'Custom FP32 mIoU mismatch is too large: {miou_diff:.8f}. Quantization has been stopped.')

    print('\n[OK] Custom GPU FP32 inference matches native XGBoost.')
    return {'agreement': agreement, 'max_prob_diff': max_prob_diff, 'mean_prob_diff': mean_prob_diff, 'miou': custom_miou}


def load_npz_data(input_path, name='Dataset'):
    print('\n' + '=' * 70)
    print(f'  Loading {name}')
    print('=' * 70)

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f'NPZ file not found: {input_path}')

    print(f'Input: {input_path}')
    print(f'Size:  {input_path.stat().st_size / 1024 / 1024:.2f} MB')

    data = np.load(input_path, allow_pickle=False)

    X = data['X'].astype(np.float32)
    y = data['y'].astype(np.int32)

    data.close()

    print(f'X shape:  {X.shape}')
    print(f'X dtype:  {X.dtype}')
    print(f'y shape:  {y.shape}')
    print(f'y dtype:  {y.dtype}')

    if X.ndim != 2 or X.shape[1] != XGB_FEATURES:
        raise ValueError(f'Expected X shape [N,{XGB_FEATURES}], got {X.shape}')

    if len(X) != len(y):
        raise ValueError(f'X/y length mismatch: {len(X)} vs {len(y)}')

    unique_labels = np.unique(y)

    if not np.all(np.isin(unique_labels, VALID_CLASSES)):
        raise ValueError(f'Prepared labels contain invalid classes. Expected 1-7, got {unique_labels.tolist()}')

    print(f'Samples: {len(y):,}')
    print('Labels: 1-7')

    for class_id in VALID_CLASSES:
        count = int(np.sum(y == class_id))
        print(f'  class {class_id} {CLASS_NAMES[class_id]:12s}: {count:,}')

    y_xgb = y - 1

    unique_xgb_labels = np.unique(y_xgb)

    if not np.all(np.isin(unique_xgb_labels, np.arange(XGB_NUM_CLASSES))):
        raise ValueError(f'Invalid XGBoost labels after conversion. Expected 0-6, got {unique_xgb_labels.tolist()}')

    print('XGBoost internal labels: 0-6')

    return X, y, y_xgb


class TrainingProgressCallback(xgb.callback.TrainingCallback):
    def __init__(self, total_rounds, period=10, eval_dmatrix=None, eval_y=None, eval_x=None, verbose=True):
        self.total_rounds = total_rounds
        self.period = period
        self.eval_dmatrix = eval_dmatrix
        self.eval_y = eval_y
        self.eval_x = eval_x
        self.verbose = verbose
        self.best_miou = -1.0
        self.best_round = 0
        self.history = []

    def after_iteration(self, model, epoch, evals_log):
        round_id = epoch + 1
        should_eval = round_id % self.period == 0 or round_id == self.total_rounds

        if not should_eval:
            return False

        if self.eval_dmatrix is not None and self.eval_y is not None:
            start_time = time.time()
            probabilities = model.predict(self.eval_dmatrix)
            if probabilities.ndim == 1:
                probabilities = probabilities.reshape(-1, XGB_NUM_CLASSES)
            pred = np.argmax(probabilities, axis=1).astype(np.int32) + 1
            miou, ious = calculate_miou(self.eval_y, pred)
            valid = np.isin(self.eval_y, VALID_CLASSES)
            pixel_acc = float(np.mean(self.eval_y[valid] == pred[valid])) if valid.any() else 0.0
            elapsed = time.time() - start_time
            self.history.append({'round': round_id, 'miou': miou, 'pixel_accuracy': pixel_acc, 'ious': ious, 'eval_seconds': elapsed})

            if miou > self.best_miou:
                self.best_miou = miou
                self.best_round = round_id
                marker = ' <-- BEST'
            else:
                marker = ''

            if self.verbose:
                print(f'[XGBoost] Tree {round_id}/{self.total_rounds} | mIoU {miou * 100:.4f}% | Pixel Acc {pixel_acc * 100:.4f}% | Eval {elapsed:.2f}s{marker}')
        elif self.verbose:
            print(f'[XGBoost] Tree {round_id}/{self.total_rounds}')

        return False


def train_one_search_model(args, X_train, y_train_xgb, X_eval, y_eval, depth, learning_rate):
    print('\n' + '=' * 80)
    print('  Grid Search Training')
    print('=' * 80)
    print(f'Depth:          {depth}')
    print(f'Learning rate:  {learning_rate:g}')
    print(f'Max estimators: {args.n_estimators_max}')
    print(f'Eval interval:  {args.n_estimators_step}')

    dtrain = xgb.DMatrix(X_train, label=y_train_xgb)
    d_eval = xgb.DMatrix(X_eval)

    params = {
        'objective': 'multi:softprob',
        'num_class': XGB_NUM_CLASSES,
        'max_depth': depth,
        'learning_rate': learning_rate,
        'min_child_weight': args.min_child_weight,
        'subsample': args.subsample,
        'colsample_bytree': args.colsample_bytree,
        'tree_method': 'hist',
        'device': 'cuda',
        'eval_metric': 'mlogloss',
        'seed': args.random_state,
        'nthread': args.nthread
    }

    callback = TrainingProgressCallback(args.n_estimators_max, args.n_estimators_step, d_eval, y_eval, X_eval, True)

    print('\nTraining parameters:')
    print(json.dumps(params, indent=2))

    start_time = time.time()

    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=args.n_estimators_max,
        verbose_eval=False,
        callbacks=[callback]
    )

    elapsed = time.time() - start_time

    print(f'\nTraining time: {elapsed / 60:.2f} min')
    print(f'Best round:    {callback.best_round}')
    print(f'Best mIoU:     {callback.best_miou * 100:.4f}%')

    return booster, callback.history, callback.best_round, callback.best_miou, elapsed


def run_grid_search(args, X_train, y_train_xgb, X_eval, y_eval):
    print('\n' + '=' * 80)
    print('  XGBoost Grid Search')
    print('=' * 80)

    depths = sorted(set(int(x) for x in args.depths))
    learning_rates = sorted(set(float(x) for x in args.learning_rates))

    total_combinations = len(depths) * len(learning_rates)
    print(f'Depths:          {depths}')
    print(f'Learning rates:  {learning_rates}')
    print(f'Tree rounds:     1..{args.n_estimators_max}, step={args.n_estimators_step}')
    print(f'Combinations:    {total_combinations}')

    results = []
    search_start = time.time()
    combination_id = 0

    for depth in depths:
        for learning_rate in learning_rates:
            combination_id += 1
            print('\n' + '#' * 80)
            print(f'# Combination {combination_id}/{total_combinations}: depth={depth}, lr={learning_rate:g}')
            print('#' * 80)

            booster, history, best_round, best_miou, elapsed = train_one_search_model(args, X_train, y_train_xgb, X_eval, y_eval, depth, learning_rate)

            best_record = max(history, key=lambda x: x['miou'])
            row = {
                'depth': depth,
                'learning_rate': learning_rate,
                'best_round': best_round,
                'best_miou': best_miou * 100,
                'best_pixel_accuracy': best_record['pixel_accuracy'] * 100,
                'training_minutes': elapsed / 60.0
            }
            for class_id in VALID_CLASSES:
                row[f'IoU_{class_id}'] = best_record['ious'][class_id] * 100
            results.append(row)

            del booster
            del history
            gc.collect()

            results_df = pd.DataFrame(results).sort_values('best_miou', ascending=False).reset_index(drop=True)
            search_csv = Path(args.output_dir) / 'xgboost_grid_search_results.csv'
            results_df.to_csv(search_csv, index=False)

            print('\nCurrent leaderboard:')
            print(results_df[['depth', 'learning_rate', 'best_round', 'best_miou', 'best_pixel_accuracy']].head(10).to_string(index=False))
            print(f'\nSearch results saved: {search_csv}')

    total_elapsed = time.time() - search_start
    results_df = pd.DataFrame(results).sort_values('best_miou', ascending=False).reset_index(drop=True)
    search_csv = Path(args.output_dir) / 'xgboost_grid_search_results.csv'
    results_df.to_csv(search_csv, index=False)

    if len(results_df) == 0:
        raise RuntimeError('Grid search produced no results.')

    best = results_df.iloc[0].to_dict()

    print('\n' + '=' * 80)
    print('  GRID SEARCH FINISHED')
    print('=' * 80)
    print(f'Total time:     {total_elapsed / 60:.2f} min')
    print(f'Best depth:     {int(best["depth"])}')
    print(f'Best lr:        {float(best["learning_rate"]):g}')
    print(f'Best round:     {int(best["best_round"])}')
    print(f'Best mIoU:      {float(best["best_miou"]):.4f}%')
    print(f'Results CSV:    {search_csv}')
    print('\nTop combinations:')
    print(results_df[['depth', 'learning_rate', 'best_round', 'best_miou', 'best_pixel_accuracy']].head(20).to_string(index=False))

    return results_df, best


def train_final_model(args, X_train, y_train_xgb, best_depth, best_learning_rate, best_round, fp32_model_path):
    print('\n' + '=' * 80)
    print('  Final Best-Combination Training')
    print('=' * 80)
    print(f'Depth:          {best_depth}')
    print(f'Learning rate:  {best_learning_rate:g}')
    print(f'Best rounds:    {best_round}')
    print('This is a second training run using the selected best combination.')

    dtrain = xgb.DMatrix(X_train, label=y_train_xgb)

    params = {
        'objective': 'multi:softprob',
        'num_class': XGB_NUM_CLASSES,
        'max_depth': best_depth,
        'learning_rate': best_learning_rate,
        'min_child_weight': args.min_child_weight,
        'subsample': args.subsample,
        'colsample_bytree': args.colsample_bytree,
        'tree_method': 'hist',
        'device': 'cuda',
        'eval_metric': 'mlogloss',
        'seed': args.random_state,
        'nthread': args.nthread
    }

    start_time = time.time()
    booster = xgb.train(params, dtrain, num_boost_round=best_round, verbose_eval=False)
    elapsed = time.time() - start_time

    fp32_model_path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(fp32_model_path))

    print(f'Final training time: {elapsed / 60:.2f} min')
    print(f'Final FP32 model saved: {fp32_model_path}')
    print(f'Size: {fp32_model_path.stat().st_size / 1024 / 1024:.2f} MB')

    return booster


def train_or_load_fp32(args, X, y_xgb, X_eval, y_eval, fp32_model_path):
    fp32_model_path = Path(fp32_model_path)

    if fp32_model_path.exists():
        print('\n' + '=' * 70)
        print('  Existing FP32 Model Found')
        print('=' * 70)
        print(f'Loading FP32 model: {fp32_model_path}')
        print(f'Size: {fp32_model_path.stat().st_size / 1024 / 1024:.2f} MB')
        booster = xgb.Booster()
        booster.load_model(str(fp32_model_path))
        print('[OK] Existing FP32 model loaded into XGBoost.')
        return booster

    if args.skip_training:
        raise FileNotFoundError(f'--skip-training was specified, but FP32 model does not exist: {fp32_model_path}')

    if X is None or y_xgb is None:
        raise RuntimeError('Training data is required when FP32 model does not exist.')

    results_df, best = run_grid_search(args, X, y_xgb, X_eval, y_eval)

    best_depth = int(best['depth'])
    best_learning_rate = float(best['learning_rate'])
    best_round = int(best['best_round'])

    best_config_path = Path(args.output_dir) / 'xgboost_best_config.json'
    best_config = {
        'depth': best_depth,
        'learning_rate': best_learning_rate,
        'best_round': best_round,
        'best_miou': float(best['best_miou']),
        'min_child_weight': args.min_child_weight,
        'subsample': args.subsample,
        'colsample_bytree': args.colsample_bytree,
        'random_state': args.random_state,
        'nthread': args.nthread,
        'search_depths': [int(x) for x in args.depths],
        'search_learning_rates': [float(x) for x in args.learning_rates],
        'search_n_estimators_max': args.n_estimators_max,
        'search_n_estimators_step': args.n_estimators_step
    }
    best_config_path.write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Best configuration saved: {best_config_path}')

    booster = train_final_model(args, X, y_xgb, best_depth, best_learning_rate, best_round, fp32_model_path)
    return booster


def save_fp16_model(tree_model, output_path):
    print('\n' + '=' * 70)
    print('  Saving FP16 Tree Model')
    print('=' * 70)

    np.savez_compressed(
        output_path,
        feature=tree_model['feature'],
        threshold=tree_model['threshold'].astype(np.float16),
        left=tree_model['left'],
        right=tree_model['right'],
        default=tree_model['default'],
        leaf=tree_model['leaf'].astype(np.float16),
        tree_offsets=tree_model['tree_offsets'],
        tree_classes=tree_model['tree_classes'],
        base_score=tree_model['base_score']
    )

    print(f'FP16 saved: {output_path}')
    print(f'Size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB')


def load_fp16_model(path):
    data = np.load(path, allow_pickle=False)

    model = {
        'feature': data['feature'],
        'threshold': data['threshold'],
        'left': data['left'],
        'right': data['right'],
        'default': data['default'],
        'leaf': data['leaf'],
        'tree_offsets': data['tree_offsets'],
        'tree_classes': data['tree_classes'],
        'base_score': data['base_score'].astype(np.float32)
    }

    data.close()

    return model


def evaluate_fp16(tree_model, X_eval, y_eval, fp16_path):
    print('\n' + '=' * 70)
    print('  FP16 GPU Evaluation')
    print('=' * 70)

    if fp16_path.exists():
        print(f'Loading existing FP16 model: {fp16_path}')

        try:
            model = load_fp16_model(fp16_path)
        except (RuntimeError, KeyError, ValueError):
            print('Existing FP16 cache format is invalid.')
            print('Rebuilding FP16 model from current FP32 tree cache...')

            fp16_path.unlink()

            save_fp16_model(tree_model, fp16_path)
            model = load_fp16_model(fp16_path)
    else:
        save_fp16_model(tree_model, fp16_path)
        model = load_fp16_model(fp16_path)

    start_time = time.time()

    margins = _gpu_tree_predict_fp16(
        X_eval,
        model,
        num_classes=XGB_NUM_CLASSES
    )

    probabilities = custom_margins_to_probability(margins)
    pred = margins_to_prediction(margins)

    cuda.synchronize()

    elapsed = time.time() - start_time

    miou, ious, pixel_acc = print_metrics(y_eval, pred, 'FP16 GPU')

    return probabilities, pred, {
        'miou': miou,
        'ious': ious,
        'pixel_acc': pixel_acc,
        'time': elapsed
    }


def export_xgb_rerank_pth(cache_path, output_path):
    print('\n' + '=' * 80)
    print('  Export XGB Tree Cache -> V2 PTH')
    print('=' * 80)

    cache_path = Path(cache_path)
    output_path = Path(output_path)

    print(f'[XGB] Cache:  {cache_path}')
    print(f'[XGB] Output: {output_path}')

    data = np.load(cache_path, allow_pickle=False)

    num_features = int(data['num_features'][0])
    num_classes = int(data['num_classes'][0])
    tree_classes = data['tree_classes'].astype(np.int64)
    base_score = data['base_score'].astype(np.float32)

    feature = data['feature']
    threshold = data['threshold']
    left = data['left']
    right = data['right']
    default = data['default']
    leaf = data['leaf']
    offsets = data['tree_offsets']

    num_trees = len(tree_classes)

    max_depth = 0

    for tree_id in range(num_trees):
        begin = int(offsets[tree_id])
        stack = [(0, 0)]

        while stack:
            node, depth = stack.pop()
            global_node = begin + node

            if int(feature[global_node]) < 0:
                max_depth = max(max_depth, depth)
                continue

            stack.append((int(left[global_node]), depth + 1))
            stack.append((int(right[global_node]), depth + 1))

    print(f'num_features = {num_features}')
    print(f'num_classes  = {num_classes}')
    print(f'num_trees    = {num_trees}')
    print(f'max_depth    = {max_depth}')

    split_feature = []
    split_threshold = []
    split_default = []

    for depth in range(max_depth):
        num_paths = 2 ** depth
        depth_feature = np.full((num_trees, num_paths), -1, dtype=np.int16)
        depth_threshold = np.zeros((num_trees, num_paths), dtype=np.float32)
        depth_default = np.zeros((num_trees, num_paths), dtype=np.int8)

        for tree_id in range(num_trees):
            begin = int(offsets[tree_id])

            for path in range(num_paths):
                node = 0

                for d in range(depth):
                    bit = (path >> (depth - 1 - d)) & 1
                    global_node = begin + node
                    node = int(right[global_node] if bit else left[global_node])

                global_node = begin + node
                f = int(feature[global_node])

                if f >= 0:
                    depth_feature[tree_id, path] = f
                    depth_threshold[tree_id, path] = threshold[global_node]
                    d = int(default[global_node])
                    r = int(right[global_node])
                    depth_default[tree_id, path] = 1 if d == r else 0

        split_feature.append(depth_feature)
        split_threshold.append(depth_threshold)
        split_default.append(depth_default)

    leaf_table = np.zeros((num_trees, 2 ** max_depth), dtype=np.float32)

    for tree_id in range(num_trees):
        begin = int(offsets[tree_id])

        for path in range(2 ** max_depth):
            node = 0

            for depth in range(max_depth):
                global_node = begin + node

                if int(feature[global_node]) < 0:
                    break

                bit = (path >> (max_depth - 1 - depth)) & 1
                node = int(right[global_node] if bit else left[global_node])

            global_node = begin + node

            if int(feature[global_node]) < 0:
                leaf_table[tree_id, path] = leaf[global_node]
            else:
                raise RuntimeError(f'Tree {tree_id} path {path} exceeds max_depth={max_depth}')

    class_tree_ids = []

    for class_id in range(num_classes):
        ids = np.nonzero(tree_classes == class_id)[0].astype(np.int64)
        class_tree_ids.append(ids)
        print(f'class {class_id}: {len(ids)} trees')

    trees_per_class = len(class_tree_ids[0])

    if trees_per_class * num_classes != num_trees:
        raise RuntimeError(f'{trees_per_class} * {num_classes} != {num_trees}')

    for class_id in range(num_classes):
        if len(class_tree_ids[class_id]) != trees_per_class:
            raise RuntimeError(f'class {class_id} tree count mismatch')

    split_feature_v2 = [np.stack([split_feature[depth][class_tree_ids[class_id], :] for class_id in range(num_classes)], axis=0) for depth in range(max_depth)]
    split_threshold_v2 = [np.stack([split_threshold[depth][class_tree_ids[class_id], :] for class_id in range(num_classes)], axis=0) for depth in range(max_depth)]
    split_default_v2 = [np.stack([split_default[depth][class_tree_ids[class_id], :] for class_id in range(num_classes)], axis=0) for depth in range(max_depth)]
    leaf_table_v2 = np.stack([leaf_table[class_tree_ids[class_id], :] for class_id in range(num_classes)], axis=0)

    v2_data = {
        'num_features': num_features,
        'num_classes': num_classes,
        'num_trees': num_trees,
        'trees_per_class': trees_per_class,
        'max_depth': max_depth,
        'split_feature': [torch.from_numpy(x.copy()) for x in split_feature_v2],
        'split_threshold': [torch.from_numpy(x.copy()) for x in split_threshold_v2],
        'split_default': [torch.from_numpy(x.copy()) for x in split_default_v2],
        'leaf_table': torch.from_numpy(leaf_table_v2.copy()),
        'tree_classes': torch.from_numpy(tree_classes.copy()),
        'class_tree_ids': [torch.from_numpy(x.copy()) for x in class_tree_ids],
        'base_score': torch.from_numpy(base_score.copy())
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(v2_data, output_path)

    data.close()

    print(f'[SUCCESS] Saved: {output_path}')
    print(f'[SUCCESS] File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB')

    return output_path


def main():
    parser = argparse.ArgumentParser(description='XGBoost Grid Search / FP32 / FP16 Quantization')

    parser.add_argument('--train-input', type=str, default='submit/work_dirs/rerank_xgboost/loveda_train_pixel_candidates.npz')
    parser.add_argument('--eval-input', type=str, default='submit/work_dirs/rerank_xgboost/loveda_val_pixel_candidates.npz')
    parser.add_argument('--output-dir', type=str, default='submit/work_dirs/rerank_xgboost/loveda')

    parser.add_argument('--depths', type=int, nargs='+', default=[3, 4, 5, 6, 7])
    parser.add_argument('--learning-rates', type=float, nargs='+', default=[0.025, 0.050, 0.075, 0.100])
    
    parser.add_argument('--subsample', type=float, default=0.8)
    parser.add_argument('--min-child-weight', type=float, default=1)
    parser.add_argument('--colsample-bytree', type=float, default=1.0)
    parser.add_argument('--n-estimators-max', type=int, default=600)
    parser.add_argument('--n-estimators-step', type=int, default=10)

    parser.add_argument('--fp32-model', type=str, default='')
    parser.add_argument('--skip-training', action='store_true')
    parser.add_argument('--search-only', action='store_true')

    parser.add_argument('--fp32-check-size', type=int, default=65536)
    parser.add_argument('--verbose-eval', type=int, default=10)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--nthread', type=int, default=8)

    parser.add_argument('--force-rebuild-cache', action='store_true')
    parser.add_argument('--force-rebuild-quantized', action='store_true')

    args = parser.parse_args()

    if args.n_estimators_max <= 0:
        raise ValueError('--n-estimators-max must be > 0')
    if args.n_estimators_step <= 0:
        raise ValueError('--n-estimators-step must be > 0')
    if args.n_estimators_step > args.n_estimators_max:
        raise ValueError('--n-estimators-step cannot be larger than --n-estimators-max')
    if any(x <= 0 for x in args.depths):
        raise ValueError('--depths must contain positive integers')
    if any(x <= 0 for x in args.learning_rates):
        raise ValueError('--learning-rates must contain positive values')

    print('=' * 80)
    print('  XGBoost Reranker Grid Search / FP16 Quantization')
    print('=' * 80)
    print(f'Train input:       {args.train_input}')
    print(f'Eval input:        {args.eval_input}')
    print(f'Output dir:        {args.output_dir}')
    print(f'Depths:            {args.depths}')
    print(f'Learning rates:    {args.learning_rates}')
    print(f'Min child:         {args.min_child_weight}')
    print(f'Subsample:         {args.subsample}')
    print(f'Colsample:         {args.colsample_bytree}')
    print(f'Max estimators:    {args.n_estimators_max}')
    print(f'Est. eval step:    {args.n_estimators_step}')
    print(f'FP32 check size:   {args.fp32_check_size}')
    print('=' * 80)

    _check_cuda()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_eval, y_eval, y_eval_xgb = load_npz_data(args.eval_input, 'Independent Evaluation Dataset')

    if args.fp32_model:
        fp32_model_path = Path(args.fp32_model)
        if not fp32_model_path.exists():
            raise FileNotFoundError(f'FP32 model not found: {fp32_model_path}')
        print('\nUsing explicitly supplied existing FP32 model:')
        print(f'  {fp32_model_path}')
        booster = xgb.Booster()
        booster.load_model(str(fp32_model_path))
        print('[OK] Existing FP32 model loaded into XGBoost.')
    else:
        if args.skip_training:
            raise RuntimeError('--skip-training requires --fp32-model.')

        X_train, y_train, y_train_xgb = load_npz_data(args.train_input, 'Training Dataset')
        results_df, best = run_grid_search(args, X_train, y_train_xgb, X_eval, y_eval)

        best_depth = int(best['depth'])
        best_learning_rate = float(best['learning_rate'])
        best_round = int(best['best_round'])
        fp32_model_path = output_dir / f'xgboost_depth{best_depth}_lr{best_learning_rate:g}_mcw{args.min_child_weight:g}_{best_round}_fp32.json'

        best_config_path = output_dir / 'xgboost_best_config.json'
        best_config = {
            'depth': best_depth,
            'learning_rate': best_learning_rate,
            'best_round': best_round,
            'best_miou': float(best['best_miou']),
            'min_child_weight': args.min_child_weight,
            'subsample': args.subsample,
            'colsample_bytree': args.colsample_bytree,
            'random_state': args.random_state,
            'nthread': args.nthread,
            'search_depths': [int(x) for x in args.depths],
            'search_learning_rates': [float(x) for x in args.learning_rates],
            'search_n_estimators_max': args.n_estimators_max,
            'search_n_estimators_step': args.n_estimators_step
        }
        best_config_path.write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Best configuration saved: {best_config_path}')

        booster = train_final_model(args, X_train, y_train_xgb, best_depth, best_learning_rate, best_round, fp32_model_path)

        del X_train
        del y_train
        del y_train_xgb
        gc.collect()

    if args.search_only:
        print('\n' + '=' * 80)
        print('  Search-only mode finished')
        print('=' * 80)
        print('No tree cache or FP16 quantization was performed.')
        return

    native_prob = native_xgb_prediction(booster, X_eval)
    native_pred = np.argmax(native_prob, axis=1).astype(np.int32) + 1
    native_miou, native_ious, native_pixel_acc = print_metrics(y_eval, native_pred, 'Native FP32')

    native_metrics = {
        'miou': native_miou,
        'ious': native_ious,
        'pixel_acc': native_pixel_acc,
        'time': 0.0
    }

    cache_path, cache_meta_path, fp16_path = get_cache_paths(fp32_model_path)

    if args.force_rebuild_cache:
        if cache_path.exists():
            cache_path.unlink()
        if cache_meta_path.exists():
            cache_meta_path.unlink()

    if args.force_rebuild_quantized:
        if fp16_path.exists():
            fp16_path.unlink()

    tree_model = load_or_extract_tree_model(fp32_model_path, cache_path, cache_meta_path, XGB_NUM_CLASSES)
    
    export_xgb_rerank_pth(cache_path, output_dir / 'xgb_rerank_loveda.pth')

    validation = validate_custom_fp32(booster, tree_model, X_eval, y_eval, check_size=args.fp32_check_size)

    fp16_prob, fp16_pred, fp16_metrics = evaluate_fp16(tree_model, X_eval, y_eval, fp16_path)

    fp16_agreement = float(np.mean(native_pred == fp16_pred))

    result_rows = []
    result_rows.append({
        'model': 'FP32',
        'miou': native_metrics['miou'] * 100,
        'pixel_accuracy': native_metrics['pixel_acc'] * 100,
        'agreement_with_fp32': 100.0,
        'inference_seconds': native_metrics['time'],
        'size_mb': fp32_model_path.stat().st_size / 1024 / 1024
    })
    result_rows.append({
        'model': 'FP16',
        'miou': fp16_metrics['miou'] * 100,
        'pixel_accuracy': fp16_metrics['pixel_acc'] * 100,
        'agreement_with_fp32': fp16_agreement * 100,
        'inference_seconds': fp16_metrics['time'],
        'size_mb': fp16_path.stat().st_size / 1024 / 1024
    })

    results_df = pd.DataFrame(result_rows)
    result_csv = output_dir / 'quantization_results.csv'
    results_df.to_csv(result_csv, index=False)

    print('\n' + '=' * 80)
    print('  FINAL COMPARISON')
    print('=' * 80)
    print(results_df.to_string(index=False))

    print('\n' + '=' * 80)
    print('  Per-Class IoU Comparison')
    print('=' * 80)

    rows = []
    for class_id in VALID_CLASSES:
        rows.append({
            'class_id': class_id,
            'class_name': CLASS_NAMES[class_id],
            'FP32_IoU': native_metrics['ious'][class_id] * 100,
            'FP16_IoU': fp16_metrics['ious'][class_id] * 100
        })

    class_df = pd.DataFrame(rows)
    print(class_df.to_string(index=False))

    class_csv = output_dir / 'quantization_class_iou.csv'
    class_df.to_csv(class_csv, index=False)

    print('\n' + '=' * 80)
    print('  Files')
    print('=' * 80)
    print(f'Eval NPZ:   {args.eval_input}')
    print(f'FP32:       {fp32_model_path}')
    print(f'Tree cache: {cache_path}')
    print(f'FP16:       {fp16_path}')
    print(f'Results:    {result_csv}')
    print(f'Class IoU:  {class_csv}')

    print('\n' + '=' * 80)
    print('  Finished')
    print('=' * 80)


if __name__ == '__main__':
    main()
