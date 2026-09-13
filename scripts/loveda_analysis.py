import os
import sys
import json
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'QuadHead')
import sf5_loveda_train

from mmseg.apis import init_model
from mmseg.utils import register_all_modules

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import Runner


CONFIG_PATH = 'QuadHead/sf5_loveda_config.py'
CHECKPOINT_PATH = 'checkpoints/sf5_loveda/best_t1_e15.pth'
OUTPUT_DIR = 'scripts/work_dirs/loveda_analysis'
DEVICE = 'cuda:0'

USE_EMA = False

NUM_CLASSES = 9
IGNORE_INDEX = 0
VEHICLE_CLASS = 8
VALID_CLASSES = list(range(1, 8))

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

CONF_HIST_BINS = 1000
CONF_PLOT_BINS = 20
TOPK_MAX = 3


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_checkpoint(model, checkpoint_path, use_ema=False):
    print('=' * 80)
    print('Loading checkpoint')
    print('=' * 80)
    print(f'Checkpoint: {checkpoint_path}')

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        print('Using checkpoint["state_dict"]')
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
        print('Using checkpoint["model"]')
    else:
        state_dict = checkpoint
        print('Using checkpoint directly as state_dict')

    if use_ema:
        if 'ema_state_dict' in checkpoint:
            state_dict = checkpoint['ema_state_dict']
            print('Using checkpoint["ema_state_dict"]')
        elif 'ema' in checkpoint:
            if isinstance(checkpoint['ema'], dict) and 'state_dict' in checkpoint['ema']:
                state_dict = checkpoint['ema']['state_dict']
                print('Using checkpoint["ema"]["state_dict"]')
            elif isinstance(checkpoint['ema'], dict):
                state_dict = checkpoint['ema']
                print('Using checkpoint["ema"]')
            else:
                print('EMA state dict not found, using normal checkpoint')

    new_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith('module.'):
            key = key[7:]
        new_state_dict[key] = value

    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)

    print(f'Loaded parameters: {len(new_state_dict)}')
    print(f'Missing keys: {len(missing_keys)}')
    print(f'Unexpected keys: {len(unexpected_keys)}')

    if len(missing_keys) > 0:
        print('Missing keys:')
        for key in missing_keys[:20]:
            print(f'  {key}')

    if len(unexpected_keys) > 0:
        print('Unexpected keys:')
        for key in unexpected_keys[:20]:
            print(f'  {key}')

    print('Checkpoint loaded successfully')
    print()

    return model


def get_logits(model, data_batch):
    inputs = data_batch['inputs']
    data_samples = data_batch.get('data_samples', None)

    if isinstance(inputs, list):
        inputs = torch.stack(inputs, dim=0)

    device = next(model.parameters()).device
    inputs = inputs.to(device)

    processed = model.data_preprocessor({'inputs': inputs, 'data_samples': data_samples}, training=False)
    inputs = processed['inputs']
    data_samples = processed.get('data_samples', None)

    with torch.no_grad():
        logits = model(inputs, data_samples=data_samples, mode='tensor')

    if isinstance(logits, (list, tuple)):
        logits = logits[0]

    if isinstance(logits, dict):
        if 'seg_logits' in logits:
            logits = logits['seg_logits']
        elif 'logits' in logits:
            logits = logits['logits']
        else:
            raise RuntimeError(f'Cannot find logits in model output dict: {logits.keys()}')

    return logits


def get_gt_mask(data_batch, index):
    data_sample = data_batch['data_samples'][index]

    if hasattr(data_sample, 'gt_sem_seg'):
        gt = data_sample.gt_sem_seg.data
    elif hasattr(data_sample, 'gt_sem_seg') and hasattr(data_sample.gt_sem_seg, 'data'):
        gt = data_sample.gt_sem_seg.data
    else:
        raise RuntimeError('Cannot find gt_sem_seg in data sample')

    if gt.ndim == 3:
        gt = gt.squeeze(0)

    return gt


def compute_confusion_matrix(gt, pred):
    confusion = np.zeros((len(VALID_CLASSES), len(VALID_CLASSES)), dtype=np.int64)

    gt = gt.reshape(-1)
    pred = pred.reshape(-1)

    valid = np.isin(gt, VALID_CLASSES) & np.isin(pred, VALID_CLASSES)

    gt_valid = gt[valid]
    pred_valid = pred[valid]

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        for pred_index, pred_class in enumerate(VALID_CLASSES):
            confusion[gt_index, pred_index] = np.sum((gt_valid == gt_class) & (pred_valid == pred_class))

    return confusion


def compute_metrics(confusion):
    results = []

    for i, cls in enumerate(VALID_CLASSES):
        tp = confusion[i, i]
        fn = confusion[i, :].sum() - tp
        fp = confusion[:, i].sum() - tp

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0

        results.append({
            'class_id': cls,
            'class_name': CLASS_NAMES[cls],
            'TP': int(tp),
            'FP': int(fp),
            'FN': int(fn),
            'Precision': precision,
            'Recall': recall,
            'IoU': iou
        })

    return pd.DataFrame(results)


def create_streaming_stats():
    num_classes = len(VALID_CLASSES)

    stats = {
        'class_pixels': np.zeros(num_classes, dtype=np.int64),
        'class_correct': np.zeros(num_classes, dtype=np.int64),
        'class_wrong': np.zeros(num_classes, dtype=np.int64),
        'class_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'class_correct_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'class_wrong_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'class_conf_hist': np.zeros((num_classes, CONF_HIST_BINS + 1), dtype=np.int64),
        'class_correct_conf_hist': np.zeros((num_classes, CONF_HIST_BINS + 1), dtype=np.int64),
        'class_wrong_conf_hist': np.zeros((num_classes, CONF_HIST_BINS + 1), dtype=np.int64),
        'prediction_counts': np.zeros(num_classes, dtype=np.int64),
        'error_counts': np.zeros((num_classes, num_classes), dtype=np.int64),
        'error_conf_sum': np.zeros((num_classes, num_classes), dtype=np.float64),
        'error_conf_hist': np.zeros((num_classes, num_classes, CONF_HIST_BINS + 1), dtype=np.int64),
        'correct_conf_hist': np.zeros(CONF_HIST_BINS + 1, dtype=np.int64),
        'wrong_conf_hist': np.zeros(CONF_HIST_BINS + 1, dtype=np.int64),
        'threshold_correct_hist': np.zeros((num_classes, 101), dtype=np.int64),
        'threshold_wrong_hist': np.zeros((num_classes, 101), dtype=np.int64),
        'topk_total': np.zeros(num_classes, dtype=np.int64),
        'topk_rank_counts': np.zeros((num_classes, 8), dtype=np.int64),
        'top1_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'top2_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'top3_conf_sum': np.zeros(num_classes, dtype=np.float64),
        'top1_top2_margin_sum': np.zeros(num_classes, dtype=np.float64),
        'top2_top3_margin_sum': np.zeros(num_classes, dtype=np.float64),
        'top1_top3_margin_sum': np.zeros(num_classes, dtype=np.float64),
        'bg_to_fg': 0,
        'fg_to_bg': 0
    }

    return stats


def confidence_to_hist(confidence, bins):
    indices = np.minimum((confidence * bins).astype(np.int32), bins)
    return np.bincount(indices, minlength=bins + 1)


def histogram_median(hist):
    total = int(hist.sum())

    if total == 0:
        return 0.0

    target = (total - 1) // 2
    cumulative = np.cumsum(hist)
    index = int(np.searchsorted(cumulative, target, side='right'))

    return min(index / len(hist), 1.0)


def histogram_to_plot_hist(hist, plot_bins):
    result = np.zeros(plot_bins, dtype=np.int64)
    source_bins = len(hist) - 1

    for i in range(plot_bins):
        start = int(i * source_bins / plot_bins)
        end = int((i + 1) * source_bins / plot_bins)
        if end <= start:
            end = start + 1
        result[i] = hist[start:end].sum()

    return result


def update_streaming_stats(stats, gt, pred, conf, prob):
    gt = gt.reshape(-1)
    pred = pred.reshape(-1)
    conf = conf.reshape(-1)
    prob = prob.reshape(-1, prob.shape[-1])

    valid_gt = np.isin(gt, VALID_CLASSES)
    valid_pred = np.isin(pred, VALID_CLASSES)
    valid = valid_gt & valid_pred

    if not np.any(valid):
        return

    gt_valid = gt[valid]
    pred_valid = pred[valid]
    conf_valid = conf[valid]
    prob_valid = prob[valid]

    correct = pred_valid == gt_valid

    class_indices = {class_id: index for index, class_id in enumerate(VALID_CLASSES)}

    for class_id in VALID_CLASSES:
        class_index = class_indices[class_id]

        gt_mask = gt_valid == class_id
        pred_mask = pred_valid == class_id

        class_count = int(np.count_nonzero(gt_mask))
        pred_count = int(np.count_nonzero(pred_mask))

        stats['class_pixels'][class_index] += class_count
        stats['prediction_counts'][class_index] += pred_count

        if class_count > 0:
            class_conf = conf_valid[gt_mask]
            stats['class_conf_sum'][class_index] += np.sum(class_conf, dtype=np.float64)
            stats['class_conf_hist'][class_index] += confidence_to_hist(class_conf, CONF_HIST_BINS)

        class_correct_mask = gt_mask & correct
        class_wrong_mask = gt_mask & (~correct)

        correct_count = int(np.count_nonzero(class_correct_mask))
        wrong_count = int(np.count_nonzero(class_wrong_mask))

        stats['class_correct'][class_index] += correct_count
        stats['class_wrong'][class_index] += wrong_count

        if correct_count > 0:
            correct_conf = conf_valid[class_correct_mask]
            stats['class_correct_conf_sum'][class_index] += np.sum(correct_conf, dtype=np.float64)
            stats['class_correct_conf_hist'][class_index] += confidence_to_hist(correct_conf, CONF_HIST_BINS)

        if wrong_count > 0:
            wrong_conf = conf_valid[class_wrong_mask]
            stats['class_wrong_conf_sum'][class_index] += np.sum(wrong_conf, dtype=np.float64)
            stats['class_wrong_conf_hist'][class_index] += confidence_to_hist(wrong_conf, CONF_HIST_BINS)

    correct_conf = conf_valid[correct]
    wrong_conf = conf_valid[~correct]

    if len(correct_conf) > 0:
        stats['correct_conf_hist'] += confidence_to_hist(correct_conf, CONF_HIST_BINS)

    if len(wrong_conf) > 0:
        stats['wrong_conf_hist'] += confidence_to_hist(wrong_conf, CONF_HIST_BINS)

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        gt_mask = gt_valid == gt_class

        if not np.any(gt_mask):
            continue

        class_conf = conf_valid[gt_mask]
        class_pred = pred_valid[gt_mask]
        class_correct = class_pred == gt_class

        threshold_correct_conf = class_conf[class_correct]
        threshold_wrong_conf = class_conf[~class_correct]

        threshold_correct_hist = confidence_to_hist(threshold_correct_conf, 100)
        threshold_wrong_hist = confidence_to_hist(threshold_wrong_conf, 100)

        stats['threshold_correct_hist'][gt_index] += threshold_correct_hist
        stats['threshold_wrong_hist'][gt_index] += threshold_wrong_hist

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        gt_mask = gt_valid == gt_class

        if not np.any(gt_mask):
            continue

        for pred_index, pred_class in enumerate(VALID_CLASSES):
            pair_mask = gt_mask & (pred_valid == pred_class)
            count = int(np.count_nonzero(pair_mask))

            if count == 0:
                continue

            stats['error_counts'][gt_index, pred_index] += count

            if gt_class != pred_class:
                pair_conf = conf_valid[pair_mask]
                stats['error_conf_sum'][gt_index, pred_index] += np.sum(pair_conf, dtype=np.float64)
                stats['error_conf_hist'][gt_index, pred_index] += confidence_to_hist(pair_conf, CONF_HIST_BINS)

    background_mask = gt_valid == 1
    foreground_gt_mask = (gt_valid >= 2) & (gt_valid <= 7)
    background_pred_mask = pred_valid == 1
    foreground_pred_mask = (pred_valid >= 2) & (pred_valid <= 7)

    stats['bg_to_fg'] += int(np.count_nonzero(background_mask & foreground_pred_mask))
    stats['fg_to_bg'] += int(np.count_nonzero(foreground_gt_mask & background_pred_mask))

    topk_prob = prob_valid[:, VALID_CLASSES]

    order = np.argsort(-topk_prob, axis=1)
    sorted_prob = np.take_along_axis(topk_prob, order, axis=1)

    gt_indices = np.searchsorted(np.asarray(VALID_CLASSES), gt_valid)
    gt_ranks = np.empty(len(gt_indices), dtype=np.int64)

    rows = np.arange(len(gt_indices))
    gt_ranks = np.argmax(order == gt_indices[:, None], axis=1)

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        class_mask = gt_indices == gt_index

        if not np.any(class_mask):
            continue

        ranks = gt_ranks[class_mask]
        class_sorted_prob = sorted_prob[class_mask]

        stats['topk_total'][gt_index] += len(ranks)

        rank_counts = np.bincount(ranks + 1, minlength=8)
        stats['topk_rank_counts'][gt_index] += rank_counts[:8]

        stats['top1_conf_sum'][gt_index] += np.sum(class_sorted_prob[:, 0], dtype=np.float64)

        if class_sorted_prob.shape[1] >= 2:
            stats['top2_conf_sum'][gt_index] += np.sum(class_sorted_prob[:, 1], dtype=np.float64)
            stats['top1_top2_margin_sum'][gt_index] += np.sum(class_sorted_prob[:, 0] - class_sorted_prob[:, 1], dtype=np.float64)

        if class_sorted_prob.shape[1] >= 3:
            stats['top3_conf_sum'][gt_index] += np.sum(class_sorted_prob[:, 2], dtype=np.float64)
            stats['top2_top3_margin_sum'][gt_index] += np.sum(class_sorted_prob[:, 1] - class_sorted_prob[:, 2], dtype=np.float64)
            stats['top1_top3_margin_sum'][gt_index] += np.sum(class_sorted_prob[:, 0] - class_sorted_prob[:, 2], dtype=np.float64)


def compute_confidence_statistics_streaming(stats):
    rows = []

    for index, cls in enumerate(VALID_CLASSES):
        pixels = int(stats['class_pixels'][index])
        correct_pixels = int(stats['class_correct'][index])
        wrong_pixels = int(stats['class_wrong'][index])

        rows.append({
            'class_id': cls,
            'class_name': CLASS_NAMES[cls],
            'pixels': pixels,
            'correct_pixels': correct_pixels,
            'wrong_pixels': wrong_pixels,
            'mean_confidence': stats['class_conf_sum'][index] / pixels if pixels > 0 else 0.0,
            'median_confidence': histogram_median(stats['class_conf_hist'][index]),
            'correct_mean_confidence': stats['class_correct_conf_sum'][index] / correct_pixels if correct_pixels > 0 else 0.0,
            'wrong_mean_confidence': stats['class_wrong_conf_sum'][index] / wrong_pixels if wrong_pixels > 0 else 0.0
        })

    return pd.DataFrame(rows)


def compute_error_pairs_streaming(stats):
    rows = []

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        for pred_index, pred_class in enumerate(VALID_CLASSES):
            if gt_class == pred_class:
                continue

            pixels = int(stats['error_counts'][gt_index, pred_index])

            if pixels == 0:
                continue

            mean_confidence = stats['error_conf_sum'][gt_index, pred_index] / pixels
            median_confidence = histogram_median(stats['error_conf_hist'][gt_index, pred_index])

            rows.append({
                'gt_class_id': gt_class,
                'gt_class': CLASS_NAMES[gt_class],
                'pred_class_id': pred_class,
                'pred_class': CLASS_NAMES[pred_class],
                'pixels': pixels,
                'mean_confidence': mean_confidence,
                'median_confidence': median_confidence
            })

    if len(rows) == 0:
        return pd.DataFrame(columns=['gt_class_id', 'gt_class', 'pred_class_id', 'pred_class', 'pixels', 'mean_confidence', 'median_confidence'])

    return pd.DataFrame(rows).sort_values('pixels', ascending=False)


def plot_confusion_matrix(confusion, output_dir):
    labels = [CLASS_NAMES[c] for c in VALID_CLASSES]

    plt.figure(figsize=(10, 8))
    sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=200)
    plt.close()


def plot_normalized_confusion_matrix(confusion, output_dir):
    row_sum = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(confusion, row_sum, out=np.zeros_like(confusion, dtype=np.float64), where=row_sum != 0)

    labels = [CLASS_NAMES[c] for c in VALID_CLASSES]

    plt.figure(figsize=(10, 8))
    sns.heatmap(normalized, annot=True, fmt='.3f', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Ground Truth')
    plt.title('Normalized Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix_normalized.png', dpi=200)
    plt.close()


def plot_tp_fp_fn(metrics_df, output_dir):
    x = np.arange(len(metrics_df))
    width = 0.25

    plt.figure(figsize=(12, 7))
    plt.bar(x - width, metrics_df['TP'], width, label='TP')
    plt.bar(x, metrics_df['FP'], width, label='FP')
    plt.bar(x + width, metrics_df['FN'], width, label='FN')
    plt.xticks(x, metrics_df['class_name'], rotation=30)
    plt.ylabel('Pixels')
    plt.title('TP / FP / FN')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'tp_fp_fn.png', dpi=200)
    plt.close()


def plot_class_metrics(metrics_df, output_dir):
    x = np.arange(len(metrics_df))
    width = 0.25

    plt.figure(figsize=(12, 7))
    plt.bar(x - width, metrics_df['Precision'], width, label='Precision')
    plt.bar(x, metrics_df['Recall'], width, label='Recall')
    plt.bar(x + width, metrics_df['IoU'], width, label='IoU')
    plt.xticks(x, metrics_df['class_name'], rotation=30)
    plt.ylabel('Score')
    plt.ylim(0, 1)
    plt.title('Class Metrics')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'class_metrics.png', dpi=200)
    plt.close()


def plot_prediction_distribution_streaming(stats, output_dir):
    counts = stats['prediction_counts']
    labels = [CLASS_NAMES[c] for c in VALID_CLASSES]

    plt.figure(figsize=(12, 7))
    plt.bar(labels, counts)
    plt.xticks(rotation=30)
    plt.ylabel('Pixels')
    plt.title('Prediction Distribution')
    plt.tight_layout()
    plt.savefig(output_dir / 'prediction_distribution.png', dpi=200)
    plt.close()


def plot_correct_wrong_confidence_streaming(stats, output_dir):
    correct_hist = histogram_to_plot_hist(stats['correct_conf_hist'], 50)
    wrong_hist = histogram_to_plot_hist(stats['wrong_conf_hist'], 50)

    centers = (np.arange(50) + 0.5) / 50

    plt.figure(figsize=(10, 7))
    plt.bar(centers, correct_hist, width=0.018, alpha=0.6, label='Correct')
    plt.bar(centers, wrong_hist, width=0.018, alpha=0.6, label='Wrong')
    plt.xlabel('Max Softmax Confidence')
    plt.ylabel('Pixels')
    plt.title('Correct vs Wrong Confidence')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'correct_wrong_confidence.png', dpi=200)
    plt.close()


def plot_confidence_by_gt_streaming(confidence_df, output_dir):
    x = np.arange(len(confidence_df))
    width = 0.25

    plt.figure(figsize=(12, 7))
    plt.bar(x - width, confidence_df['mean_confidence'], width, label='All')
    plt.bar(x, confidence_df['correct_mean_confidence'], width, label='Correct')
    plt.bar(x + width, confidence_df['wrong_mean_confidence'], width, label='Wrong')
    plt.xticks(x, confidence_df['class_name'], rotation=30)
    plt.ylabel('Confidence')
    plt.ylim(0, 1)
    plt.title('Confidence by Ground Truth Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_by_gt.png', dpi=200)
    plt.close()


def plot_individual_confidence_streaming(stats, output_dir):
    confidence_dir = output_dir / 'confidence_by_class'
    ensure_dir(confidence_dir)

    bins = np.linspace(0, 1, CONF_PLOT_BINS + 1)
    centers = (bins[:-1] + bins[1:]) / 2

    for index, cls in enumerate(VALID_CLASSES):
        correct_hist = histogram_to_plot_hist(stats['class_correct_conf_hist'][index], CONF_PLOT_BINS)
        wrong_hist = histogram_to_plot_hist(stats['class_wrong_conf_hist'][index], CONF_PLOT_BINS)

        plt.figure(figsize=(10, 7))
        plt.plot(centers * 100, correct_hist, marker='o', linewidth=2, label='Correct')
        plt.plot(centers * 100, wrong_hist, marker='o', linewidth=2, label='Wrong')
        plt.xlabel('Confidence (%)')
        plt.ylabel('Pixel Count')
        plt.xlim(0, 100)
        plt.title(f"{CLASS_NAMES[cls]} Confidence Distribution")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(confidence_dir / f"{cls}_{CLASS_NAMES[cls]}_confidence.png", dpi=200)
        plt.close()


def plot_individual_tp_fp_fn(metrics_df, output_dir):
    tp_fp_fn_dir = output_dir / 'tp_fp_fn_by_class'
    ensure_dir(tp_fp_fn_dir)

    for _, row in metrics_df.iterrows():
        labels = ['TP', 'FP', 'FN']
        values = [row['TP'], row['FP'], row['FN']]

        plt.figure(figsize=(8, 6))
        plt.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
        plt.title(f"{row['class_name']} TP / FP / FN")
        plt.tight_layout()
        plt.savefig(tp_fp_fn_dir / f"{row['class_id']}_{row['class_name']}_tp_fp_fn.png", dpi=200)
        plt.close()


def plot_error_pairs(error_df, output_dir):
    if len(error_df) == 0:
        return

    top_df = error_df.head(20).copy()
    labels = [f'{row.gt_class} → {row.pred_class}' for row in top_df.itertuples()]

    plt.figure(figsize=(12, 8))
    plt.barh(np.arange(len(top_df)), top_df['pixels'])
    plt.yticks(np.arange(len(top_df)), labels)
    plt.gca().invert_yaxis()
    plt.xlabel('Pixels')
    plt.title('Top Error Pairs')
    plt.tight_layout()
    plt.savefig(output_dir / 'top_error_pairs.png', dpi=200)
    plt.close()


def plot_error_pair_confidence(error_df, output_dir):
    if len(error_df) == 0:
        return

    top_df = error_df.head(20).copy()
    labels = [f'{row.gt_class} → {row.pred_class}' for row in top_df.itertuples()]

    plt.figure(figsize=(12, 8))
    plt.barh(np.arange(len(top_df)), top_df['mean_confidence'])
    plt.yticks(np.arange(len(top_df)), labels)
    plt.gca().invert_yaxis()
    plt.xlabel('Mean Confidence')
    plt.xlim(0, 1)
    plt.title('Confidence of Top Error Pairs')
    plt.tight_layout()
    plt.savefig(output_dir / 'top_error_pair_confidence.png', dpi=200)
    plt.close()


def plot_foreground_background_errors_streaming(stats, output_dir):
    values = [stats['bg_to_fg'], stats['fg_to_bg']]
    labels = ['Background → Foreground', 'Foreground → Background']

    plt.figure(figsize=(10, 7))
    plt.bar(labels, values)
    plt.ylabel('Pixels')
    plt.title('Foreground / Background Errors')
    plt.tight_layout()
    plt.savefig(output_dir / 'foreground_background_errors.png', dpi=200)
    plt.close()


def compute_confidence_threshold_analysis_streaming(stats, confusion, output_dir):
    rows = []

    for index, cls in enumerate(VALID_CLASSES):
        original_tp = int(confusion[index, index])
        original_fn = int(confusion[index, :].sum() - original_tp)
        original_fp = int(confusion[:, index].sum() - original_tp)

        original_iou = original_tp / (original_tp + original_fp + original_fn) if original_tp + original_fp + original_fn > 0 else 0.0

        correct_hist = stats['threshold_correct_hist'][index]
        wrong_hist = stats['threshold_wrong_hist'][index]

        correct_cumsum = np.cumsum(correct_hist[::-1])[::-1]
        wrong_cumsum = np.cumsum(wrong_hist[::-1])[::-1]

        best_threshold = 0.0
        best_iou = original_iou
        best_tp = original_tp
        best_fp = original_fp
        best_fn = original_fn

        for threshold in range(101):
            tp = int(correct_cumsum[threshold])
            fp = int(wrong_cumsum[threshold])
            fn = original_fn + (original_tp - tp)

            iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0

            if iou > best_iou:
                best_iou = iou
                best_threshold = threshold / 100.0
                best_tp = tp
                best_fp = fp
                best_fn = fn

        rows.append({
            'class_id': cls,
            'class_name': CLASS_NAMES[cls],
            'best_threshold': best_threshold,
            'original_IoU': original_iou,
            'best_IoU': best_iou,
            'delta_IoU': best_iou - original_iou,
            'original_TP': original_tp,
            'best_TP': best_tp,
            'delta_TP': best_tp - original_tp,
            'original_FP': original_fp,
            'best_FP': best_fp,
            'delta_FP': best_fp - original_fp,
            'original_FN': original_fn,
            'best_FN': best_fn,
            'delta_FN': best_fn - original_fn
        })

    threshold_df = pd.DataFrame(rows)

    threshold_df.to_csv(output_dir / 'confidence_threshold_analysis.csv', index=False)

    print()
    print('=' * 100)
    print('Confidence Threshold Analysis')
    print('=' * 100)
    print(threshold_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print()
    print(f'Saved: {output_dir / "confidence_threshold_analysis.csv"}')

    return threshold_df


def compute_topk_confidence_statistics_streaming(stats, output_dir):
    rows = []

    for index, cls in enumerate(VALID_CLASSES):
        total = int(stats['topk_total'][index])

        if total == 0:
            rank1 = 0
            rank2 = 0
            rank3 = 0
            rank4plus = 0
        else:
            rank1 = int(stats['topk_rank_counts'][index, 1])
            rank2 = int(stats['topk_rank_counts'][index, 2])
            rank3 = int(stats['topk_rank_counts'][index, 3])
            rank4plus = int(stats['topk_rank_counts'][index, 4] + stats['topk_rank_counts'][index, 5] + stats['topk_rank_counts'][index, 6] + stats['topk_rank_counts'][index, 7])

        rows.append({
            'class_id': cls,
            'class_name': CLASS_NAMES[cls],
            'total_pixels': total,
            'GT_Top1_count': rank1,
            'GT_Top1_percent': rank1 / total * 100 if total > 0 else 0,
            'GT_Top2_count': rank2,
            'GT_Top2_percent': rank2 / total * 100 if total > 0 else 0,
            'GT_Top3_count': rank3,
            'GT_Top3_percent': rank3 / total * 100 if total > 0 else 0,
            'GT_Top3_or_better_percent': (rank1 + rank2 + rank3) / total * 100 if total > 0 else 0,
            'GT_Top4plus_percent': rank4plus / total * 100 if total > 0 else 0,
            'Top1_conf_mean': stats['top1_conf_sum'][index] / total if total > 0 else 0,
            'Top2_conf_mean': stats['top2_conf_sum'][index] / total if total > 0 else 0,
            'Top3_conf_mean': stats['top3_conf_sum'][index] / total if total > 0 else 0,
            'Top1_Top2_margin_mean': stats['top1_top2_margin_sum'][index] / total if total > 0 else 0,
            'Top2_Top3_margin_mean': stats['top2_top3_margin_sum'][index] / total if total > 0 else 0,
            'Top1_Top3_margin_mean': stats['top1_top3_margin_sum'][index] / total if total > 0 else 0
        })

    df = pd.DataFrame(rows)

    df.to_csv(output_dir / 'topk_confidence_statistics.csv', index=False)

    print()
    print('=' * 120)
    print('Top-K Confidence Statistics')
    print('=' * 120)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    total_pixels = int(stats['topk_total'].sum())
    rank1_total = int(stats['topk_rank_counts'][:, 1].sum())
    rank2_total = int(stats['topk_rank_counts'][:, 2].sum())
    rank3_total = int(stats['topk_rank_counts'][:, 3].sum())
    rank4plus_total = int(stats['topk_rank_counts'][:, 4:].sum())

    print()
    print('=' * 80)
    print('Overall GT Rank Distribution')
    print('=' * 80)

    if total_pixels > 0:
        print(f'GT = Top1 : {rank1_total:,} ({rank1_total / total_pixels * 100:.2f}%)')
        print(f'GT = Top2 : {rank2_total:,} ({rank2_total / total_pixels * 100:.2f}%)')
        print(f'GT = Top3 : {rank3_total:,} ({rank3_total / total_pixels * 100:.2f}%)')
        print(f'GT > Top3 : {rank4plus_total:,} ({rank4plus_total / total_pixels * 100:.2f}%)')
    else:
        print('No valid pixels.')

    print()
    print(f'Saved: {output_dir / "topk_confidence_statistics.csv"}')

    return df


def main():
    ensure_dir(OUTPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    print('=' * 80)
    print('SegFormer Prediction Analysis')
    print('=' * 80)
    print(f'Config: {CONFIG_PATH}')
    print(f'Checkpoint: {CHECKPOINT_PATH}')
    print(f'Output: {OUTPUT_DIR}')
    print(f'Valid classes: {VALID_CLASSES}')
    print('Ignore class 0: excluded')
    print('Vehicle class 8: excluded')
    print('Streaming statistics: enabled')
    print('=' * 80)

    cfg = Config.fromfile(CONFIG_PATH)
    cfg.work_dir = OUTPUT_DIR
    cfg.launcher = 'none'

    model = init_model(cfg, checkpoint=None, device=DEVICE)
    model = load_checkpoint(model, CHECKPOINT_PATH, USE_EMA)
    model.eval()

    runner = Runner.from_cfg(cfg)
    dataloader = runner.val_dataloader
    dataloader.dataset.pipeline = Compose(cfg.val_pipeline)

    print('=' * 80)
    print('Validation samples')
    print('=' * 80)

    confusion = np.zeros((len(VALID_CLASSES), len(VALID_CLASSES)), dtype=np.int64)
    stats = create_streaming_stats()

    total_pixels = 0
    valid_pixels = 0

    for data_batch in tqdm(dataloader, desc='Inference'):
        logits = get_logits(model, data_batch)

        probabilities = torch.softmax(logits, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

        for i in range(prediction.shape[0]):
            gt = get_gt_mask(data_batch, i).detach().cpu().numpy().astype(np.int64)
            pred = prediction[i].detach().cpu().numpy().astype(np.int64)
            conf = confidence[i].detach().cpu().numpy().astype(np.float32)

            if gt.shape != pred.shape:
                pred_tensor = prediction[i:i + 1].float().unsqueeze(1)
                pred_tensor = F.interpolate(pred_tensor, size=gt.shape, mode='nearest')
                pred = pred_tensor.squeeze().cpu().numpy().astype(np.int64)

                conf_tensor = confidence[i:i + 1].unsqueeze(1)
                conf_tensor = F.interpolate(conf_tensor, size=gt.shape, mode='nearest')
                conf = conf_tensor.squeeze().cpu().numpy().astype(np.float32)

                prob_tensor = probabilities[i:i + 1]
                prob_tensor = F.interpolate(prob_tensor, size=gt.shape, mode='bilinear', align_corners=False)
                prob = prob_tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            else:
                prob = probabilities[i].permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)

            total_pixels += gt.size
            valid_gt = np.isin(gt, VALID_CLASSES)
            valid_pixels += int(valid_gt.sum())

            confusion += compute_confusion_matrix(gt, pred)
            update_streaming_stats(stats, gt, pred, conf, prob)

            del gt, pred, conf, prob

        del logits, probabilities, confidence, prediction

    print()
    print('=' * 80)
    print('Analysis')
    print('=' * 80)

    metrics_df = compute_metrics(confusion)
    confidence_df = compute_confidence_statistics_streaming(stats)
    error_df = compute_error_pairs_streaming(stats)
    threshold_df = compute_confidence_threshold_analysis_streaming(stats, confusion, output_dir)
    topk_df = compute_topk_confidence_statistics_streaming(stats, output_dir)

    miou = metrics_df['IoU'].mean()
    mean_precision = metrics_df['Precision'].mean()
    mean_recall = metrics_df['Recall'].mean()

    print(f'Total pixels: {total_pixels}')
    print(f'Valid pixels: {valid_pixels}')
    print(f'Ignored pixels: {total_pixels - valid_pixels}')
    print()
    print(f'mIoU: {miou * 100:.4f}%')
    print(f'mPrecision: {mean_precision * 100:.4f}%')
    print(f'mRecall: {mean_recall * 100:.4f}%')
    print()
    print(metrics_df.to_string(index=False))

    metrics_df.to_csv(output_dir / 'class_metrics.csv', index=False)
    confidence_df.to_csv(output_dir / 'confidence_by_class.csv', index=False)
    error_df.to_csv(output_dir / 'error_pairs.csv', index=False)

    np.save(output_dir / 'confusion_matrix.npy', confusion)

    summary = {
        'num_classes_evaluated': len(VALID_CLASSES),
        'valid_classes': VALID_CLASSES,
        'excluded_classes': [IGNORE_INDEX, VEHICLE_CLASS],
        'total_pixels': int(total_pixels),
        'valid_pixels': int(valid_pixels),
        'ignored_pixels': int(total_pixels - valid_pixels),
        'mIoU': float(miou),
        'mPrecision': float(mean_precision),
        'mRecall': float(mean_recall)
    }

    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    plot_confusion_matrix(confusion, output_dir)
    plot_normalized_confusion_matrix(confusion, output_dir)
    plot_tp_fp_fn(metrics_df, output_dir)
    plot_class_metrics(metrics_df, output_dir)
    plot_prediction_distribution_streaming(stats, output_dir)
    plot_correct_wrong_confidence_streaming(stats, output_dir)
    plot_confidence_by_gt_streaming(confidence_df, output_dir)
    plot_individual_confidence_streaming(stats, output_dir)
    plot_error_pairs(error_df, output_dir)
    plot_error_pair_confidence(error_df, output_dir)
    plot_foreground_background_errors_streaming(stats, output_dir)
    plot_individual_tp_fp_fn(metrics_df, output_dir)

    print()
    print('=' * 80)
    print('Saved')
    print('=' * 80)
    print(f'Output directory: {OUTPUT_DIR}')
    print('  confusion_matrix.png')
    print('  confusion_matrix_normalized.png')
    print('  tp_fp_fn.png')
    print('  class_metrics.png')
    print('  prediction_distribution.png')
    print('  correct_wrong_confidence.png')
    print('  confidence_by_gt.png')
    print('  top_error_pairs.png')
    print('  top_error_pair_confidence.png')
    print('  foreground_background_errors.png')
    print('  class_metrics.csv')
    print('  confidence_by_class.csv')
    print('  error_pairs.csv')
    print('  confusion_matrix.npy')
    print('  summary.json')
    print('  confidence_threshold_analysis.csv')
    print('  topk_confidence_statistics.csv')
    print('=' * 80)


if __name__ == '__main__':
    main()
    