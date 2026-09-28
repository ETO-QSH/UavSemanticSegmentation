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
sys.path.insert(0, 'submit')
import UVDD.unl_uvdd_train

from mmseg.apis import init_model
from mmseg.utils import register_all_modules

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import Runner
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS


CONFIG_PATH = 'submit/UVDD/unl_uvdd_config.py'
CHECKPOINT_PATH = 'submit/work_dirs/upernet_swin_uvdd/best_uvdd_mIoU_epoch_32.pth'
OUTPUT_DIR = 'submit/work_dirs/upernet_swin_uvdd/analysis'
DEVICE = 'cuda:0'

USE_EMA = True

NUM_CLASSES = 9
IGNORE_INDEX = 0
VEHICLE_CLASS = 8
VALID_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8]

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


JSON_PATH = 'submit/domain_labels_test.json'
MASK_DIR = 'cheater/TestOrganized/masks'


@DATASETS.register_module()
class Test2UAVDataset(BaseSegDataset):
    METAINFO = dict(classes=tuple(CLASS_NAMES.values()), palette=[[0, 0, 0], [128, 128, 128], [0, 0, 255], [128, 0, 128], [0, 255, 255], [128, 128, 0], [0, 128, 0], [255, 255, 0], [255, 0, 0]], label_map={i: i for i in range(NUM_CLASSES)}, reduce_zero_label=False)

    def __init__(self, json_path=None, mask_dir=None, domain_filter=None, **kwargs):
        self.json_path = json_path
        self.mask_dir = mask_dir
        self.domain_filter = domain_filter
        super().__init__(img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        data_list = []

        for s in data.get('samples', []):
            if s.get('split') != 'test-2':
                continue
            if self.domain_filter is not None and s.get('domain') != self.domain_filter:
                continue

            img_path = s['image']
            mask_path = os.path.join(self.mask_dir, os.path.basename(img_path))

            if not os.path.exists(mask_path):
                raise FileNotFoundError(f'Mask not found: {mask_path}')

            data_list.append(dict(img_path=img_path, seg_map_path=mask_path, domain=s.get('domain')))

        print(f"[Test2UAVDataset] split='test-2' domain='{self.domain_filter}' | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = False
        return self.pipeline(data_info)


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
                raise RuntimeError('USE_EMA=True but checkpoint["ema"] is not a state dict.')
        else:
            raise RuntimeError('USE_EMA=True but EMA state dict was not found in checkpoint.')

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
        raise RuntimeError(f'Checkpoint has {len(missing_keys)} missing keys, refusing to run inference.')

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
    else:
        raise RuntimeError('Cannot find gt_sem_seg in data sample')

    if gt.ndim == 3:
        gt = gt.squeeze(0)

    return gt


def compute_confusion_matrix(gt, pred):
    confusion = np.zeros((len(VALID_CLASSES), len(VALID_CLASSES)), dtype=np.int64)

    gt = gt.reshape(-1)
    pred = pred.reshape(-1)

    valid = np.isin(gt, VALID_CLASSES)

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
        'fg_to_bg': 0,
        'pair_counts': np.zeros((num_classes, num_classes), dtype=np.int64),
        'pair_conf_sum': np.zeros((num_classes, num_classes), dtype=np.float64),
        'pair_gt_prob_sum': np.zeros((num_classes, num_classes), dtype=np.float64),
        'pair_pred_prob_sum': np.zeros((num_classes, num_classes), dtype=np.float64),
        'pair_margin_sum': np.zeros((num_classes, num_classes), dtype=np.float64)
    }

    return stats


def confidence_to_hist(confidence, bins):
    confidence = np.asarray(confidence, dtype=np.float32)
    confidence = np.clip(confidence, 0.0, 1.0)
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

        stats['threshold_correct_hist'][gt_index] += confidence_to_hist(threshold_correct_conf, 100)
        stats['threshold_wrong_hist'][gt_index] += confidence_to_hist(threshold_wrong_conf, 100)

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

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        gt_mask = gt == gt_class

        if not np.any(gt_mask):
            continue

        for pred_index, pred_class in enumerate(VALID_CLASSES):
            pair_mask = gt_mask & (pred == pred_class)

            if not np.any(pair_mask):
                continue

            count = int(np.count_nonzero(pair_mask))

            stats['pair_counts'][gt_index, pred_index] += count

            pair_conf = conf[pair_mask]
            pair_gt_prob = prob[pair_mask, gt_class]
            pair_pred_prob = prob[pair_mask, pred_class]

            stats['pair_conf_sum'][gt_index, pred_index] += np.sum(pair_conf, dtype=np.float64)
            stats['pair_gt_prob_sum'][gt_index, pred_index] += np.sum(pair_gt_prob, dtype=np.float64)
            stats['pair_pred_prob_sum'][gt_index, pred_index] += np.sum(pair_pred_prob, dtype=np.float64)
            stats['pair_margin_sum'][gt_index, pred_index] += np.sum(pair_pred_prob - pair_gt_prob, dtype=np.float64)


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

    return pd.DataFrame(rows).sort_values('pixels', ascending=False).reset_index(drop=True)


def compute_pairwise_analysis(stats, output_dir):
    rows = []
    summary_rows = []
    pair_dir = output_dir / 'pairwise'
    ensure_dir(pair_dir)

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        gt_total = int(stats['class_pixels'][gt_index])

        for pred_index, pred_class in enumerate(VALID_CLASSES):
            if gt_class == pred_class:
                continue

            count = int(stats['pair_counts'][gt_index, pred_index])

            if count == 0:
                continue

            mean_conf = stats['pair_conf_sum'][gt_index, pred_index] / count
            mean_gt_prob = stats['pair_gt_prob_sum'][gt_index, pred_index] / count
            mean_pred_prob = stats['pair_pred_prob_sum'][gt_index, pred_index] / count
            mean_margin = stats['pair_margin_sum'][gt_index, pred_index] / count

            rows.append({
                'GT_ID': gt_class,
                'GT_Class': CLASS_NAMES[gt_class],
                'Pred_ID': pred_class,
                'Pred_Class': CLASS_NAMES[pred_class],
                'Pixels': count,
                'GT_Total': gt_total,
                'Percent_of_GT': count / gt_total * 100 if gt_total > 0 else 0.0,
                'Mean_Top1_Confidence': mean_conf,
                'Mean_GT_Probability': mean_gt_prob,
                'Mean_Pred_Probability': mean_pred_prob,
                'Mean_Pred_GT_Margin': mean_margin
            })

    df = pd.DataFrame(rows)

    if len(df) > 0:
        df = df.sort_values('Pixels', ascending=False).reset_index(drop=True)

    df.to_csv(output_dir / 'pairwise_analysis.csv', index=False)
    df.to_csv(output_dir / 'pair_analysis.csv', index=False)

    for class_a_index in range(len(VALID_CLASSES)):
        class_a = VALID_CLASSES[class_a_index]

        for class_b_index in range(class_a_index + 1, len(VALID_CLASSES)):
            class_b = VALID_CLASSES[class_b_index]

            a_to_b = int(stats['pair_counts'][class_a_index, class_b_index])
            b_to_a = int(stats['pair_counts'][class_b_index, class_a_index])

            a_total = int(stats['class_pixels'][class_a_index])
            b_total = int(stats['class_pixels'][class_b_index])

            a_tp = int(stats['pair_counts'][class_a_index, class_a_index])
            b_tp = int(stats['pair_counts'][class_b_index, class_b_index])

            binary_total = a_total + b_total
            binary_correct = a_tp + b_tp

            pair_accuracy = binary_correct / binary_total if binary_total > 0 else 0.0

            a_to_b_conf = stats['pair_conf_sum'][class_a_index, class_b_index] / a_to_b if a_to_b > 0 else 0.0
            b_to_a_conf = stats['pair_conf_sum'][class_b_index, class_a_index] / b_to_a if b_to_a > 0 else 0.0

            a_to_b_a_prob = stats['pair_gt_prob_sum'][class_a_index, class_b_index] / a_to_b if a_to_b > 0 else 0.0
            a_to_b_b_prob = stats['pair_pred_prob_sum'][class_a_index, class_b_index] / a_to_b if a_to_b > 0 else 0.0

            b_to_a_b_prob = stats['pair_gt_prob_sum'][class_b_index, class_a_index] / b_to_a if b_to_a > 0 else 0.0
            b_to_a_a_prob = stats['pair_pred_prob_sum'][class_b_index, class_a_index] / b_to_a if b_to_a > 0 else 0.0

            a_to_b_margin = stats['pair_margin_sum'][class_a_index, class_b_index] / a_to_b if a_to_b > 0 else 0.0
            b_to_a_margin = stats['pair_margin_sum'][class_b_index, class_a_index] / b_to_a if b_to_a > 0 else 0.0

            pair_rows = [
                {
                    'GT_Class': CLASS_NAMES[class_a],
                    'GT_ID': class_a,
                    'Pred_Class': CLASS_NAMES[class_b],
                    'Pred_ID': class_b,
                    'Direction': f'{CLASS_NAMES[class_a]} -> {CLASS_NAMES[class_b]}',
                    'Pixels': a_to_b,
                    'Percent_of_GT': a_to_b / a_total * 100 if a_total > 0 else 0.0,
                    'Mean_Top1_Confidence': a_to_b_conf,
                    'Mean_GT_Probability': a_to_b_a_prob,
                    'Mean_Pred_Probability': a_to_b_b_prob,
                    'Mean_Pred_GT_Margin': a_to_b_margin
                },
                {
                    'GT_Class': CLASS_NAMES[class_b],
                    'GT_ID': class_b,
                    'Pred_Class': CLASS_NAMES[class_a],
                    'Pred_ID': class_a,
                    'Direction': f'{CLASS_NAMES[class_b]} -> {CLASS_NAMES[class_a]}',
                    'Pixels': b_to_a,
                    'Percent_of_GT': b_to_a / b_total * 100 if b_total > 0 else 0.0,
                    'Mean_Top1_Confidence': b_to_a_conf,
                    'Mean_GT_Probability': b_to_a_b_prob,
                    'Mean_Pred_Probability': b_to_a_a_prob,
                    'Mean_Pred_GT_Margin': b_to_a_margin
                }
            ]

            pair_df = pd.DataFrame(pair_rows)
            pair_name = f'{CLASS_NAMES[class_a]}_vs_{CLASS_NAMES[class_b]}.csv'
            pair_df.to_csv(pair_dir / pair_name, index=False)

            summary_rows.append({
                'Class_A_ID': class_a,
                'Class_A': CLASS_NAMES[class_a],
                'Class_B_ID': class_b,
                'Class_B': CLASS_NAMES[class_b],
                'A_Total': a_total,
                'B_Total': b_total,
                'A_TP': a_tp,
                'B_TP': b_tp,
                'A_to_B': a_to_b,
                'B_to_A': b_to_a,
                'A_to_B_Percent_of_A_GT': a_to_b / a_total * 100 if a_total > 0 else 0.0,
                'B_to_A_Percent_of_B_GT': b_to_a / b_total * 100 if b_total > 0 else 0.0,
                'A_to_B_Percent_of_A_FN': a_to_b / (a_total - a_tp) * 100 if a_total - a_tp > 0 else 0.0,
                'B_to_A_Percent_of_B_FN': b_to_a / (b_total - b_tp) * 100 if b_total - b_tp > 0 else 0.0,
                'A_to_B_Mean_Confidence': a_to_b_conf,
                'B_to_A_Mean_Confidence': b_to_a_conf,
                'A_to_B_Mean_A_Probability': a_to_b_a_prob,
                'A_to_B_Mean_B_Probability': a_to_b_b_prob,
                'B_to_A_Mean_B_Probability': b_to_a_b_prob,
                'B_to_A_Mean_A_Probability': b_to_a_a_prob,
                'A_to_B_Margin': a_to_b_margin,
                'B_to_A_Margin': b_to_a_margin,
                'Binary_Pair_Accuracy': pair_accuracy
            })

    summary_df = pd.DataFrame(summary_rows)

    if len(summary_df) > 0:
        summary_df = summary_df.sort_values('A_to_B', ascending=False).reset_index(drop=True)

    summary_df.to_csv(output_dir / 'pairwise_summary.csv', index=False)
    summary_df.to_csv(output_dir / 'pair_analysis_summary.csv', index=False)

    print()
    print('=' * 150)
    print('Pairwise Class Analysis')
    print('=' * 150)

    if len(summary_df) > 0:
        display_columns = [
            'Class_A',
            'Class_B',
            'A_to_B',
            'B_to_A',
            'A_to_B_Percent_of_A_GT',
            'B_to_A_Percent_of_B_GT',
            'A_to_B_Percent_of_A_FN',
            'B_to_A_Percent_of_B_FN',
            'A_to_B_Mean_Confidence',
            'B_to_A_Mean_Confidence',
            'Binary_Pair_Accuracy'
        ]

        print(summary_df[display_columns].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print()
    print(f'Saved: {output_dir / "pair_analysis.csv"}')
    print(f'Saved: {output_dir / "pair_analysis_summary.csv"}')

    return df, summary_df


def compute_class_decision_summary(stats, output_dir):
    rows = []

    for class_index, cls in enumerate(VALID_CLASSES):
        total = int(stats['class_pixels'][class_index])
        tp = int(stats['pair_counts'][class_index, class_index])
        fn = total - tp

        candidate_rows = []

        for pred_index, pred_class in enumerate(VALID_CLASSES):
            if pred_class == cls:
                continue

            count = int(stats['pair_counts'][class_index, pred_index])

            if count == 0:
                continue

            percent_fn = count / fn * 100 if fn > 0 else 0.0
            mean_conf = stats['pair_conf_sum'][class_index, pred_index] / count
            mean_gt_prob = stats['pair_gt_prob_sum'][class_index, pred_index] / count
            mean_pred_prob = stats['pair_pred_prob_sum'][class_index, pred_index] / count
            margin = stats['pair_margin_sum'][class_index, pred_index] / count

            candidate_rows.append({
                'pred_class': pred_class,
                'count': count,
                'percent_fn': percent_fn,
                'mean_conf': mean_conf,
                'mean_gt_prob': mean_gt_prob,
                'mean_pred_prob': mean_pred_prob,
                'margin': margin
            })

        candidate_rows.sort(key=lambda x: x['count'], reverse=True)

        row = {
            'Class_ID': cls,
            'Class': CLASS_NAMES[cls],
            'GT_Pixels': total,
            'TP': tp,
            'FN': fn
        }

        for rank in range(3):
            prefix = f'Top{rank + 1}'

            if rank < len(candidate_rows):
                item = candidate_rows[rank]

                row[f'{prefix}_Confused_With'] = CLASS_NAMES[item['pred_class']]
                row[f'{prefix}_Pixels'] = item['count']
                row[f'{prefix}_Percent_of_FN'] = item['percent_fn']
                row[f'{prefix}_Mean_Confidence'] = item['mean_conf']
                row[f'{prefix}_Mean_GT_Probability'] = item['mean_gt_prob']
                row[f'{prefix}_Mean_Pred_Probability'] = item['mean_pred_prob']
                row[f'{prefix}_Pred_GT_Margin'] = item['margin']
            else:
                row[f'{prefix}_Confused_With'] = ''
                row[f'{prefix}_Pixels'] = 0
                row[f'{prefix}_Percent_of_FN'] = 0.0
                row[f'{prefix}_Mean_Confidence'] = 0.0
                row[f'{prefix}_Mean_GT_Probability'] = 0.0
                row[f'{prefix}_Mean_Pred_Probability'] = 0.0
                row[f'{prefix}_Pred_GT_Margin'] = 0.0

        rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv(output_dir / 'class_decision_summary.csv', index=False)

    print()
    print('=' * 120)
    print('Class Decision Summary')
    print('=' * 120)

    display_columns = [
        'Class',
        'GT_Pixels',
        'TP',
        'FN',
        'Top1_Confused_With',
        'Top1_Pixels',
        'Top1_Percent_of_FN',
        'Top1_Mean_Confidence',
        'Top1_Mean_GT_Probability',
        'Top1_Mean_Pred_Probability',
        'Top1_Pred_GT_Margin',
        'Top2_Confused_With',
        'Top2_Pixels',
        'Top2_Percent_of_FN',
        'Top3_Confused_With',
        'Top3_Pixels',
        'Top3_Percent_of_FN'
    ]

    print(df[display_columns].to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    print()
    print(f'Saved: {output_dir / "class_decision_summary.csv"}')

    return df


def compute_class_tp_fp_fn_detail(stats, confusion, output_dir):
    detail_dir = output_dir / 'class_tp_fp_fn'
    ensure_dir(detail_dir)

    for class_index, cls in enumerate(VALID_CLASSES):
        total_gt = int(stats['class_pixels'][class_index])
        tp = int(confusion[class_index, class_index])
        fn = total_gt - tp
        fp = int(confusion[:, class_index].sum() - tp)

        rows = []

        rows.append({
            'Class': CLASS_NAMES[cls],
            'Class_ID': cls,
            'Type': 'TP',
            'Related_Class': CLASS_NAMES[cls],
            'Pixels': tp,
            'Percent_of_GT': tp / total_gt * 100 if total_gt > 0 else 0.0,
            'Percent_of_FN': 0.0,
            'Mean_Top1_Confidence': stats['pair_conf_sum'][class_index, class_index] / tp if tp > 0 else 0.0,
            'Mean_GT_Probability': stats['pair_gt_prob_sum'][class_index, class_index] / tp if tp > 0 else 0.0,
            'Mean_Pred_Probability': stats['pair_pred_prob_sum'][class_index, class_index] / tp if tp > 0 else 0.0,
            'Mean_Pred_GT_Margin': stats['pair_margin_sum'][class_index, class_index] / tp if tp > 0 else 0.0
        })

        for pred_index, pred_class in enumerate(VALID_CLASSES):
            if pred_class == cls:
                continue

            count = int(stats['pair_counts'][class_index, pred_index])

            if count == 0:
                continue

            rows.append({
                'Class': CLASS_NAMES[cls],
                'Class_ID': cls,
                'Type': 'FN',
                'Related_Class': CLASS_NAMES[pred_class],
                'Pixels': count,
                'Percent_of_GT': count / total_gt * 100 if total_gt > 0 else 0.0,
                'Percent_of_FN': count / fn * 100 if fn > 0 else 0.0,
                'Mean_Top1_Confidence': stats['pair_conf_sum'][class_index, pred_index] / count,
                'Mean_GT_Probability': stats['pair_gt_prob_sum'][class_index, pred_index] / count,
                'Mean_Pred_Probability': stats['pair_pred_prob_sum'][class_index, pred_index] / count,
                'Mean_Pred_GT_Margin': stats['pair_margin_sum'][class_index, pred_index] / count
            })

        for gt_index, gt_class in enumerate(VALID_CLASSES):
            if gt_class == cls:
                continue

            count = int(stats['pair_counts'][gt_index, class_index])

            if count == 0:
                continue

            gt_total = int(stats['class_pixels'][gt_index])
            gt_tp = int(stats['pair_counts'][gt_index, gt_index])
            gt_fn = gt_total - gt_tp

            rows.append({
                'Class': CLASS_NAMES[cls],
                'Class_ID': cls,
                'Type': 'FP',
                'Related_Class': CLASS_NAMES[gt_class],
                'Pixels': count,
                'Percent_of_GT': count / gt_total * 100 if gt_total > 0 else 0.0,
                'Percent_of_FN': count / gt_fn * 100 if gt_fn > 0 else 0.0,
                'Mean_Top1_Confidence': stats['pair_conf_sum'][gt_index, class_index] / count,
                'Mean_GT_Probability': stats['pair_gt_prob_sum'][gt_index, class_index] / count,
                'Mean_Pred_Probability': stats['pair_pred_prob_sum'][gt_index, class_index] / count,
                'Mean_Pred_GT_Margin': stats['pair_margin_sum'][gt_index, class_index] / count
            })

        df = pd.DataFrame(rows)
        df = df.sort_values(['Type', 'Pixels'], ascending=[True, False])

        df.to_csv(detail_dir / f'{cls}_{CLASS_NAMES[cls]}.csv', index=False)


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

    normalized = np.divide(
        confusion,
        row_sum,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_sum != 0
    )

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
        plt.title(f'{CLASS_NAMES[cls]} Confidence Distribution')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(confidence_dir / f'{cls}_{CLASS_NAMES[cls]}_confidence.png', dpi=200)
        plt.close()


def plot_individual_tp_fp_fn(metrics_df, output_dir):
    tp_fp_fn_dir = output_dir / 'tp_fp_fn_by_class'
    ensure_dir(tp_fp_fn_dir)

    for _, row in metrics_df.iterrows():
        labels = ['TP', 'FP', 'FN']
        values = [row['TP'], row['FP'], row['FN']]

        plt.figure(figsize=(8, 6))
        
        if sum(values) <= 0:
            plt.close()
            continue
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
            rank4plus = int(stats['topk_rank_counts'][index, 4:].sum())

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


def save_pairwise_matrix(stats, output_dir):
    matrix = stats['pair_counts'].astype(np.int64)

    labels = [CLASS_NAMES[c] for c in VALID_CLASSES]

    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
    matrix_df.index.name = 'GT'

    matrix_df.to_csv(output_dir / 'pairwise_confusion_matrix.csv')


def save_probability_matrix(stats, output_dir):
    rows = []

    for gt_index, gt_class in enumerate(VALID_CLASSES):
        for pred_index, pred_class in enumerate(VALID_CLASSES):
            count = int(stats['pair_counts'][gt_index, pred_index])

            if count == 0:
                continue

            rows.append({
                'GT_ID': gt_class,
                'GT_Class': CLASS_NAMES[gt_class],
                'Pred_ID': pred_class,
                'Pred_Class': CLASS_NAMES[pred_class],
                'Pixels': count,
                'Mean_Confidence': stats['pair_conf_sum'][gt_index, pred_index] / count,
                'Mean_GT_Probability': stats['pair_gt_prob_sum'][gt_index, pred_index] / count,
                'Mean_Pred_Probability': stats['pair_pred_prob_sum'][gt_index, pred_index] / count,
                'Mean_Pred_GT_Margin': stats['pair_margin_sum'][gt_index, pred_index] / count
            })

    df = pd.DataFrame(rows)

    if len(df) > 0:
        df = df.sort_values('Pixels', ascending=False).reset_index(drop=True)

    df.to_csv(output_dir / 'probability_by_confusion.csv', index=False)

    return df


def print_top_confusions(error_df):
    print()
    print('=' * 110)
    print('Top 20 Directional Confusions')
    print('=' * 110)

    if len(error_df) == 0:
        print('No errors.')
        return

    display_columns = [
        'gt_class',
        'pred_class',
        'pixels',
        'mean_confidence',
        'median_confidence'
    ]

    print(error_df.head(20)[display_columns].to_string(index=False, float_format=lambda x: f'{x:.6f}'))


def print_top_pairwise(summary_df):
    print()
    print('=' * 130)
    print('Top Pairwise Confusion Groups')
    print('=' * 130)

    if len(summary_df) == 0:
        print('No pairwise errors.')
        return

    display_columns = [
        'Class_A',
        'Class_B',
        'A_to_B',
        'B_to_A',
        'A_to_B_Percent_of_A_FN',
        'B_to_A_Percent_of_B_FN',
        'A_to_B_Mean_Confidence',
        'B_to_A_Mean_Confidence',
        'Binary_Pair_Accuracy'
    ]

    print(summary_df.head(21)[display_columns].to_string(index=False, float_format=lambda x: f'{x:.6f}'))


def save_summary_txt(output_dir, metrics_df, confidence_df, error_df, pairwise_summary_df, total_pixels, valid_pixels):
    path = output_dir / 'analysis_summary.txt'

    miou = metrics_df['IoU'].mean()
    mean_precision = metrics_df['Precision'].mean()
    mean_recall = metrics_df['Recall'].mean()

    with open(path, 'w', encoding='utf-8') as f:
        f.write('=' * 100 + '\n')
        f.write('UVDD Prediction Analysis Summary\n')
        f.write('=' * 100 + '\n\n')

        f.write(f'Total pixels: {total_pixels:,}\n')
        f.write(f'Valid pixels: {valid_pixels:,}\n')
        f.write(f'Ignored pixels: {total_pixels - valid_pixels:,}\n')
        f.write(f'mIoU: {miou * 100:.6f}%\n')
        f.write(f'mPrecision: {mean_precision * 100:.6f}%\n')
        f.write(f'mRecall: {mean_recall * 100:.6f}%\n\n')

        f.write('=' * 100 + '\n')
        f.write('Class Metrics\n')
        f.write('=' * 100 + '\n')
        f.write(metrics_df.to_string(index=False) + '\n\n')

        f.write('=' * 100 + '\n')
        f.write('Confidence Statistics\n')
        f.write('=' * 100 + '\n')
        f.write(confidence_df.to_string(index=False) + '\n\n')

        f.write('=' * 100 + '\n')
        f.write('Top Directional Errors\n')
        f.write('=' * 100 + '\n')
        f.write(error_df.head(50).to_string(index=False) + '\n\n')

        f.write('=' * 100 + '\n')
        f.write('Pairwise Summary\n')
        f.write('=' * 100 + '\n')
        f.write(pairwise_summary_df.to_string(index=False) + '\n')



def plot_pair_analysis_overview(pairwise_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if pairwise_df.empty:
        return

    df = pairwise_df.copy()
    df['Direction'] = df['GT_Class'].astype(str) + ' → ' + df['Pred_Class'].astype(str)
    top = df.sort_values('Pixels', ascending=False).head(42).iloc[::-1]

    plt.figure(figsize=(14, 12))
    plt.barh(top['Direction'], top['Pixels'])
    plt.xlabel('Pixels')
    plt.ylabel('Confusion Direction')
    plt.title('All Directional Confusions')
    plt.tight_layout()
    plt.savefig(plot_dir / '01_all_directional_confusions.png', dpi=200)
    plt.close()

    top = df.sort_values('Percent_of_GT', ascending=False).head(42).iloc[::-1]
    plt.figure(figsize=(14, 12))
    plt.barh(top['Direction'], top['Percent_of_GT'])
    plt.xlabel('Percent of GT (%)')
    plt.ylabel('Confusion Direction')
    plt.title('Directional Confusions by Percent of GT')
    plt.tight_layout()
    plt.savefig(plot_dir / '02_directional_confusions_percent_gt.png', dpi=200)
    plt.close()

    top = df.sort_values('Mean_Top1_Confidence', ascending=False).head(42).iloc[::-1]
    plt.figure(figsize=(14, 12))
    plt.barh(top['Direction'], top['Mean_Top1_Confidence'])
    plt.xlabel('Mean Top1 Confidence')
    plt.ylabel('Confusion Direction')
    plt.xlim(0, 1)
    plt.title('Directional Confusion Confidence')
    plt.tight_layout()
    plt.savefig(plot_dir / '03_directional_confusion_confidence.png', dpi=200)
    plt.close()

    plt.figure(figsize=(12, 9))
    pivot = df.pivot_table(index='GT_Class', columns='Pred_Class', values='Pixels', aggfunc='sum', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='d', cmap='Reds')
    plt.xlabel('Predicted Class')
    plt.ylabel('Ground Truth Class')
    plt.title('Directional Error Matrix')
    plt.tight_layout()
    plt.savefig(plot_dir / '04_directional_error_matrix.png', dpi=200)
    plt.close()

    plt.figure(figsize=(12, 9))
    pivot = df.pivot_table(index='GT_Class', columns='Pred_Class', values='Mean_Top1_Confidence', aggfunc='mean', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='Oranges', vmin=0, vmax=1)
    plt.xlabel('Predicted Class')
    plt.ylabel('Ground Truth Class')
    plt.title('Mean Confidence by Confusion')
    plt.tight_layout()
    plt.savefig(plot_dir / '05_confusion_confidence_matrix.png', dpi=200)
    plt.close()

    plt.figure(figsize=(12, 9))
    pivot = df.pivot_table(index='GT_Class', columns='Pred_Class', values='Mean_Pred_GT_Margin', aggfunc='mean', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='coolwarm', center=0)
    plt.xlabel('Predicted Class')
    plt.ylabel('Ground Truth Class')
    plt.title('Prediction Probability Margin by Confusion')
    plt.tight_layout()
    plt.savefig(plot_dir / '06_confusion_margin_matrix.png', dpi=200)
    plt.close()


def plot_pairwise_summary_analysis(summary_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if summary_df.empty:
        return

    df = summary_df.copy()
    df['Pair'] = df['Class_A'].astype(str) + ' ↔ ' + df['Class_B'].astype(str)

    top = df.sort_values('A_to_B_Percent_of_A_FN', ascending=False).head(21).iloc[::-1]
    plt.figure(figsize=(14, 10))
    plt.barh(top['Pair'], top['A_to_B_Percent_of_A_FN'], label='A → B')
    plt.barh(top['Pair'], top['B_to_A_Percent_of_B_FN'], left=top['A_to_B_Percent_of_A_FN'], label='B → A')
    plt.xlabel('Percent of FN (%)')
    plt.ylabel('Class Pair')
    plt.title('Bidirectional Confusion Contribution to FN')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '07_pairwise_fn_contribution.png', dpi=200)
    plt.close()

    top = df.sort_values('Binary_Pair_Accuracy', ascending=True).iloc[::-1]
    plt.figure(figsize=(14, 10))
    plt.barh(top['Pair'], top['Binary_Pair_Accuracy'] * 100)
    plt.xlabel('Binary Pair Accuracy (%)')
    plt.ylabel('Class Pair')
    plt.xlim(0, 100)
    plt.title('Class-Pair Binary Accuracy')
    plt.tight_layout()
    plt.savefig(plot_dir / '08_pairwise_binary_accuracy.png', dpi=200)
    plt.close()

    plt.figure(figsize=(12, 9))
    matrix = np.full((len(VALID_CLASSES), len(VALID_CLASSES)), np.nan, dtype=np.float64)
    for _, row in df.iterrows():
        a = VALID_CLASSES.index(int(row['Class_A_ID']))
        b = VALID_CLASSES.index(int(row['Class_B_ID']))
        matrix[a, b] = float(row['Binary_Pair_Accuracy'])
        matrix[b, a] = float(row['Binary_Pair_Accuracy'])
    labels = [CLASS_NAMES[c] for c in VALID_CLASSES]
    sns.heatmap(matrix * 100, annot=True, fmt='.2f', cmap='YlOrRd', vmin=0, vmax=100, xticklabels=labels, yticklabels=labels)
    plt.xlabel('Class')
    plt.ylabel('Class')
    plt.title('Binary Pair Accuracy Matrix (%)')
    plt.tight_layout()
    plt.savefig(plot_dir / '09_binary_pair_accuracy_matrix.png', dpi=200)
    plt.close()

    x = np.arange(len(df))
    width = 0.36
    ordered = df.sort_values('A_to_B', ascending=False)
    plt.figure(figsize=(16, 9))
    plt.bar(x - width / 2, ordered['A_to_B'], width, label='A → B')
    plt.bar(x + width / 2, ordered['B_to_A'], width, label='B → A')
    plt.xticks(x, ordered['Pair'], rotation=60, ha='right')
    plt.ylabel('Pixels')
    plt.title('Bidirectional Confusion Counts for All Class Pairs')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '10_all_pairwise_confusion_counts.png', dpi=200)
    plt.close()


def plot_class_decision_analysis(decision_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if decision_df.empty:
        return

    rows = []
    for _, row in decision_df.iterrows():
        for rank in range(1, 4):
            name = row.get(f'Top{rank}_Confused_With', '')
            count = row.get(f'Top{rank}_Pixels', 0)
            if name:
                rows.append({'Class': row['Class'], 'Rank': f'Top{rank}', 'Confused_With': name, 'Pixels': count, 'Percent_of_FN': row.get(f'Top{rank}_Percent_of_FN', 0)})
    long_df = pd.DataFrame(rows)

    if not long_df.empty:
        pivot = long_df.pivot_table(index='Class', columns='Confused_With', values='Pixels', aggfunc='sum', fill_value=0)
        plt.figure(figsize=(14, 8))
        pivot.plot(kind='bar', stacked=True, ax=plt.gca())
        plt.xlabel('Ground Truth Class')
        plt.ylabel('Pixels')
        plt.title('Top-3 Confused Classes by Ground Truth')
        plt.xticks(rotation=30)
        plt.legend(title='Predicted Class', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / '11_top3_confusion_by_class.png', dpi=200)
        plt.close()

        pivot = long_df.pivot_table(index='Class', columns='Confused_With', values='Percent_of_FN', aggfunc='sum', fill_value=0)
        plt.figure(figsize=(14, 8))
        pivot.plot(kind='bar', stacked=True, ax=plt.gca())
        plt.xlabel('Ground Truth Class')
        plt.ylabel('Percent of FN (%)')
        plt.title('Top-3 Confusions as Percent of FN')
        plt.xticks(rotation=30)
        plt.legend(title='Predicted Class', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(plot_dir / '12_top3_confusion_fn_percent.png', dpi=200)
        plt.close()


def plot_probability_confusion_analysis(probability_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if probability_df.empty:
        return

    df = probability_df[probability_df['GT_Class'] != probability_df['Pred_Class']].copy()
    if df.empty:
        return

    df['Direction'] = df['GT_Class'].astype(str) + ' → ' + df['Pred_Class'].astype(str)

    for column, filename, title, xlabel, cmap in [
        ('Mean_GT_Probability', '13_error_gt_probability.png', 'GT Probability on Wrong Predictions', 'Mean GT Probability', 'Blues'),
        ('Mean_Pred_Probability', '14_error_pred_probability.png', 'Predicted-Class Probability on Wrong Predictions', 'Mean Predicted Probability', 'Oranges'),
        ('Mean_Pred_GT_Margin', '15_error_probability_margin.png', 'Predicted vs GT Probability Margin', 'Mean Predicted - GT Probability', 'coolwarm')
    ]:
        top = df.sort_values(column, ascending=False).head(42).iloc[::-1]
        plt.figure(figsize=(14, 12))
        plt.barh(top['Direction'], top[column])
        plt.xlabel(xlabel)
        plt.ylabel('Confusion Direction')
        if column != 'Mean_Pred_GT_Margin':
            plt.xlim(0, 1)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(plot_dir / filename, dpi=200)
        plt.close()

    plt.figure(figsize=(12, 9))
    pivot = df.pivot_table(index='GT_Class', columns='Pred_Class', values='Mean_GT_Probability', aggfunc='mean', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='Blues', vmin=0, vmax=1)
    plt.xlabel('Predicted Class')
    plt.ylabel('Ground Truth Class')
    plt.title('Mean GT Probability for Confused Pixels')
    plt.tight_layout()
    plt.savefig(plot_dir / '16_gt_probability_matrix.png', dpi=200)
    plt.close()

    plt.figure(figsize=(12, 9))
    pivot = df.pivot_table(index='GT_Class', columns='Pred_Class', values='Mean_Pred_Probability', aggfunc='mean', fill_value=0)
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='Oranges', vmin=0, vmax=1)
    plt.xlabel('Predicted Class')
    plt.ylabel('Ground Truth Class')
    plt.title('Mean Predicted Probability for Confused Pixels')
    plt.tight_layout()
    plt.savefig(plot_dir / '17_pred_probability_matrix.png', dpi=200)
    plt.close()


def plot_threshold_analysis(threshold_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if threshold_df.empty:
        return

    df = threshold_df.copy()
    x = np.arange(len(df))
    width = 0.35

    plt.figure(figsize=(13, 8))
    plt.bar(x - width / 2, df['original_IoU'] * 100, width, label='Original IoU')
    plt.bar(x + width / 2, df['best_IoU'] * 100, width, label='Best Threshold IoU')
    plt.xticks(x, df['class_name'], rotation=30)
    plt.ylabel('IoU (%)')
    plt.ylim(0, 100)
    plt.title('Confidence Threshold Potential by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '18_threshold_iou_comparison.png', dpi=200)
    plt.close()

    plt.figure(figsize=(13, 8))
    plt.bar(x, df['best_threshold'] * 100)
    plt.xticks(x, df['class_name'], rotation=30)
    plt.ylabel('Best Threshold (%)')
    plt.ylim(0, 100)
    plt.title('Best Confidence Threshold by Class')
    plt.tight_layout()
    plt.savefig(plot_dir / '19_best_confidence_threshold.png', dpi=200)
    plt.close()

    plt.figure(figsize=(13, 8))
    plt.bar(x, df['delta_IoU'] * 100)
    plt.xticks(x, df['class_name'], rotation=30)
    plt.ylabel('IoU Improvement (percentage points)')
    plt.title('Potential IoU Gain from Confidence Thresholding')
    plt.tight_layout()
    plt.savefig(plot_dir / '20_threshold_iou_gain.png', dpi=200)
    plt.close()


def plot_topk_analysis(topk_df, output_dir):
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    if topk_df.empty:
        return

    x = np.arange(len(topk_df))
    width = 0.25
    plt.figure(figsize=(13, 8))
    plt.bar(x - width, topk_df['GT_Top1_percent'], width, label='GT is Top1')
    plt.bar(x, topk_df['GT_Top2_percent'], width, label='GT is Top2')
    plt.bar(x + width, topk_df['GT_Top3_percent'], width, label='GT is Top3')
    plt.xticks(x, topk_df['class_name'], rotation=30)
    plt.ylabel('Percent (%)')
    plt.ylim(0, 100)
    plt.title('GT Rank Distribution by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '21_gt_topk_rank_distribution.png', dpi=200)
    plt.close()

    plt.figure(figsize=(13, 8))
    plt.bar(x - width, topk_df['Top1_conf_mean'], width, label='Top1')
    plt.bar(x, topk_df['Top2_conf_mean'], width, label='Top2')
    plt.bar(x + width, topk_df['Top3_conf_mean'], width, label='Top3')
    plt.xticks(x, topk_df['class_name'], rotation=30)
    plt.ylabel('Probability')
    plt.ylim(0, 1)
    plt.title('Top1 / Top2 / Top3 Confidence by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '22_topk_confidence_by_class.png', dpi=200)
    plt.close()

    plt.figure(figsize=(13, 8))
    plt.bar(x - width, topk_df['Top1_Top2_margin_mean'], width, label='Top1-Top2')
    plt.bar(x, topk_df['Top2_Top3_margin_mean'], width, label='Top2-Top3')
    plt.bar(x + width, topk_df['Top1_Top3_margin_mean'], width, label='Top1-Top3')
    plt.xticks(x, topk_df['class_name'], rotation=30)
    plt.ylabel('Probability Margin')
    plt.title('Top-K Probability Margins by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / '23_topk_probability_margins.png', dpi=200)
    plt.close()


def plot_class_detail_analysis(output_dir):
    detail_dir = output_dir / 'class_tp_fp_fn'
    plot_dir = output_dir / 'analysis_plots'
    ensure_dir(plot_dir)
    for cls in VALID_CLASSES:
        path = detail_dir / f'{cls}_{CLASS_NAMES[cls]}.csv'
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue

        fn = df[df['Type'] == 'FN'].copy().sort_values('Pixels', ascending=False)
        fp = df[df['Type'] == 'FP'].copy().sort_values('Pixels', ascending=False)
        if not fn.empty:
            fn = fn.head(10).iloc[::-1]
            plt.figure(figsize=(11, 7))
            plt.barh(fn['Related_Class'], fn['Pixels'])
            plt.xlabel('Pixels')
            plt.ylabel('Predicted Class')
            plt.title(f'{CLASS_NAMES[cls]} FN Breakdown')
            plt.tight_layout()
            plt.savefig(plot_dir / f'24_{cls}_{CLASS_NAMES[cls]}_fn_breakdown.png', dpi=200)
            plt.close()
        if not fp.empty:
            fp = fp.head(10).iloc[::-1]
            plt.figure(figsize=(11, 7))
            plt.barh(fp['Related_Class'], fp['Pixels'])
            plt.xlabel('Pixels')
            plt.ylabel('Ground Truth Class')
            plt.title(f'{CLASS_NAMES[cls]} FP Breakdown')
            plt.tight_layout()
            plt.savefig(plot_dir / f'25_{cls}_{CLASS_NAMES[cls]}_fp_breakdown.png', dpi=200)
            plt.close()


def plot_all_analysis_results(output_dir, pairwise_df, pairwise_summary_df, decision_df, probability_df, threshold_df, topk_df):
    plot_pair_analysis_overview(pairwise_df, output_dir)
    plot_pairwise_summary_analysis(pairwise_summary_df, output_dir)
    plot_class_decision_analysis(decision_df, output_dir)
    plot_probability_confusion_analysis(probability_df, output_dir)
    plot_threshold_analysis(threshold_df, output_dir)
    plot_topk_analysis(topk_df, output_dir)
    plot_class_detail_analysis(output_dir)

def main():
    ensure_dir(OUTPUT_DIR)

    output_dir = Path(OUTPUT_DIR)

    print('=' * 80)
    print('UperNet-Swin-L UVDD Test-2 Prediction Analysis')
    print('=' * 80)
    print(f'Config: {CONFIG_PATH}')
    print(f'Checkpoint: {CHECKPOINT_PATH}')
    print(f'Output: {OUTPUT_DIR}')
    print(f'Valid classes: {VALID_CLASSES}')
    print('Split: test-2')
    print('Domain: uvdd')
    print(f'JSON: {JSON_PATH}')
    print(f'Mask dir: {MASK_DIR}')
    print('EMA: enabled')
    print('Ignore class 0: excluded')
    print('Streaming statistics: enabled')
    print('Pairwise analysis: enabled')
    print('Top-K analysis: enabled')
    print('Confidence analysis: enabled')
    print('=' * 80)

    cfg = Config.fromfile(CONFIG_PATH)
    cfg.work_dir = OUTPUT_DIR
    cfg.launcher = 'none'

    register_all_modules()

    model = init_model(cfg, checkpoint=None, device=DEVICE)
    model = load_checkpoint(model, CHECKPOINT_PATH, USE_EMA)
    model.eval()

    cfg.val_dataloader.dataset = dict(type='Test2UAVDataset', json_path=JSON_PATH, mask_dir=MASK_DIR, domain_filter='uvdd', data_root='.', data_prefix=dict(img_path='.', seg_map_path='.'), pipeline=cfg.val_pipeline)

    runner = Runner.from_cfg(cfg)
    dataloader = runner.val_dataloader

    print('=' * 80)
    print('Validation samples')
    print('=' * 80)

    confusion = np.zeros((len(VALID_CLASSES), len(VALID_CLASSES)), dtype=np.int64)
    stats = create_streaming_stats()

    total_pixels = 0
    valid_pixels = 0
    image_count = 0

    for data_batch in tqdm(dataloader, desc='Inference'):
        logits = get_logits(model, data_batch)

        probabilities = torch.softmax(logits, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

        for i in range(prediction.shape[0]):
            image_count += 1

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

    pairwise_df, pairwise_summary_df = compute_pairwise_analysis(stats, output_dir)
    decision_df = compute_class_decision_summary(stats, output_dir)

    compute_class_tp_fp_fn_detail(stats, confusion, output_dir)

    save_pairwise_matrix(stats, output_dir)
    probability_df = save_probability_matrix(stats, output_dir)

    miou = metrics_df['IoU'].mean()
    mean_precision = metrics_df['Precision'].mean()
    mean_recall = metrics_df['Recall'].mean()

    print()
    print('=' * 80)
    print('Overall Result')
    print('=' * 80)

    print(f'Images:        {image_count:,}')
    print(f'Total pixels:  {total_pixels:,}')
    print(f'Valid pixels:  {valid_pixels:,}')
    print(f'Ignored pixels:{total_pixels - valid_pixels:,}')
    print()
    print(f'mIoU:          {miou * 100:.6f}%')
    print(f'mPrecision:    {mean_precision * 100:.6f}%')
    print(f'mRecall:       {mean_recall * 100:.6f}%')
    print()
    print(metrics_df.to_string(index=False, float_format=lambda x: f'{x:.6f}'))

    print_top_confusions(error_df)
    print_top_pairwise(pairwise_summary_df)

    metrics_df.to_csv(output_dir / 'class_metrics.csv', index=False)
    confidence_df.to_csv(output_dir / 'confidence_by_class.csv', index=False)
    error_df.to_csv(output_dir / 'error_pairs.csv', index=False)

    np.save(output_dir / 'confusion_matrix.npy', confusion)

    summary = {
        'num_images': int(image_count),
        'num_classes_evaluated': len(VALID_CLASSES),
        'valid_classes': VALID_CLASSES,
        'excluded_classes': [IGNORE_INDEX, VEHICLE_CLASS],
        'total_pixels': int(total_pixels),
        'valid_pixels': int(valid_pixels),
        'ignored_pixels': int(total_pixels - valid_pixels),
        'mIoU': float(miou),
        'mPrecision': float(mean_precision),
        'mRecall': float(mean_recall),
        'background_to_foreground_errors': int(stats['bg_to_fg']),
        'foreground_to_background_errors': int(stats['fg_to_bg'])
    }

    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    save_summary_txt(
        output_dir,
        metrics_df,
        confidence_df,
        error_df,
        pairwise_summary_df,
        total_pixels,
        valid_pixels
    )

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
    plot_all_analysis_results(output_dir, pairwise_df, pairwise_summary_df, decision_df, probability_df, threshold_df, topk_df)

    print()
    print('=' * 80)
    print('Saved')
    print('=' * 80)

    print(f'Output directory: {OUTPUT_DIR}')
    print()
    print('Main results:')
    print('  class_metrics.csv')
    print('  confidence_by_class.csv')
    print('  error_pairs.csv')
    print('  pair_analysis.csv')
    print('  pair_analysis_summary.csv')
    print('  pairwise_analysis.csv')
    print('  pairwise_summary.csv')
    print('  pairwise_confusion_matrix.csv')
    print('  probability_by_confusion.csv')
    print('  class_decision_summary.csv')
    print('  confidence_threshold_analysis.csv')
    print('  topk_confidence_statistics.csv')
    print('  analysis_summary.txt')
    print('  summary.json')
    print('  confusion_matrix.npy')
    print()
    print('Directories:')
    print('  pairwise/')
    print('  class_tp_fp_fn/')
    print('  confidence_by_class/')
    print('  tp_fp_fn_by_class/')
    print()
    print('Figures:')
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
    print('  analysis_plots/')
    print('    01_all_directional_confusions.png')
    print('    02_directional_confusions_percent_gt.png')
    print('    03_directional_confusion_confidence.png')
    print('    04_directional_error_matrix.png')
    print('    05_confusion_confidence_matrix.png')
    print('    06_confusion_margin_matrix.png')
    print('    07_pairwise_fn_contribution.png')
    print('    08_pairwise_binary_accuracy.png')
    print('    09_binary_pair_accuracy_matrix.png')
    print('    10_all_pairwise_confusion_counts.png')
    print('    11_top3_confusion_by_class.png')
    print('    12_top3_confusion_fn_percent.png')
    print('    13_error_gt_probability.png')
    print('    14_error_pred_probability.png')
    print('    15_error_probability_margin.png')
    print('    16_gt_probability_matrix.png')
    print('    17_pred_probability_matrix.png')
    print('    18_threshold_iou_comparison.png')
    print('    19_best_confidence_threshold.png')
    print('    20_threshold_iou_gain.png')
    print('    21_gt_topk_rank_distribution.png')
    print('    22_topk_confidence_by_class.png')
    print('    23_topk_probability_margins.png')
    print('    24/25_*_fn_breakdown.png')
    print('=' * 80)


if __name__ == '__main__':
    main()
