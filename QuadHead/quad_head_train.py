#!/usr/bin/env python3
"""
Quad Head 分割训练入口（4 Independent Backbones）
用法：
    python quad_head_train.py --config quad_head_config.py --work-dir work_dirs/quad
"""

import os
import json
import argparse
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.model import BaseModel
from mmengine.hooks import Hook
from mmengine.registry import MODELS, HOOKS
from mmengine.evaluator import BaseMetric

from mmseg.registry import DATASETS, METRICS
from mmseg.datasets import BaseSegDataset
from mmseg.utils import register_all_modules
from mmseg.models.decode_heads import SegformerHead

try:
    from mmseg.structures import SegDataSample
    from mmengine.structures import PixelData
except ImportError:
    from mmengine.structures import SegDataSample, PixelData


# ========== 全局配置 ==========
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


# ========== 1. Dataset ==========
@DATASETS.register_module()
class UAVDatasetWithDomain(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, json_path=None, split='train', **kwargs):
        self.json_path = json_path
        self.split = split
        self.reduce_zero_label = kwargs.get('reduce_zero_label', False)
        super().__init__(
            img_suffix='.png',
            seg_map_suffix='.png',
            reduce_zero_label=False,
            **kwargs
        )

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        data_list = []
        for s in data.get('samples', []):
            if s.get('split') != self.split:
                continue
            data_list.append(dict(
                img_path=s['img_path'],
                seg_map_path=s['mask_path'],
                domain=s['domain'],
                domain_name=s['domain_name'],
            ))
        print(f"[UAVDatasetWithDomain] split='{self.split}' | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = self.reduce_zero_label
        return self.pipeline(data_info)


# ========== 2. Metric ==========
@METRICS.register_module()
class OracleIoUMetric(BaseMetric):
    default_prefix = 'oracle'

    def __init__(self, ignore_index=0, num_classes=NUM_CLASSES, 
                 class_names=None, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = ignore_index
        self.num_classes = num_classes
        self.class_names = class_names or CLASS_NAMES

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            if isinstance(ds, dict):
                pred = ds['pred_sem_seg']
                if not isinstance(pred, torch.Tensor):
                    pred = pred.data if hasattr(pred, 'data') else pred['data']
                pred = pred.squeeze().cpu().numpy()
                gt = ds['gt_sem_seg']
                if not isinstance(gt, torch.Tensor):
                    gt = gt.data if hasattr(gt, 'data') else gt['data']
                gt = gt.squeeze().cpu().numpy()
                domain = ds.get('domain', 0)
            else:
                pred = ds.pred_sem_seg.data.squeeze().cpu().numpy()
                gt = ds.gt_sem_seg.data.squeeze().cpu().numpy()
                domain = ds.metainfo.get('domain', 0)
            self.results.append(dict(pred=pred, gt=gt, domain=domain))

    def _compute_iou(self, results):
        if not results:
            return dict(mIoU=0.0, aAcc=0.0, classwise={})

        preds = np.concatenate([r['pred'].flatten() for r in results])
        gts = np.concatenate([r['gt'].flatten() for r in results])

        mask = gts != self.ignore_index
        preds = preds[mask]
        gts = gts[mask]

        if len(gts) == 0:
            return dict(mIoU=0.0, aAcc=0.0, classwise={})

        cm = np.bincount(
            self.num_classes * gts + preds,
            minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

        intersect = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersect
        iou = intersect / (union + 1e-10)

        gt_counts = cm.sum(axis=1)
        pred_counts = cm.sum(axis=0)
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            if gt_counts[c] == 0:
                iou[c] = 1.0 if pred_counts[c] == 0 else 0.0

        valid_mask = np.arange(self.num_classes) != self.ignore_index
        valid_iou = iou[valid_mask]

        # 收集每个类别的 IoU
        classwise = {}
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            classwise[self.class_names[c]] = float(iou[c])

        return dict(
            mIoU=float(valid_iou.mean()),
            aAcc=float((preds == gts).mean()),
            classwise=classwise,
        )

    def compute_metrics(self, results):
        overall = self._compute_iou(results)
        uvdd = self._compute_iou([r for r in results if r['domain'] == 0])
        loveda = self._compute_iou([r for r in results if r['domain'] == 1])

        metrics = {}
        for k, v in overall.items():
            if k == 'classwise':
                for cls_name, iou_val in v.items():
                    metrics[f'overall_{cls_name}_IoU'] = round(iou_val, 4)
            else:
                metrics[f'overall_{k}'] = v

        for k, v in uvdd.items():
            if k == 'classwise':
                for cls_name, iou_val in v.items():
                    metrics[f'uvdd_{cls_name}_IoU'] = round(iou_val, 4)
            else:
                metrics[f'uvdd_{k}'] = v

        for k, v in loveda.items():
            if k == 'classwise':
                for cls_name, iou_val in v.items():
                    metrics[f'loveda_{cls_name}_IoU'] = round(iou_val, 4)
            else:
                metrics[f'loveda_{k}'] = v

        # 打印类别明细表
        print('\n' + '='*70)
        print('  Class-wise IoU (%)')
        print('='*70)
        print(f'  {"Class":<15} {"Overall":>10} {"UVDD":>10} {"LoveDA":>10}')
        print('-'*70)
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            name = self.class_names[c]
            o = overall['classwise'].get(name, 0.0) * 100
            u = uvdd['classwise'].get(name, 0.0) * 100
            l = loveda['classwise'].get(name, 0.0) * 100
            print(f'  {name:<15} {o:>10.2f} {u:>10.2f} {l:>10.2f}')
        print('='*70)
        print(f'  {"mIoU":<15} {overall["mIoU"]*100:>10.2f} {uvdd["mIoU"]*100:>10.2f} {loveda["mIoU"]*100:>10.2f}')
        print(f'  {"aAcc":<15} {overall["aAcc"]*100:>10.2f} {uvdd["aAcc"]*100:>10.2f} {loveda["aAcc"]*100:>10.2f}')
        print('='*70 + '\n')

        return metrics


# ========== 3. Loss ==========
@MODELS.register_module()
class SafeFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, class_weight=None, loss_weight=1.0, ignore_index=0, **kwargs):
        super().__init__()
        self.gamma = gamma
        self.loss_weight = loss_weight
        self.loss_name = 'loss_safe_focal'
        self.ignore_index = ignore_index

        if class_weight is not None:
            self.register_buffer('class_weight', torch.tensor(class_weight))
        else:
            self.class_weight = None

    def forward(self, pred, target, **kwargs):
        N, C = pred.shape[:2]
        logp = F.log_softmax(pred, dim=1)
        logp = logp.permute(0, 2, 3, 1).reshape(-1, C)
        target = target.reshape(-1).long()

        if self.ignore_index is not None:
            valid_mask = target != self.ignore_index
            if not valid_mask.any():
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
            logp = logp[valid_mask]
            target = target[valid_mask]

        ce = -logp[range(len(target)), target]
        pt = torch.exp(-ce)
        focal_weight = (1 - pt) ** self.gamma

        if self.class_weight is not None:
            loss = self.class_weight[target] * focal_weight * ce
        else:
            loss = focal_weight * ce

        return self.loss_weight * loss.mean()


# ========== 4. Domain Head ==========
@MODELS.register_module()
class DomainClsHead(nn.Module):
    def __init__(self, in_channels=512, num_domains=2, dropout_ratio=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.num_domains = num_domains
        self.dropout = nn.Dropout(dropout_ratio) if dropout_ratio > 0 else None
        self.fc = nn.Linear(in_channels, num_domains)

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[-1]
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.fc(x)


# ========== 5. QuadModel ==========
@MODELS.register_module()
class QuadModel(BaseModel):
    def __init__(self,
                 backbone_direct, backbone_uvdd, backbone_loveda, backbone_domain,
                 head_direct, head_uvdd, head_loveda, head_domain,
                 data_preprocessor=None, init_cfg=None,
                 train_cfg=None, test_cfg=None, eval_mode='direct',
                 domain_loss_weight=0.1):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone_direct = MODELS.build(backbone_direct)
        self.backbone_uvdd   = MODELS.build(backbone_uvdd)
        self.backbone_loveda = MODELS.build(backbone_loveda)
        self.backbone_domain = MODELS.build(backbone_domain)
        self.head_direct = MODELS.build(head_direct)
        self.head_uvdd   = MODELS.build(head_uvdd)
        self.head_loveda = MODELS.build(head_loveda)
        self.head_domain   = MODELS.build(head_domain)
        self.train_cfg = train_cfg if train_cfg is not None else {}
        self.test_cfg  = test_cfg if test_cfg is not None else {}
        self.eval_mode = eval_mode
        self.domain_loss_weight = domain_loss_weight

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self.backbone_direct(inputs)
        else:
            raise ValueError(f"Invalid mode {mode}")

    def loss(self, inputs, data_samples):
        losses = {}
        B = inputs.shape[0]

        f_direct = self.backbone_direct(inputs)
        direct_losses = self.head_direct.loss(f_direct, data_samples, self.train_cfg)
        for k, v in direct_losses.items():
            losses[f'direct_{k}'] = v

        f_domain = self.backbone_domain(inputs)
        domain_logits = self.head_domain(f_domain)
        domain_targets = torch.tensor(
            [ds.metainfo.get('domain', 0) for ds in data_samples],
            dtype=torch.long, device=domain_logits.device
        )
        losses['domain_loss'] = F.cross_entropy(domain_logits, domain_targets) * self.domain_loss_weight

        domains = [ds.metainfo.get('domain', 0) for ds in data_samples]
        uvdd_indices  = [i for i, d in enumerate(domains) if d == 0]
        loveda_indices = [i for i, d in enumerate(domains) if d == 1]

        if uvdd_indices:
            uvdd_inputs = inputs[uvdd_indices]
            uvdd_samples = [data_samples[i] for i in uvdd_indices]
            f_uvdd = self.backbone_uvdd(uvdd_inputs)
            uvdd_losses = self.head_uvdd.loss(f_uvdd, uvdd_samples, self.train_cfg)
            for k, v in uvdd_losses.items():
                losses[f'uvdd_{k}'] = v

        if loveda_indices:
            loveda_inputs = inputs[loveda_indices]
            loveda_samples = [data_samples[i] for i in loveda_indices]
            f_loveda = self.backbone_loveda(loveda_inputs)
            loveda_losses = self.head_loveda.loss(f_loveda, loveda_samples, self.train_cfg)
            for k, v in loveda_losses.items():
                losses[f'loveda_{k}'] = v

        total = sum(v for v in losses.values() if isinstance(v, torch.Tensor))
        losses['loss'] = total
        return losses

    def predict(self, inputs, data_samples):
        batch_img_metas = [
            ds['metainfo'] if isinstance(ds, dict) else ds.metainfo
            for ds in data_samples
        ]
        domains = [
            ds.get('domain', 0) if isinstance(ds, dict) else ds.metainfo.get('domain', 0)
            for ds in data_samples
        ]

        def _wrap(preds, src_samples, src_domains):
            results = []
            for i, pred in enumerate(preds):
                item = {}
                
                # pred 可能是 Tensor / SegDataSample / dict
                if isinstance(pred, dict):
                    item['pred_sem_seg'] = pred.get('pred_sem_seg', pred.get('sem_seg'))
                elif isinstance(pred, torch.Tensor):
                    if pred.ndim == 3:
                        pred = pred.argmax(dim=0)
                    item['pred_sem_seg'] = pred.unsqueeze(0).long()
                elif isinstance(pred, SegDataSample):
                    item['pred_sem_seg'] = pred.pred_sem_seg.data
                else:
                    raise TypeError(f"Unexpected pred type: {type(pred)}")
                
                src = src_samples[i]
                if isinstance(src, dict):
                    if 'gt_sem_seg' in src and src['gt_sem_seg'] is not None:
                        item['gt_sem_seg'] = src['gt_sem_seg']
                else:
                    if hasattr(src, 'gt_sem_seg') and src.gt_sem_seg is not None:
                        item['gt_sem_seg'] = {'data': src.gt_sem_seg.data}
                
                item['domain'] = src_domains[i]
                results.append(item)
            return results

        if self.eval_mode == 'direct':
            f = self.backbone_direct(inputs)
            preds = self.head_direct.predict(f, batch_img_metas, self.test_cfg)
            return _wrap(preds, data_samples, domains)

        elif self.eval_mode == 'oracle':
            uvdd_idx = [i for i, d in enumerate(domains) if d == 0]
            loveda_idx = [i for i, d in enumerate(domains) if d == 1]
            final = [None] * len(data_samples)

            if uvdd_idx:
                uvdd_inputs = inputs[uvdd_idx]
                uvdd_metas = [batch_img_metas[i] for i in uvdd_idx]
                f_uvdd = self.backbone_uvdd(uvdd_inputs)
                preds_uvdd = self.head_uvdd.predict(f_uvdd, uvdd_metas, self.test_cfg)
                for idx, ds in zip(uvdd_idx, _wrap(preds_uvdd, [data_samples[i] for i in uvdd_idx], [0]*len(uvdd_idx))):
                    final[idx] = ds

            if loveda_idx:
                loveda_inputs = inputs[loveda_idx]
                loveda_metas = [batch_img_metas[i] for i in loveda_idx]
                f_loveda = self.backbone_loveda(loveda_inputs)
                preds_loveda = self.head_loveda.predict(f_loveda, loveda_metas, self.test_cfg)
                for idx, ds in zip(loveda_idx, _wrap(preds_loveda, [data_samples[i] for i in loveda_idx], [1]*len(loveda_idx))):
                    final[idx] = ds

            return final

        else:
            raise ValueError(f"Unknown eval_mode: {self.eval_mode}")


# ========== 6. Hook ==========
@HOOKS.register_module()
class MetricsRecorderHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, json_path, keep_line, stop_miou):
        self.json_path = json_path
        self.keep_line = keep_line
        self.stop_miou = stop_miou
        self.history = {"Epochs": {}}
        self._epoch_losses = []
        self._json_path_final = None

    def before_run(self, runner):
        if not os.path.isabs(self.json_path):
            self._json_path_final = os.path.join(runner.work_dir, self.json_path)
        else:
            self._json_path_final = self.json_path
        os.makedirs(os.path.dirname(self._json_path_final) or '.', exist_ok=True)

        if os.path.exists(self._json_path_final):
            try:
                with open(self._json_path_final, 'r', encoding='utf-8') as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and "Epochs" in loaded:
                    self.history = loaded
            except Exception:
                pass

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if isinstance(outputs, dict) and 'loss' in outputs:
            loss = outputs['loss']
            if isinstance(loss, torch.Tensor):
                loss = loss.item()
            self._epoch_losses.append(float(loss))

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        key = str(epoch)
        if key not in self.history["Epochs"]:
            self.history["Epochs"][key] = {}
        if self._epoch_losses:
            avg = sum(self._epoch_losses) / len(self._epoch_losses)
            self.history["Epochs"][key]['loss'] = round(avg, 2)
            self._epoch_losses = []
        self._save()

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            metrics = runner.message_hub.get_info('metrics') or {}

        miou = metrics.get('mIoU', 0.0) or metrics.get('oracle/overall_mIoU', 0.0)
        epoch = runner.epoch
        key = str(epoch)

        if key not in self.history["Epochs"]:
            self.history["Epochs"][key] = {}

        for k in ['mIoU', 'mAcc', 'aAcc', 'oracle/overall_mIoU', 'oracle/overall_aAcc',
                  'oracle/uvdd_mIoU', 'oracle/loveda_mIoU']:
            if k in metrics:
                val = metrics[k]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                store_key = k.split('/')[-1].lower()
                self.history["Epochs"][key][store_key] = round(float(val), 2)

        self._save()

        ckpt_path = os.path.join(runner.work_dir, f'epoch_{epoch}.pth')
        if miou < self.keep_line:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)
                runner.logger.info(f'[Checkpoint] mIoU={miou:.2f}% < {self.keep_line}%, deleted {ckpt_path}')
        else:
            runner.logger.info(f'[Checkpoint] mIoU={miou:.2f}% >= {self.keep_line}%, keeping {ckpt_path}')

        if float(miou) >= self.stop_miou:
            runner.logger.info(f'[EarlyStop] mIoU={miou:.4f}% >= {self.stop_miou:.4f}%, stopping training.')
            runner.train_loop._max_epochs = runner.epoch

    def _save(self):
        with open(self._json_path_final, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)


# ========== 7. 工具函数（带缓存） ==========
def _get_cache_path(json_path):
    """根据 domain_labels.json 路径生成缓存文件路径。"""
    base = os.path.splitext(json_path)[0]
    return base + '_cache.json'


def _load_cache(json_path):
    """尝试加载缓存。"""
    cache_path = _get_cache_path(json_path)
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        print(f"[Cache] Loaded from {cache_path}")
        return cache
    except Exception:
        return None


def _save_cache(json_path, cache):
    """保存缓存。"""
    cache_path = _get_cache_path(json_path)
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=4, ensure_ascii=False)
    print(f"[Cache] Saved to {cache_path}")


def _compute_domain_class_weight(samples, domain_name):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for s in tqdm(samples, desc=f'Computing weights for {domain_name}'):
        mask = np.array(Image.open(s['mask_path']))
        values, nums = np.unique(mask, return_counts=True)
        for v, n in zip(values, nums):
            if 0 <= v < NUM_CLASSES:
                counts[v] += n

    freq = counts / (counts.sum() + 1e-10)
    non_ignore_mask = np.arange(NUM_CLASSES) != 0
    non_ignore_freq = freq[non_ignore_mask]
    non_ignore_sum = non_ignore_freq.sum()

    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(1, NUM_CLASSES):
        if freq[c] > 0:
            weights[c] = non_ignore_sum / freq[c] / (NUM_CLASSES - 1)
        else:
            weights[c] = 0.0

    print(f'\n[{domain_name}] Class weights ({len(samples)} samples):')
    for c in range(NUM_CLASSES):
        status = "(MISSING)" if counts[c] == 0 and c != 0 else ""
        print(f'  {c}: {CLASS_NAMES[c]:<12} {freq[c]*100:6.2f}% -> {weights[c]:.4f} {status}')
    return [round(float(x), 4) for x in weights], counts.tolist()


def compute_all_class_weights(json_path, split='test', do_check=True, force_recompute=False):
    """
    计算/加载 class weights 和 mask check。

    Args:
        json_path: domain_labels.json 路径
        split: 数据 split
        do_check: 是否执行 mask 检查（首次建议 True，后续可 False）
        force_recompute: 是否强制重新计算（忽略缓存）
    """
    # 尝试加载缓存
    if not force_recompute:
        cache = _load_cache(json_path)
        if cache is not None:
            cw = cache.get('class_weights', {})
            if 'direct' in cw and 'uvdd' in cw and 'loveda' in cw:
                print(f"[Cache] Using cached class weights (skip recomputation)")
                if do_check and cache.get('check_passed'):
                    print(f"[Cache] Mask check previously passed")
                return cw

    # 没有缓存或强制重算：读取 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = [s for s in data.get('samples', []) if s.get('split') == split]
    uvdd_samples = [s for s in samples if s.get('domain') == 0]
    loveda_samples = [s for s in samples if s.get('domain') == 1]

    print(f"\n=== Class Weight Computation (split='{split}') ===")
    print(f"Total: {len(samples)} | UVDD: {len(uvdd_samples)} | LoveDA: {len(loveda_samples)}")

    # Mask check（可选）
    check_passed = False
    if do_check:
        check_passed = _check_mask_dataset_core(samples)

    # 计算权重
    direct_weight, direct_counts = _compute_domain_class_weight(samples, "DIRECT(ALL)")
    uvdd_weight, uvdd_counts = _compute_domain_class_weight(uvdd_samples, "UVDD")
    loveda_weight, loveda_counts = _compute_domain_class_weight(loveda_samples, "LoveDA")

    weights = dict(direct=direct_weight, uvdd=uvdd_weight, loveda=loveda_weight)

    # 保存缓存
    cache = {
        "json_path": json_path,
        "split": split,
        "check_passed": check_passed,
        "class_weights": weights,
        "stats": {
            "direct": {"total": len(samples), "class_counts": direct_counts},
            "uvdd": {"total": len(uvdd_samples), "class_counts": uvdd_counts},
            "loveda": {"total": len(loveda_samples), "class_counts": loveda_counts},
        }
    }
    _save_cache(json_path, cache)
    return weights


def _check_mask_dataset_core(samples):
    """核心 mask 检查逻辑，返回是否通过。"""
    id_counter = Counter()
    modes = Counter()

    for s in tqdm(samples, desc='Check mask dataset'):
        img = Image.open(s['mask_path'])
        arr = np.array(img)
        modes[img.mode] += 1

        if arr.ndim == 2:
            values, counts = np.unique(arr, return_counts=True)
            for v, c in zip(values, counts):
                id_counter[int(v)] += int(c)
        elif arr.ndim == 3:
            raise RuntimeError(f'RGB mask detected: {os.path.basename(s["mask_path"])}')
        else:
            raise RuntimeError(f'Unsupported mask: {os.path.basename(s["mask_path"])}')

    invalid_ids = sorted(v for v in id_counter if v < 0 or v >= NUM_CLASSES)
    if invalid_ids:
        raise RuntimeError(f'Invalid mask IDs found: {invalid_ids}')

    print(f'\nMask check: {len(samples)} files')
    print(f'Mode: {dict(modes)}')
    total = sum(id_counter.values())
    for idx, name in enumerate(CLASS_NAMES):
        count = id_counter.get(idx, 0)
        ratio = count / total * 100 if total else 0
        print(f'  {idx}: {name:<12} {count:>12,} ({ratio:6.2f}%)')
    print('Mask check PASSED.\n')
    return True


# ========== 8. 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description='Quad Head (4 Independent Backbones) Training')
    parser.add_argument('--config', type=str, default='QuadHead/quad_head_config.py')
    parser.add_argument('--work-dir', type=str, default='QuadHead/work_dirs/quad_head')
    parser.add_argument('--load-from', type=str, default=None, help='加载预训练/断点权重')
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--eval-mode', type=str, default=None,
                        choices=['direct', 'oracle'],
                        help='验证/测试时使用的 head 模式')
    parser.add_argument('--eval-only', action='store_true',
                        help='只跑验证/测试，不训练（需配合 --load-from）')
    parser.add_argument('--check-mask', action='store_true',
                        help='强制执行 mask dataset 检查（默认跳过，依赖缓存）')
    parser.add_argument('--force-recompute', action='store_true',
                        help='强制重新计算 class weights（忽略缓存）')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    # 从 JSON 自动计算/加载 class weights
    json_path = cfg.train_dataloader.dataset.json_path
    weights = compute_all_class_weights(
        json_path,
        split='test',
        do_check=args.check_mask,       # 默认 False，只有 --check-mask 才执行
        force_recompute=args.force_recompute,
    )

    # 分别填入 3 个分割 head 的 CrossEntropyLoss
    if cfg.model.head_direct.loss_decode[0].get('class_weight') is None:
        cfg.model.head_direct.loss_decode[0].class_weight = weights['direct']
    if cfg.model.head_uvdd.loss_decode[0].get('class_weight') is None:
        cfg.model.head_uvdd.loss_decode[0].class_weight = weights['uvdd']
    if cfg.model.head_loveda.loss_decode[0].get('class_weight') is None:
        cfg.model.head_loveda.loss_decode[0].class_weight = weights['loveda']

    print(f"\n[Config] head_direct class_weight -> DIRECT(ALL)")
    print(f"[Config] head_uvdd class_weight -> UVDD")
    print(f"[Config] head_loveda class_weight -> LoveDA")

    if args.eval_mode is not None:
        cfg.model.eval_mode = args.eval_mode
        print(f"[Config] eval_mode overridden to: {args.eval_mode}")

    if args.load_from:
        cfg.load_from = args.load_from
    if args.max_epochs:
        cfg.train_cfg.max_epochs = args.max_epochs
    if args.resume:
        cfg.resume = True
    if args.amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    print('=' * 60)
    print('  Quad Head - 4 Independent Backbones')
    print('  Branches: direct | uvdd | loveda | domain')
    print('  Isolation: COMPLETE (no shared params)')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  Work dir: {cfg.work_dir}')
    print(f'  Eval mode: {cfg.model.eval_mode}')
    print(f'  Domain loss weight: {cfg.model.domain_loss_weight}')
    print(f'  Max epochs: {cfg.train_cfg.max_epochs}')
    print(f'  Batch size: {cfg.train_dataloader.batch_size}')
    print(f'  AMP: {args.amp}')
    print(f'  Resume: {args.resume}')
    print(f'  Eval only: {args.eval_only}')
    print('=' * 60)

    runner = Runner.from_cfg(cfg)

    if args.eval_only:
        if not args.load_from:
            print("[WARNING] --eval-only without --load-from, using random weights!")
        runner.test()
    else:
        runner.train()


if __name__ == '__main__':
    main()