#!/usr/bin/env python3
"""
Oracle Dual Head 分割训练入口（基于 simple_train.py 模板）
用法：
    python oracle_simple_train.py --config oracle_simple_config.py --work-dir work_dirs/oracle_simple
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

# 兼容不同版本的导入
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


# ========== 1. Dataset：从 JSON 加载，自动附带 domain ==========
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


# ========== 2. Metric：分别统计 Overall / UAV / LoveDA 的 mIoU ==========
@METRICS.register_module()
class OracleIoUMetric(BaseMetric):
    default_prefix = 'oracle'

    def __init__(self, ignore_index=0, num_classes=NUM_CLASSES, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        self.ignore_index = ignore_index
        self.num_classes = num_classes

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            pred = ds.pred_sem_seg.data.squeeze().cpu().numpy()
            gt = ds.gt_sem_seg.data.squeeze().cpu().numpy()
            domain = ds.metainfo.get('domain', 0)
            self.results.append(dict(pred=pred, gt=gt, domain=domain))

    def _compute_iou(self, results):
        if not results:
            return dict(mIoU=0.0, aAcc=0.0)

        preds = np.concatenate([r['pred'].flatten() for r in results])
        gts = np.concatenate([r['gt'].flatten() for r in results])

        mask = gts != self.ignore_index
        preds = preds[mask]
        gts = gts[mask]

        if len(gts) == 0:
            return dict(mIoU=0.0, aAcc=0.0)

        cm = np.bincount(
            self.num_classes * gts + preds,
            minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

        intersect = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersect
        iou = intersect / (union + 1e-10)

        # 修正：GT 中完全不存在的类别
        #   - 如果预测也没有 → IoU = 1.0（完美，都没出现）
        #   - 如果预测有但 GT 没有 → IoU = 0.0（错误预测）
        gt_counts = cm.sum(axis=1)
        pred_counts = cm.sum(axis=0)
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            if gt_counts[c] == 0:
                iou[c] = 1.0 if pred_counts[c] == 0 else 0.0

        # 计算 mIoU：排除 ignore_index，平均所有类别（包括未出现的）
        valid_mask = np.arange(self.num_classes) != self.ignore_index
        valid_iou = iou[valid_mask]
        miou = float(valid_iou.mean())
        aacc = float((preds == gts).mean())

        return dict(mIoU=miou, aAcc=aacc)

    def compute_metrics(self, results):
        overall = self._compute_iou(results)
        uav = self._compute_iou([r for r in results if r['domain'] == 0])
        loveda = self._compute_iou([r for r in results if r['domain'] == 1])

        metrics = {}
        for k, v in overall.items():
            metrics[f'overall_{k}'] = v
        for k, v in uav.items():
            metrics[f'uav_{k}'] = v
        for k, v in loveda.items():
            metrics[f'loveda_{k}'] = v
        return metrics


# ========== 3. Loss：SafeFocalLoss ==========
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


# ========== 4. Model：Dual Head + Oracle Routing ==========
@MODELS.register_module()
class OracleDualHeadModel(BaseModel):
    def __init__(self, backbone, head_uav, head_loveda,
                 data_preprocessor=None, init_cfg=None,
                 train_cfg=None, test_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = MODELS.build(backbone)
        self.head_uav = MODELS.build(head_uav)
        self.head_loveda = MODELS.build(head_loveda)
        self.train_cfg = train_cfg if train_cfg is not None else {}
        self.test_cfg = test_cfg if test_cfg is not None else {}

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self.backbone(inputs)
        else:
            raise ValueError(f"Invalid mode {mode}")

    def loss(self, inputs, data_samples):
        features = self.backbone(inputs)

        uav_samples = [ds for ds in data_samples if ds.metainfo.get('domain', 0) == 0]
        loveda_samples = [ds for ds in data_samples if ds.metainfo.get('domain', 0) == 1]

        losses = {}
        if uav_samples:
            for k, v in self.head_uav.loss(features, uav_samples, self.train_cfg).items():
                losses[f'uav_{k}'] = v
        if loveda_samples:
            for k, v in self.head_loveda.loss(features, loveda_samples, self.train_cfg).items():
                losses[f'loveda_{k}'] = v

        total = sum(v for v in losses.values() if isinstance(v, torch.Tensor))
        losses['loss'] = total
        return losses

    def predict(self, inputs, data_samples):
        features = self.backbone(inputs)
        batch_img_metas = [ds.metainfo for ds in data_samples]

        pred_uav = self.head_uav.predict(features, batch_img_metas, self.test_cfg)
        pred_loveda = self.head_loveda.predict(features, batch_img_metas, self.test_cfg)

        final_preds = []
        for i, ds in enumerate(data_samples):
            domain = ds.metainfo.get('domain', 0)
            pred = pred_uav[i] if domain == 0 else pred_loveda[i]

            if hasattr(ds, 'gt_sem_seg') and ds.gt_sem_seg is not None:
                pred.gt_sem_seg = ds.gt_sem_seg
            pred.set_metainfo(dict(domain=domain))
            final_preds.append(pred)

        return final_preds


# ========== 5. Hook：MetricsRecorderHook ==========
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
                  'oracle/uav_mIoU', 'oracle/loveda_mIoU']:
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


# ========== 6. 工具函数：分开计算 UAV / LoveDA 的 class_weight ==========
def _compute_domain_class_weight(samples, domain_name):
    """为指定 domain 的样本计算 class_weight。"""
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for s in tqdm(samples, desc=f'Computing class weights for {domain_name}'):
        mask = np.array(Image.open(s['mask_path']))
        values, nums = np.unique(mask, return_counts=True)
        for v, n in zip(values, nums):
            if 0 <= v < NUM_CLASSES:
                counts[v] += n

    freq = counts / (counts.sum() + 1e-10)
    # 只针对非 ignore 的类别计算权重
    non_ignore_mask = np.arange(NUM_CLASSES) != 0
    non_ignore_freq = freq[non_ignore_mask]
    non_ignore_sum = non_ignore_freq.sum()

    weights = np.zeros(NUM_CLASSES, dtype=np.float32)
    for c in range(1, NUM_CLASSES):
        if freq[c] > 0:
            weights[c] = non_ignore_sum / freq[c] / (NUM_CLASSES - 1)
        else:
            # 如果某类别在该 domain 中完全不存在，权重设为 0（避免在 loss 中惩罚）
            weights[c] = 0.0

    print(f'\n[{domain_name}] Class weights:')
    for c in range(NUM_CLASSES):
        status = "(MISSING)" if counts[c] == 0 and c != 0 else ""
        print(f'  {c}: {CLASS_NAMES[c]:<12} {freq[c]*100:6.2f}% -> {weights[c]:.4f} {status}')
    return [round(float(x), 4) for x in weights]


def compute_separate_class_weights(json_path, split='test'):
    """分别计算 UAV 和 LoveDA 的 class_weight，返回两个字典。"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('samples', [])
    uav_samples = [s for s in samples if s.get('split') == split and s.get('domain') == 0]
    loveda_samples = [s for s in samples if s.get('split') == split and s.get('domain') == 1]

    print(f"\n=== Class Weight Computation (split='{split}') ===")
    print(f"UAV samples: {len(uav_samples)}, LoveDA samples: {len(loveda_samples)}")

    uav_weight = _compute_domain_class_weight(uav_samples, "UAV")
    loveda_weight = _compute_domain_class_weight(loveda_samples, "LoveDA")

    return dict(uav=uav_weight, loveda=loveda_weight)


def check_mask_dataset_from_json(json_path, split='test'):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = [s for s in data.get('samples', []) if s.get('split') == split]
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


# ========== 7. 主函数 ==========
def main():
    parser = argparse.ArgumentParser(description='Oracle Dual Head Segmentation Training')
    parser.add_argument('--config', type=str, default='oracle_simple_config.py')
    parser.add_argument('--work-dir', type=str, default='work_dirs/oracle_simple')
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    # 从 JSON 自动计算 class_weight（分开计算 UAV / LoveDA）
    json_path = cfg.train_dataloader.dataset.json_path
    check_mask_dataset_from_json(json_path, split='test')
    weights = compute_separate_class_weights(json_path, split='test')

    # 分别填入两个 head 的 CrossEntropyLoss（loss_decode[0]）
    if cfg.model.head_uav.loss_decode[0].get('class_weight') is None:
        cfg.model.head_uav.loss_decode[0].class_weight = weights['uav']
    if cfg.model.head_loveda.loss_decode[0].get('class_weight') is None:
        cfg.model.head_loveda.loss_decode[0].class_weight = weights['loveda']

    print(f"\n[Config] head_uav CrossEntropy class_weight set (domain-specific)")
    print(f"[Config] head_loveda CrossEntropy class_weight set (domain-specific)")

    if args.max_epochs:
        cfg.train_cfg.max_epochs = args.max_epochs
    if args.resume:
        cfg.resume = True
    if args.amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    print('=' * 60)
    print('  Oracle Dual Head Segmentation Training')
    print('=' * 60)
    print(f'  Config: {args.config}')
    print(f'  Work dir: {cfg.work_dir}')
    print(f'  Max epochs: {cfg.train_cfg.max_epochs}')
    print(f'  Batch size: {cfg.train_dataloader.batch_size}')
    print(f'  AMP: {args.amp}')
    print(f'  Resume: {args.resume}')
    print('=' * 60)

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == '__main__':
    main()