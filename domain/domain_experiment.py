import os
import copy
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

from mmseg.registry import MODELS, DATASETS
from mmseg.datasets import BaseSegDataset
from mmengine.model import BaseModel
from mmengine.registry import METRICS
from mmengine.evaluator import BaseMetric


# ========== 1. Domain Dataset ==========
@DATASETS.register_module()
class DomainDataset(BaseSegDataset):
    """Domain Classification Dataset."""
    METAINFO = dict(
        classes=('UAV', 'LoveDA'),
        palette=[[128, 64, 128], [244, 35, 232]],
    )

    def __init__(self, json_path=None, split='train', **kwargs):
        self.json_path = json_path
        self.split = split
        self.domain_map = {'udd_vdd': 0, 'loveda': 1}

        if json_path is not None:
            with open(json_path, 'r', encoding='utf-8') as f:
                self.json_data = json.load(f)
            kwargs.setdefault('data_root', '.')
            kwargs.setdefault('data_prefix', dict(img_path='.', seg_map_path='.'))
        else:
            dp = kwargs.get('data_prefix', {})
            if 'seg_map_path' not in dp or dp.get('seg_map_path') is None:
                dp['seg_map_path'] = dp.get('img_path', '.')
            kwargs['data_prefix'] = dp

        super().__init__(img_suffix='.png', seg_map_suffix='.png', **kwargs)

    def load_data_list(self):
        if self.json_path is not None:
            return self._load_from_json()
        else:
            return self._load_from_dirs()

    def _load_from_json(self):
        data_list = []
        for s in self.json_data.get('samples', []):
            if s.get('split') != self.split:
                continue
            data_list.append(dict(
                img_path=s['img_path'],
                seg_map_path=s['mask_path'],
                domain=s['domain'],
                domain_name=s['domain_name'],
                reduce_zero_label=False,
                seg_fields=[],
            ))
        print(f"[DomainDataset] JSON mode | split='{self.split}' | {len(data_list)} samples")
        return data_list

    def _load_from_dirs(self):
        data_list = []
        img_root = os.path.join(self.data_root, self.data_prefix['img_path'])
        subdirs = sorted([d for d in os.listdir(img_root) 
                          if os.path.isdir(os.path.join(img_root, d))])

        for subdir in subdirs:
            domain_label = self.domain_map.get(subdir, len(self.domain_map))
            sub_path = os.path.join(img_root, subdir)
            for fname in sorted(os.listdir(sub_path)):
                if not fname.endswith(self.img_suffix):
                    continue
                img_path = os.path.join(sub_path, fname)
                data_list.append(dict(
                    img_path=img_path,
                    seg_map_path=img_path,
                    domain=domain_label,
                    domain_name=subdir,
                    reduce_zero_label=False,
                    seg_fields=[],
                ))
        print(f"[DomainDataset] Dir mode | {len(data_list)} samples | domain_map={self.domain_map}")
        return data_list

    def prepare_data(self, idx):
        """重写 prepare_data：pipeline 后把 domain 注入 data_samples."""
        data_info = self.get_data_info(idx)
        results = copy.deepcopy(data_info)
        results = self.pipeline(results)
        if results is None:
            return None

        domain = data_info['domain']
        results['data_samples'].set_field(domain, 'gt_domain')
        return results


# ========== 2. Domain Classification Head ==========
@MODELS.register_module()
class DomainClsHead(nn.Module):
    """GAP -> Dropout -> FC(num_domains)."""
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
        logits = self.fc(x)
        return logits


# ========== 3. Domain Classification Model ==========
@MODELS.register_module()
class DomainClsModel(BaseModel):
    """Domain Classification Model: Backbone -> DomainClsHead."""
    def __init__(self, backbone, decode_head, data_preprocessor=None, init_cfg=None):
        super().__init__(init_cfg=init_cfg, data_preprocessor=data_preprocessor)

        if isinstance(backbone, dict):
            self.backbone = MODELS.build(backbone)
        else:
            self.backbone = backbone

        if isinstance(decode_head, dict):
            self.decode_head = MODELS.build(decode_head)
        else:
            self.decode_head = decode_head

    def forward(self, inputs, data_samples=None, mode='tensor'):
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs)
        else:
            raise ValueError(f"Invalid mode {mode}")

    def _forward(self, inputs):
        features = self.backbone(inputs)
        logits = self.decode_head(features)
        return logits

    def loss(self, inputs, data_samples):
        logits = self._forward(inputs)
        targets = torch.tensor(
            [ds.get('gt_domain', 0) for ds in data_samples],
            dtype=torch.long,
            device=logits.device
        )
        loss = F.cross_entropy(logits, targets)
        return dict(loss_domain=loss)

    def predict(self, inputs, data_samples=None):
        logits = self._forward(inputs)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        if data_samples is None:
            data_samples = []

        for i, ds in enumerate(data_samples):
            gt_domain = ds.get('gt_domain', 0)
            ds.set_field(gt_domain, 'gt_domain')
            ds.set_field(pred[i].cpu().item(), 'pred_domain')
            ds.set_field(probs[i].cpu().numpy().tolist(), 'pred_domain_score')
            # 注意：不触碰 seg_logits，避免 SegDataSample 的类型检查
        return data_samples


# ========== 4. Domain Accuracy Metric ==========
@METRICS.register_module()
class DomainAccuracy(BaseMetric):
    default_prefix = 'domain'

    def __init__(self, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            pred = ds.get('pred_domain', 0)
            score = ds.get('pred_domain_score', [0.5, 0.5])
            gt = ds.get('gt_domain', 0)
            self.results.append(dict(
                pred=pred,
                gt=gt,
                score=score,
            ))

    def compute_metrics(self, results):
        if len(results) == 0:
            return {}

        preds = np.array([r['pred'] for r in results])
        gts = np.array([r['gt'] for r in results])
        scores = np.array([r['score'] for r in results])

        acc = (preds == gts).mean()

        uav_mask = gts == 0
        loveda_mask = gts == 1

        uav_acc = (preds[uav_mask] == gts[uav_mask]).mean() if uav_mask.any() else 0.0
        loveda_acc = (preds[loveda_mask] == gts[loveda_mask]).mean() if loveda_mask.any() else 0.0

        uav_conf = scores[uav_mask, 0] if uav_mask.any() else np.array([0.0])
        loveda_conf = scores[loveda_mask, 1] if loveda_mask.any() else np.array([0.0])

        uav_to_loveda = int(((preds == 1) & uav_mask).sum())
        loveda_to_uav = int(((preds == 0) & loveda_mask).sum())

        metrics = dict(
            accuracy=float(acc),
            uav_accuracy=float(uav_acc),
            loveda_accuracy=float(loveda_acc),
            uav_conf_mean=float(uav_conf.mean()),
            uav_conf_std=float(uav_conf.std()),
            loveda_conf_mean=float(loveda_conf.mean()),
            loveda_conf_std=float(loveda_conf.std()),
            uav_to_loveda_error=uav_to_loveda,
            loveda_to_uav_error=loveda_to_uav,
            total_samples=len(results),
        )
        return metrics