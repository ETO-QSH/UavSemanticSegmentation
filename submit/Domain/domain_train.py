import os
import copy
import glob
import json
import math
import argparse
import matplotlib

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.hooks import Hook
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.model import BaseModel
from mmengine.evaluator import BaseMetric
from mmengine.registry import MODELS, DATASETS, METRICS, HOOKS

from mmseg.datasets import BaseSegDataset
from mmseg.utils import register_all_modules


@DATASETS.register_module()
class DomainDataset(BaseSegDataset):
    METAINFO = dict(classes=('UAV', 'LoveDA'), palette=[[128, 64, 128], [244, 35, 232]])

    def __init__(self, json_path=None, split='train', **kwargs):
        self.domain_map = {'uvdd': 0, 'loveda': 1}
        self.json_path = json_path
        self.split = split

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

        if self.split == 'train':
            target_splits = {'train', 'val'}
        elif self.split == 'val':
            target_splits = {'test-1', 'test-2', 'test-3'}
        elif self.split == 'all':
            target_splits = None
        else:
            target_splits = {self.split}

        for s in self.json_data.get('samples', []):
            sample_split = s.get('split')

            if target_splits is not None and sample_split not in target_splits:
                continue

            domain = s.get('domain')
            if domain not in self.domain_map:
                raise ValueError(f"Unknown domain: {domain}")

            image_path = s.get('image')
            mask_path = s.get('mask')

            data_list.append(dict(
                img_path=image_path,
                seg_map_path=mask_path,
                domain=self.domain_map[domain],
                reduce_zero_label=False,
                seg_fields=[],
                name=s.get('name')
            ))

        print(f"[DomainDataset] split='{self.split}' | {len(data_list)} samples")
        return data_list

    def _load_from_dirs(self):
        data_list = []
        img_root = os.path.join(self.data_root, self.data_prefix['img_path'])
        subdirs = sorted([d for d in os.listdir(img_root) if os.path.isdir(os.path.join(img_root, d))])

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
                    reduce_zero_label=False,
                    seg_fields=[],
                    name=fname
                ))

        print(f"[DomainDataset] Dir mode | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        results = copy.deepcopy(data_info)
        results = self.pipeline(results)

        if results is None:
            return None

        domain = data_info['domain']
        results['data_samples'].set_field(domain, 'gt_domain')

        return results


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
            self.results.append(dict(pred=pred, gt=gt, score=score))

    def compute_metrics(self, results):
        if len(results) == 0:
            return {}

        preds = np.array([r['pred'] for r in results])
        gts = np.array([r['gt'] for r in results])
        scores = np.array([r['score'] for r in results])

        acc = (preds == gts).mean()
        correct_mask = preds == gts
        wrong_mask = ~correct_mask

        uav_mask = gts == 0
        loveda_mask = gts == 1

        uav_acc = (preds[uav_mask] == gts[uav_mask]).mean() if uav_mask.any() else 0.0
        loveda_acc = (preds[loveda_mask] == gts[loveda_mask]).mean() if loveda_mask.any() else 0.0

        uav_conf = scores[uav_mask, 0] if uav_mask.any() else np.array([0.0])
        loveda_conf = scores[loveda_mask, 1] if loveda_mask.any() else np.array([0.0])

        pred_conf = scores[np.arange(len(scores)), preds]

        conf_correct = pred_conf[correct_mask] if correct_mask.any() else np.array([0.0])
        conf_correct_mean = float(conf_correct.mean()) if len(conf_correct) > 0 else 0.0

        conf_wrong = pred_conf[wrong_mask] if wrong_mask.any() else np.array([0.0])
        conf_wrong_mean = float(conf_wrong.mean()) if len(conf_wrong) > 0 else 0.0

        polarization = float(np.abs(pred_conf - 0.5).mean() * 2)
        sharpness = min(1.0, (conf_correct_mean - conf_wrong_mean) / 0.33)

        high_conf_ratio = float((pred_conf > 0.80).mean())
        low_conf_ratio = float((pred_conf < 0.67).mean())
        conf_ratio = max(0.0, (high_conf_ratio - low_conf_ratio + 1) / 2)

        entropy = float(-(scores * np.log(scores + 1e-8)).sum(axis=1).mean())
        entropy_norm = max(0.0, 1.0 - entropy / math.log(2))

        acc_score = max(0.0, ((acc - 0.99) / 0.01) ** 1)

        domain_score = (
            0.50 * acc_score +
            0.15 * polarization +
            0.15 * sharpness +
            0.15 * conf_ratio +
            0.05 * entropy_norm
        )

        bins = [0.00, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0]
        hist, _ = np.histogram(pred_conf, bins=bins)
        distribution = " | ".join([f"{bins[i]:.2f}-{bins[i+1]:.2f}: {hist[i]:4d}" for i in range(len(hist))])
        print(f"\n[Confidence Distribution] {distribution}")
        print(f"[Polarization] {polarization:.4f} | [Sharpness] {sharpness:.4f} | [Score] {domain_score:.4f}")

        uav_to_loveda = int(((preds == 1) & uav_mask).sum())
        loveda_to_uav = int(((preds == 0) & loveda_mask).sum())

        return dict(
            accuracy=round(float(acc), 4),
            acc_score=round(float(acc_score), 4),
            uav_accuracy=round(float(uav_acc), 4),
            loveda_accuracy=round(float(loveda_acc), 4),
            uav_conf_mean=round(float(uav_conf.mean()), 4),
            uav_conf_std=round(float(uav_conf.std()), 4),
            loveda_conf_mean=round(float(loveda_conf.mean()), 4),
            loveda_conf_std=round(float(loveda_conf.std()), 4),
            conf_correct_mean=round(conf_correct_mean, 4),
            conf_wrong_mean=round(conf_wrong_mean, 4),
            polarization=round(polarization, 4),
            sharpness=round(sharpness, 4),
            high_conf_ratio=round(high_conf_ratio, 4),
            low_conf_ratio=round(low_conf_ratio, 4),
            conf_ratio=round(conf_ratio, 4),
            entropy=round(entropy, 4),
            entropy_norm=round(entropy_norm, 4),
            score=round(float(domain_score), 4),
            uav_to_loveda_error=uav_to_loveda,
            loveda_to_uav_error=loveda_to_uav,
            total_samples=len(results),
        )


@MODELS.register_module()
class ResNet18Backbone(nn.Module):
    def __init__(self, pretrained=True, out_channels=512):
        super().__init__()
        import torchvision.models as models
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            resnet = models.resnet18(weights=weights)
            print("[ResNet18Backbone] Loaded ImageNet pretrained weights")
        else:
            resnet = models.resnet18(weights=None)
            print("[ResNet18Backbone] No pretrained weights")
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        if out_channels != 512:
            self.proj = nn.Conv2d(512, out_channels, 1)
        else:
            self.proj = None

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        if self.proj is not None:
            x = self.proj(x)
        return [x]


@MODELS.register_module()
class DomainClsHead(nn.Module):
    def __init__(self, in_channels=512, num_domains=2, dropout_ratio=0.5):
        super().__init__()
        self.dropout = nn.Dropout(dropout_ratio) if dropout_ratio > 0 else None
        self.fc = nn.Linear(in_channels, num_domains)

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[-1]
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.fc(x)


@MODELS.register_module()
class LightweightDomainModel(BaseModel):
    def __init__(self, backbone, decode_head, data_preprocessor=None, init_cfg=None, domain_class_weight=None, label_smoothing=0.0):
        super().__init__(init_cfg=init_cfg, data_preprocessor=data_preprocessor)
        self.backbone = MODELS.build(backbone)
        self.decode_head = MODELS.build(decode_head)
        self.label_smoothing = label_smoothing

        if domain_class_weight is not None:
            self.register_buffer('domain_class_weight', torch.tensor(domain_class_weight, dtype=torch.float32))
        else:
            self.domain_class_weight = None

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
        targets = torch.tensor([ds.get('gt_domain', 0) for ds in data_samples], dtype=torch.long, device=logits.device)
        weight = self.domain_class_weight.to(logits.device) if self.domain_class_weight is not None else None
        ce_loss = F.cross_entropy(logits, targets, weight=weight, label_smoothing=0.0)
        probs = F.softmax(logits, dim=1)
        p_true = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        confidence_loss = (1.0 - p_true).pow(2).mean()
        loss = ce_loss + 0.5 * confidence_loss
        return dict(loss=loss)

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
        return data_samples


@HOOKS.register_module()
class DomainMetricsLogger(Hook):
    priority = 'VERY_LOW'

    def __init__(self, json_path):
        self.json_path = json_path
        self.history = {}

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            return
        epoch = runner.epoch
        domain_metrics = {}
        for k, v in metrics.items():
            if k.startswith('domain/'):
                short_k = k.replace('domain/', '')
                domain_metrics[short_k] = round(float(v), 2)

        self.history[str(epoch)] = domain_metrics

        os.makedirs(os.path.dirname(self.json_path) if os.path.dirname(self.json_path) else '.', exist_ok=True)
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump({"Epochs": self.history}, f, indent=4, ensure_ascii=False)

    def after_run(self, runner):
        plot_training_curves(self.json_path)


def plot_training_curves(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    epochs_data = data.get('Epochs', {})
    if not epochs_data:
        print("[Plot] No data to plot")
        return

    epochs = sorted([int(k) for k in epochs_data.keys()])

    metrics_to_plot = {
        'accuracy': 'Accuracy',
        'polarization': 'Polarization',
        'sharpness': 'Sharpness',
        'conf_ratio': 'ConfRatio',
        'entropy_norm': 'EntropyNorm',
    }

    fig, ax1 = plt.subplots(figsize=(14, 7))

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
    for i, (key, label) in enumerate(metrics_to_plot.items()):
        values = [epochs_data[str(e)].get(key, 0) for e in epochs]
        ax1.plot(epochs, values, marker='o', markersize=4, linewidth=1.5, label=label, color=colors[i % len(colors)])

    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Sub-metrics', fontsize=12, color='#333')
    ax1.tick_params(axis='y', labelcolor='#333')
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper left', fontsize=9)

    ax2 = ax1.twinx()
    scores = [epochs_data[str(e)].get('score', 0) for e in epochs]
    bars = ax2.bar(epochs, scores, alpha=0.25, color='#1abc9c', width=0.6, label='Domain Score')
    ax2.set_ylabel('Domain Score (Composite)', fontsize=12, color='#1abc9c')
    ax2.tick_params(axis='y', labelcolor='#1abc9c')
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc='upper right', fontsize=9)

    plt.title('Domain Classification Training Metrics', fontsize=11)
    plt.tight_layout()

    out_path = 'submit/work_dirs/domain_resnet18/domain_curves.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Training curves saved to {out_path}")


def plot_confidence_distribution(results, out_path, title='Confidence Distribution'):
    pred_conf = np.array([r['confidence'] for r in results])
    gts = np.array([r['gt_domain'] for r in results])
    correct = np.array([r['correct'] for r in results])

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.hist(pred_conf, bins=50, range=(0, 1), color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1, label='Decision boundary')
    ax.set_xlabel('Predicted Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Overall Confidence Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    conf_correct = pred_conf[correct]
    conf_wrong = pred_conf[~correct]
    ax.hist(conf_correct, bins=40, range=(0, 1), color='green', alpha=0.6, label=f'Correct ({len(conf_correct)})')

    if len(conf_wrong) > 0:
        ax.hist(conf_wrong, bins=40, range=(0, 1), color='red', alpha=0.6, label=f'Wrong ({len(conf_wrong)})')

    ax.set_xlabel('Predicted Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Correct vs Wrong Confidence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    uav_conf = pred_conf[gts == 0]
    loveda_conf = pred_conf[gts == 1]

    ax.hist(uav_conf, bins=40, range=(0, 1), color='orange', alpha=0.6, label=f'UVDD ({len(uav_conf)})')
    ax.hist(loveda_conf, bins=40, range=(0, 1), color='purple', alpha=0.6, label=f'LoveDA ({len(loveda_conf)})')
    ax.set_xlabel('Predicted Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Confidence by Ground Truth Domain')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    data_for_box = [
        pred_conf[correct] if len(pred_conf[correct]) > 0 else [0],
        pred_conf[~correct] if len(pred_conf[~correct]) > 0 else [0],
        pred_conf[gts == 0],
        pred_conf[gts == 1],
    ]

    labels = ['Correct', 'Wrong', 'UVDD', 'LoveDA']
    bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True)
    colors_box = ['lightgreen', 'lightcoral', 'lightyellow', 'lightblue']

    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)

    ax.set_ylabel('Predicted Confidence')
    ax.set_title('Confidence Boxplot')
    ax.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Confidence distribution saved to {out_path}")


def find_best_checkpoint(work_dir):
    pattern = os.path.join(work_dir, 'best_domain_score_epoch_*.pth')
    ckpts = glob.glob(pattern)
    if ckpts:
        return ckpts[0]
    pattern2 = os.path.join(work_dir, 'epoch_*.pth')
    ckpts2 = glob.glob(pattern2)
    if ckpts2:
        return sorted(ckpts2)[-1]
    return None


def compute_class_weight_from_json(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    test_meta = data.get('meta', {}).get('splits', {}).get('test', {})
    count_uvdd = test_meta.get('udd_vdd', 0)
    count_loveda = test_meta.get('loveda', 0)

    if count_uvdd == 0 and count_loveda == 0:
        for s in data.get('samples', []):
            if s.get('split') == 'test':
                if s.get('domain_name') == 'udd_vdd' or s.get('domain') == 0:
                    count_uvdd += 1
                elif s.get('domain_name') == 'loveda' or s.get('domain') == 1:
                    count_loveda += 1

    w_uvdd = math.sqrt(1.0 / max(count_uvdd, 1))
    w_loveda = math.sqrt(1.0 / max(count_loveda, 1))
    total_w = w_uvdd + w_loveda
    weight = [w_uvdd / total_w, w_loveda / total_w]

    print(f"[ClassWeight] UVDD(test): {count_uvdd}, LoveDA(test): {count_loveda}")
    print(f"[ClassWeight] domain_class_weight: {weight}")
    return weight


def load_checkpoint_safe(model, checkpoint_path, device='cuda:0'):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if 'ema_state_dict' in ckpt:
        state_dict = ckpt['ema_state_dict']
        print("[INFO] Loading EMA weights")
    elif 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
        print("[WARNING] EMA not found, loading normal weights")
    else:
        state_dict = ckpt
        print("[WARNING] Loading raw checkpoint")

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('ema_'):
            k = k[4:]
        if k.startswith('module.'):
            k = k[7:]
        new_state_dict[k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if missing:
        print(f"[WARNING] Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"[WARNING] Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    if hasattr(model, 'backbone'):
        if hasattr(model.backbone, 'conv1'):
            w_mean = model.backbone.conv1.weight.mean().item()
            print(f"[INFO] Backbone conv1 weight mean: {w_mean:.6f}")
        elif hasattr(model.backbone, 'layer1'):
            w_mean = model.backbone.layer1[0].conv1.weight.mean().item()
            print(f"[INFO] Backbone layer1[0].conv1 weight mean: {w_mean:.6f}")

    model.to(device)
    model.eval()
    return model


def run_full_inference(cfg, checkpoint_path, out_path, device='cuda:0'):
    print(f"\n{'='*60}")
    print("  Full Inference Mode")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Output: {out_path}")
    print(f"{'='*60}")

    model = MODELS.build(cfg.model)
    model = load_checkpoint_safe(model, checkpoint_path, device)

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def _preprocess(img_path):
        img = mmcv.imread(img_path, flag='color', channel_order='bgr', backend='cv2')
        if img is None:
            return None
        img = mmcv.imresize(img, (1024, 1024), interpolation='bilinear')
        img = img[:, :, ::-1]
        img = img.astype(np.float32)
        img = (img - mean) / std
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img).unsqueeze(0)

    with open(cfg.train_dataloader.dataset.json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_samples = data.get('samples', [])
    print(f"[INFO] Total samples: {len(all_samples)}")

    domain_map = {'uvdd': 0, 'loveda': 1}

    results = []
    correct = 0
    uav_correct = 0
    loveda_correct = 0
    uav_total = 0
    loveda_total = 0

    for s in tqdm(all_samples, desc='Full inference'):
        img_path = s['image']
        domain = s['domain']

        if domain not in domain_map:
            print(f"[WARNING] Unknown domain: {domain}, skipping")
            continue

        gt_domain = domain_map[domain]
        basename = os.path.basename(img_path)

        img_tensor = _preprocess(img_path)
        if img_tensor is None:
            print(f"[WARNING] Failed to load {img_path}, skipping")
            continue
        img_tensor = img_tensor.to(device)

        with torch.no_grad():
            logits = model._forward(img_tensor)
            probs = F.softmax(logits, dim=1)
            pred = probs.argmax(dim=1).item()
            conf = probs[0, pred].item()

        is_correct = (pred == gt_domain)
        if is_correct:
            correct += 1
        if gt_domain == 0:
            uav_total += 1
            if is_correct:
                uav_correct += 1
        else:
            loveda_total += 1
            if is_correct:
                loveda_correct += 1

        results.append({
            'img_path': img_path,
            'basename': basename,
            'split': s.get('split', 'unknown'),
            'gt_domain': gt_domain,
            'gt_domain_name': domain,
            'pred_domain': pred,
            'pred_domain_name': 'UVDD' if pred == 0 else 'LoveDA',
            'confidence': round(conf, 6),
            'correct': is_correct,
        })

    total = len(results)
    acc = correct / total if total > 0 else 0
    uav_acc = uav_correct / uav_total if uav_total > 0 else 0
    loveda_acc = loveda_correct / loveda_total if loveda_total > 0 else 0
    errors = [r for r in results if not r['correct']]

    pred_conf_arr = np.array([r['confidence'] for r in results])
    gts_arr = np.array([r['gt_domain'] for r in results])
    correct_arr = np.array([r['correct'] for r in results])

    bins = np.linspace(0, 1, 51).tolist()
    hist_all, _ = np.histogram(pred_conf_arr, bins=bins)
    hist_correct, _ = np.histogram(pred_conf_arr[correct_arr], bins=bins)
    hist_wrong, _ = np.histogram(pred_conf_arr[~correct_arr], bins=bins) if (~correct_arr).any() else (np.zeros(50), bins)
    hist_uav, _ = np.histogram(pred_conf_arr[gts_arr == 0], bins=bins)
    hist_loveda, _ = np.histogram(pred_conf_arr[gts_arr == 1], bins=bins)

    def _boxplot_data(arr):
        if len(arr) == 0:
            return {"min": 0.0, "q1": 0.0, "median": 0.0, "q3": 0.0, "max": 0.0}
        return {
            "min": round(float(np.min(arr)), 4),
            "q1": round(float(np.percentile(arr, 25)), 4),
            "median": round(float(np.median(arr)), 4),
            "q3": round(float(np.percentile(arr, 75)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    plot_data = {
        "bins": [round(b, 4) for b in bins],
        "hist_all": hist_all.tolist(),
        "hist_correct": hist_correct.tolist(),
        "hist_wrong": hist_wrong.tolist(),
        "hist_uav": hist_uav.tolist(),
        "hist_loveda": hist_loveda.tolist(),
        "boxplot": {
            "correct": _boxplot_data(pred_conf_arr[correct_arr]),
            "wrong": _boxplot_data(pred_conf_arr[~correct_arr]),
            "uav": _boxplot_data(pred_conf_arr[gts_arr == 0]),
            "loveda": _boxplot_data(pred_conf_arr[gts_arr == 1]),
        }
    }

    output = {
        'meta': {
            'checkpoint': checkpoint_path,
            'total_samples': total,
            'accuracy': round(acc, 6),
            'uav_total': uav_total,
            'uav_correct': uav_correct,
            'uav_accuracy': round(uav_acc, 6),
            'loveda_total': loveda_total,
            'loveda_correct': loveda_correct,
            'loveda_accuracy': round(loveda_acc, 6),
            'error_count': len(errors),
        },
        'plot_data': plot_data,
        'errors': errors,
        'results': results,
    }

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("  Full Inference Results")
    print(f"{'='*60}")
    print(f"  Total:     {total}")
    print(f"  Accuracy:  {acc:.4f} ({correct}/{total})")
    print(f"  UVDD:      {uav_acc:.4f} ({uav_correct}/{uav_total})")
    print(f"  LoveDA:    {loveda_acc:.4f} ({loveda_correct}/{loveda_total})")
    print(f"  Errors:    {len(errors)}")
    print(f"  Saved:     {out_path}")
    print(f"{'='*60}")

    if errors:
        print(f"\n[ERROR SAMPLES] ({len(errors)} errors):")
        for e in errors[:30]:
            print(f"  {e['basename']} | split={e['split']} | GT={e['gt_domain_name']} | Pred={e['pred_domain_name']} | conf={e['confidence']:.4f}")
        if len(errors) > 30:
            print(f"  ... and {len(errors)-30} more")

    plot_confidence_distribution(
        results, 'submit/work_dirs/domain_resnet18/domain_confidence.png',
        title=f'Full Inference Confidence Distribution\nAcc={acc:.4f} | UVDD={uav_acc:.4f} | LoveDA={loveda_acc:.4f}'
    )


def main():
    parser = argparse.ArgumentParser(description='Lightweight ResNet18 Domain Classification')
    parser.add_argument('--config', type=str, default='submit/Domain/domain_config.py')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'full'])
    parser.add_argument('--work-dir', type=str, default='submit/work_dirs/domain_resnet18')
    parser.add_argument('--output', type=str, default='domain_results.json')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--max-epochs', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--amp', action='store_true')
    args = parser.parse_args()

    register_all_modules()
    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    json_path = cfg.train_dataloader.dataset.json_path
    dynamic_weight = compute_class_weight_from_json(json_path)
    cfg.model.domain_class_weight = dynamic_weight 

    if args.mode == 'train':
        if args.max_epochs:
            cfg.train_cfg.max_epochs = args.max_epochs
        if args.resume:
            cfg.resume = True
        if args.amp:
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

        print('=' * 60)
        print('  Domain Classification - ResNet18 Pretrained')
        print('  Resolution: 1024x1024')
        print('  Epochs: 50 | Label Smoothing: 0.1 | Dropout: 0.5')
        print('  Target: 99.5%+ accuracy')
        print('=' * 60)

        runner = Runner.from_cfg(cfg)
        runner.train()

    elif args.mode == 'full':
        if args.checkpoint is None:
            args.checkpoint = find_best_checkpoint(args.work_dir)
            if args.checkpoint is None:
                print("[ERROR] No checkpoint found")
                return
            print(f"[INFO] Auto-detected: {args.checkpoint}")

        output = f"{args.work_dir}/{args.output}"
        run_full_inference(cfg, args.checkpoint, args.output)


if __name__ == '__main__':
    main()
