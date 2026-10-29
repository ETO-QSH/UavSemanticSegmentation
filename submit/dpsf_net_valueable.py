import os
import sys
import json
import time
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')

from Domain.domain_train import LightweightDomainModel, ResNet18Backbone, DomainClsHead
from Loveda.ddpm_sf5_train import DDPMSegFormer

from mmengine.config import Config
from mmengine.model import BaseModel
from mmengine.dataset import Compose

from mmseg.registry import MODELS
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

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (128, 128, 128),
    2: (0, 0, 255),
    3: (128, 0, 128),
    4: (0, 255, 255),
    5: (128, 128, 0),
    6: (0, 128, 0),
    7: (255, 255, 0),
    8: (255, 0, 0)
}

EVAL_CLASSES = list(CLASS_NAMES.keys())
TEST_SPLITS = ('test-1', 'test-2', 'test-3')
FULL_NUM_CLASSES = 9
IGNORE_INDEX = 0


@MODELS.register_module()
class DPSFNet(nn.Module):
    def __init__(self, domain, uvdd, loveda):
        super().__init__()

        self.domain = MODELS.build(domain)
        self.uvdd = MODELS.build(uvdd)
        self.loveda = MODELS.build(loveda)

    def forward(self, inputs, return_domain=False):
        if inputs.dim() == 3:
            inputs = inputs.unsqueeze(0)

        domain_logits = self.domain(inputs)
        domain_id = torch.argmax(domain_logits, dim=1)

        outputs = []

        for i in range(inputs.shape[0]):
            image = inputs[i:i + 1]

            if domain_id[i].item() == 0:
                output = self.uvdd(image, mode='tensor')
            else:
                output = self.loveda(image, mode='tensor')

            if isinstance(output, (list, tuple)):
                output = output[0]

            outputs.append(output)

        outputs = torch.cat(outputs, dim=0)

        if return_domain:
            return outputs, domain_id

        return outputs


def load_samples_from_json(json_path, splits=TEST_SPLITS):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    for s in data.get('samples', []):
        if s.get('split') not in splits:
            continue

        samples.append({
            'image': s['image'],
            'domain': s['domain'],
            'split': s['split']
        })

    split_rank = {sp: i for i, sp in enumerate(splits)}
    samples.sort(key=lambda x: (split_rank.get(x['split'], 99), int(Path(x['image']).stem.split('_')[-1])))

    domain_count = {
        'uvdd': 0,
        'loveda': 0
    }

    for sample in samples:
        domain = sample['domain']

        if domain in domain_count:
            domain_count[domain] += 1

    print(f"[JSON] splits={list(splits)} | {len(samples)} samples")
    print(f"[JSON] uvdd={domain_count['uvdd']} | loveda={domain_count['loveda']}")

    return samples


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    model = MODELS.build(cfg.model)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    state_dict = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in state_dict.items()}

    print(f'[Checkpoint] Total parameters: {len(state_dict)}')

    msg = model.load_state_dict(state_dict, strict=False)

    print(f'[Checkpoint] Missing keys: {len(msg.missing_keys)}')
    print(f'[Checkpoint] Unexpected keys: {len(msg.unexpected_keys)}')

    if msg.missing_keys:
        print('[Checkpoint] Missing keys:')
        for key in msg.missing_keys:
            print(f'  {key}')

    if msg.unexpected_keys:
        print('[Checkpoint] Unexpected keys:')
        for key in msg.unexpected_keys:
            print(f'  {key}')

    model = model.to(device)
    model.eval()

    return model, cfg


def build_inference_pipeline(cfg):
    pipeline_cfg = []

    for transform in cfg.val_pipeline:
        transform = dict(transform)
        transform_type = transform.get('type')

        if transform_type == 'LoadAnnotations':
            continue

        pipeline_cfg.append(transform)

    return Compose(pipeline_cfg)


@torch.inference_mode()
def infer_prediction(model, data, device):
    inputs = data['inputs']

    if inputs.dim() == 3:
        inputs = inputs.unsqueeze(0)

    inputs = inputs.to(device, non_blocking=True)

    outputs, domain_id = model(inputs, return_domain=True)

    if isinstance(outputs, (list, tuple)):
        outputs = outputs[0]

    if outputs.dim() != 4:
        raise RuntimeError(f'Unexpected model output shape: {tuple(outputs.shape)}')

    outputs = F.interpolate(outputs, size=(1024, 1024), mode='bilinear', align_corners=False)

    pred_mask = torch.argmax(outputs, dim=1)[0].cpu().numpy().astype(np.uint8)

    domain_id = domain_id[0].item()

    return pred_mask, domain_id


def load_mask(mask_path):
    mask = np.array(Image.open(mask_path))

    if mask.ndim == 3:
        mask = mask[..., 0]

    return mask.astype(np.uint8)


def colorize_mask(mask):
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)

    for class_id, color in CLASS_COLORS.items():
        color_mask[mask == class_id] = color

    return color_mask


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


def print_iou_result(ious, class_ids, title='DPSF-Net test Result'):
    print('\n' + '=' * 80)
    print(title)
    print('=' * 80)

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

    print('=' * 80)


def print_domain_result(domain_total, domain_correct):
    total_samples = domain_total['uvdd_gt'] + domain_total['loveda_gt']
    correct_routing = domain_correct['uvdd'] + domain_correct['loveda']

    uvdd_total = domain_total['uvdd_gt']
    loveda_total = domain_total['loveda_gt']

    uvdd_correct = domain_correct['uvdd']
    loveda_correct = domain_correct['loveda']

    domain_accuracy = correct_routing / total_samples if total_samples > 0 else 0.0

    print('=' * 80)
    print('DPSF-Net Domain Routing Result')
    print('=' * 80)
    print(f'  Total samples     : {total_samples}')
    print(f'  UVDD routed       : {domain_total["uvdd"]}')
    print(f'  LoveDA routed     : {domain_total["loveda"]}')
    print(f'  Correct routing   : {correct_routing}')
    print(f'  Domain Accuracy   : {domain_accuracy * 100:.4f}%')
    print()
    print(f'  UVDD correct      : {uvdd_correct}/{uvdd_total}')
    print(f'  LoveDA correct    : {loveda_correct}/{loveda_total}')


def main():
    json_path = Path('submit/domain_labels_test.json')
    config_path = Path('submit/dpsf_net_config.py')
    checkpoint_path = Path('submit/output/DPSFNet.pth')

    mask_dir = Path('cheater/TestOrganized/masks')
    vis_pdf = Path('submit/output/DPSF-Net-test.pdf')

    print('=' * 80)
    print('  DPSF-Net | Full test | Domain Routing Inference')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  Checkpoint      : {checkpoint_path}')
    print(f'  GT mask dir     : {mask_dir}')
    print(f'  Visualization   : {vis_pdf}')
    print(f'  Splits          : {TEST_SPLITS}')
    print(f'  Domain          : AUTO')
    print(f'  Rerank          : DISABLED')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'DPSF-Net checkpoint not found: {checkpoint_path}')

    if not mask_dir.exists():
        raise FileNotFoundError(f'GT mask directory not found: {mask_dir}')

    samples = load_samples_from_json(json_path, TEST_SPLITS)

    if not samples:
        raise RuntimeError('No test samples found.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'[Model] Loading DPSF-Net on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building inference pipeline...')
    pipeline = build_inference_pipeline(cfg)

    confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    domain_confusion = {
        'uvdd': np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64),
        'loveda': np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    }

    domain_total = {
        'uvdd': 0,
        'loveda': 0,
        'uvdd_gt': 0,
        'loveda_gt': 0
    }

    domain_correct = {
        'uvdd': 0,
        'loveda': 0
    }

    evaluated = 0
    skipped = 0

    total_start = time.perf_counter()
    model_time = 0.0

    print()
    print('=' * 80)
    print('  Full test DPSF-Net Inference')
    print('=' * 80)

    with PdfPages(vis_pdf) as pdf:
        fig = None
        axes = None
        name_axes = None
        label_axes = None

        for index, sample in enumerate(tqdm(samples, desc='DPSF-Net inference')):
            image_path = Path(sample['image'])
            gt_domain = sample['domain']

            if gt_domain not in ['uvdd', 'loveda']:
                raise RuntimeError(f'Unknown domain: {gt_domain}')

            data = pipeline({'img_path': str(image_path)})

            model_start = time.perf_counter()

            pred_mask, domain_id = infer_prediction(model, data, device)

            if device.type == 'cuda':
                torch.cuda.synchronize()

            model_time += time.perf_counter() - model_start

            pred_domain = 'uvdd' if domain_id == 0 else 'loveda'

            domain_total[pred_domain] += 1
            domain_total[f'{gt_domain}_gt'] += 1

            if pred_domain == gt_domain:
                domain_correct[pred_domain] += 1

            mask_path = mask_dir / image_path.name

            if not mask_path.exists():
                print(f'[WARN] GT mask not found: {mask_path}')
                skipped += 1
                continue

            gt_mask = load_mask(mask_path)

            if gt_mask.shape != pred_mask.shape:
                raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, prediction={pred_mask.shape}')

            calculate_pixel_confusion(confusion, gt_mask, pred_mask)
            calculate_pixel_confusion(domain_confusion[gt_domain], gt_mask, pred_mask)

            if evaluated % 4 == 0:
                if fig is not None:
                    pdf.savefig(fig)
                    plt.close(fig)

                fig = plt.figure(figsize=(15, 20))

                grid = fig.add_gridspec(
                    12, 3, left=0.05, right=0.95, top=0.97, bottom=0.03, 
                    wspace=0.08, hspace=0.00, height_ratios=[0.5, 3.0, 0.5] * 4
                )

                axes = np.empty((4, 3), dtype=object)
                name_axes = np.empty(4, dtype=object)
                label_axes = np.empty(4, dtype=object)

                for row in range(4):
                    name_axes[row] = fig.add_subplot(grid[row * 3, :])
                    axes[row, 0] = fig.add_subplot(grid[row * 3 + 1, 0])
                    axes[row, 1] = fig.add_subplot(grid[row * 3 + 1, 1])
                    axes[row, 2] = fig.add_subplot(grid[row * 3 + 1, 2])
                    label_axes[row] = fig.add_subplot(grid[row * 3 + 2, :])

                    name_axes[row].axis('off')
                    label_axes[row].axis('off')

                    for col in range(3):
                        axes[row, col].axis('off')

            row = evaluated % 4

            image = Image.open(image_path).convert('RGB')
            gt_color = Image.fromarray(colorize_mask(gt_mask))
            pred_color = Image.fromarray(colorize_mask(pred_mask))

            axes[row, 0].imshow(image)
            axes[row, 1].imshow(gt_color)
            axes[row, 2].imshow(pred_color)

            name_axes[row].text(1 / 2, 1 / 2, image_path.name, fontsize=18, ha='center', va='center')

            label_axes[row].text(1 / 6, 1 / 2, 'Org', fontsize=15, ha='center', va='center')
            label_axes[row].text(1 / 2, 1 / 2, 'GT', fontsize=15, ha='center', va='center')
            label_axes[row].text(5 / 6, 1 / 2, 'Pred', fontsize=15, ha='center', va='center')

            for col in range(3):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])

            evaluated += 1

        if fig is not None:
            pdf.savefig(fig)
            plt.close(fig)

    total_time = time.perf_counter() - total_start

    ious = calculate_global_iou(confusion, EVAL_CLASSES)
    uvdd_ious = calculate_global_iou(domain_confusion['uvdd'], EVAL_CLASSES)
    loveda_ious = calculate_global_iou(domain_confusion['loveda'], EVAL_CLASSES)

    print()
    print('=' * 80)
    print('  Inference Time')
    print('=' * 80)
    print(f'  Evaluated samples : {evaluated}')
    print(f'  Skipped samples   : {skipped}')
    print(f'  Total time        : {total_time:.3f} s')
    print(f'  DPSF total      : {model_time:.3f} s')

    if evaluated > 0:
        print(f'  DPSF / image    : {model_time / evaluated:.4f} s')
        print(f'  Total / image     : {total_time / evaluated:.4f} s')

    print('=' * 80)

    print_domain_result(domain_total, domain_correct)

    print()
    print(f'[Result] JSON samples : {len(samples)}')
    print(f'[Result] Evaluated    : {evaluated}')
    print(f'[Result] Skipped      : {skipped}')
    print(f'[Result] Visualization: {vis_pdf}')

    print_iou_result(ious, EVAL_CLASSES, 'DPSF-Net test Overall Result')
    print_iou_result(uvdd_ious, EVAL_CLASSES, 'DPSF-Net UVDD Result')
    print_iou_result(loveda_ious, EVAL_CLASSES, 'DPSF-Net LoveDA Result')


if __name__ == '__main__':
    main()
    