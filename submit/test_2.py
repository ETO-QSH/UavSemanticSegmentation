import os
import sys
import json
import time
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'

sys.path.insert(0, 'submit')
from Loveda import ddpm_sf5_train

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint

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

EVAL_CLASSES = [1, 2, 3, 4, 5, 6, 7]
FULL_NUM_CLASSES = 9
IGNORE_INDEX = 0

FILTER_DOMAIN = 1
TEST_SPLIT = 'test-2'

VIS_DIR = Path('submit/visualization')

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


def load_samples_from_json(json_path, split='test-2', domain_filter=1):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []

    domain_map = {
        0: 'uvdd',
        1: 'loveda'
    }

    domain_filter = domain_map.get(domain_filter, domain_filter)

    for s in data.get('samples', []):
        if s.get('split') != split:
            continue
        if domain_filter is not None and s.get('domain') != domain_filter:
            continue

        samples.append({
            'image': s['image'],
            'domain': s['domain']
        })

    print(f"[JSON] split='{split}' domain='{domain_filter}' | {len(samples)} samples")

    return samples


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    cfg.model.ddpm.checkpoint = "submit/work_dirs/ddpm_pretrained/best_noise_loss.pth"

    model = ddpm_sf5_train.MODELS.build(cfg.model)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    ema_state_dict = checkpoint['ema_state_dict']

    ema_state_dict = {
        k[len('module.'):]: v
        for k, v in ema_state_dict.items()
        if k != 'steps' and k.startswith('module.')
    }

    msg = model.load_state_dict(ema_state_dict, strict=True)
    print(f'[EMA] Loaded EMA parameters: {len(ema_state_dict)}')
    print(f'[EMA] Missing keys: {msg.missing_keys}')
    print(f'[EMA] Unexpected keys: {msg.unexpected_keys}')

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

    pred_mask = torch.argmax(outputs, dim=1)[0].cpu().numpy().astype(np.uint8)

    return pred_mask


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


def save_visualization(image_path, gt_mask, pred_mask, output_path):
    image = Image.open(image_path).convert('RGB')
    gt_color = Image.fromarray(colorize_mask(gt_mask))
    pred_color = Image.fromarray(colorize_mask(pred_mask))

    if image.size != gt_color.size:
        gt_color = gt_color.resize(image.size, Image.Resampling.NEAREST)

    if image.size != pred_color.size:
        pred_color = pred_color.resize(image.size, Image.Resampling.NEAREST)

    w, h = image.size

    canvas = Image.new('RGB', (w * 3, h))
    canvas.paste(image, (0, 0))
    canvas.paste(gt_color, (w, 0))
    canvas.paste(pred_color, (w * 2, 0))

    canvas.save(output_path)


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


def print_iou_result(ious, class_ids):
    print('\n' + '=' * 80)
    print('Raw DDPM-SegFormer test-2 LoveDA Result')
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


def main():
    json_path = Path('submit/domain_labels_test.json')
    config_path = Path('submit/Loveda/ddpm_sf5_config.py')
    checkpoint_path = Path('submit/work_dirs/ddpm_sf5_loveda/best_loveda_mIoU_epoch_7.pth')

    mask_dir = Path('cheater/TestOrganized/masks')

    VIS_DIR.mkdir(parents=True, exist_ok=True)

    print('=' * 80)
    print('  DDPM-SegFormer Epoch 16 | Raw Inference | LoveDA test-2')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  DDPM checkpoint : {checkpoint_path}')
    print(f'  GT mask dir     : {mask_dir}')
    print(f'  Visualization   : {VIS_DIR}')
    print(f'  Split           : {TEST_SPLIT}')
    print(f'  Domain          : loveda')
    print(f'  Rerank          : DISABLED')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'DDPM-SegFormer checkpoint not found: {checkpoint_path}')

    if not mask_dir.exists():
        raise FileNotFoundError(f'GT mask directory not found: {mask_dir}')

    samples = load_samples_from_json(json_path, TEST_SPLIT, FILTER_DOMAIN)

    if not samples:
        raise RuntimeError('No test-2 LoveDA samples found.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'[Model] Loading DDPM-SegFormer on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building inference pipeline...')
    pipeline = build_inference_pipeline(cfg)

    confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    evaluated = 0
    skipped = 0

    total_start = time.perf_counter()
    ddpm_time = 0.0

    print()
    print('=' * 80)
    print('  Full test-2 Raw Inference')
    print('=' * 80)

    for index, sample in enumerate(tqdm(samples, desc='Raw DDPM-SegFormer inference')):
        image_path = Path(sample['image'])

        data = pipeline({'img_path': str(image_path)})

        ddpm_start = time.perf_counter()
        pred_mask = infer_prediction(model, data, device)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        ddpm_time += time.perf_counter() - ddpm_start

        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            print(f'[WARN] GT mask not found: {mask_path}')
            skipped += 1
            continue

        gt_mask = load_mask(mask_path)

        if gt_mask.shape != pred_mask.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, prediction={pred_mask.shape}')

        calculate_pixel_confusion(confusion, gt_mask, pred_mask)

        output_path = VIS_DIR / f'{index + 1:02d}_{image_path.stem}_compare.png'
        save_visualization(image_path, gt_mask, pred_mask, output_path)

        evaluated += 1

    total_time = time.perf_counter() - total_start

    ious = calculate_global_iou(confusion, EVAL_CLASSES)

    print()
    print('=' * 80)
    print('  Inference Time')
    print('=' * 80)
    print(f'  Evaluated samples : {evaluated}')
    print(f'  Skipped samples   : {skipped}')
    print(f'  Total time        : {total_time:.3f} s')
    print(f'  DDPM total        : {ddpm_time:.3f} s')

    if evaluated > 0:
        print(f'  DDPM / image      : {ddpm_time / evaluated:.4f} s')
        print(f'  Total / image     : {total_time / evaluated:.4f} s')

    print('=' * 80)

    print()
    print(f'[Result] JSON samples : {len(samples)}')
    print(f'[Result] Evaluated    : {evaluated}')
    print(f'[Result] Skipped      : {skipped}')
    print(f'[Result] Visualization: {VIS_DIR}')

    print_iou_result(ious, EVAL_CLASSES)


if __name__ == '__main__':
    main()