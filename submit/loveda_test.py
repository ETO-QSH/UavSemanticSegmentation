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
from extract_dpsf_net import XGBRerank, XGBRerankFast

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

    cfg.model.ddpm.checkpoint = "submit/work_dirs/ddpm_pretrained/best_loveda_mIoU_epoch_14.pth"

    model = ddpm_sf5_train.MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location='cpu')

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
def infer_probability(model, data, device):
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

    probability = F.softmax(outputs.float(), dim=1)

    return probability[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def prepare_xgb_input(probability, device):
    if probability.shape[-1] != FULL_NUM_CLASSES:
        raise ValueError(f'Expected 9-class probability, got {probability.shape}')

    h, w = probability.shape[:2]

    xgb_input = probability[:, :, 1:8].reshape(-1, 7)
    xgb_input = torch.from_numpy(xgb_input).to(device=device, dtype=torch.float32).reshape(1, h * w, 7)

    return xgb_input, h, w


@torch.inference_mode()
def infer_xgb(xgb_model, xgb_input, h, w):
    probability = xgb_model(xgb_input)
    pred = torch.argmax(probability, dim=-1) + 1
    pred = pred.reshape(h, w)

    return probability, pred


@torch.inference_mode()
def infer_xgb_fast(xgb_fast, xgb_input, h, w):
    pred = xgb_fast(xgb_input) + 1
    pred = pred.reshape(h, w)

    return pred


def load_mask(mask_path):
    mask = np.array(Image.open(mask_path))

    if mask.ndim == 3:
        mask = mask[..., 0]

    return mask.astype(np.uint8)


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


def print_iou_result(ious, class_ids, title):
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


def main():
    json_path = Path('submit/domain_labels.json')
    config_path = Path('submit/Loveda/ddpm_sf5_config.py')
    checkpoint_path = Path('submit/work_dirs/ddpm_sf5_loveda/best_loveda_mIoU_epoch_16.pth')
    xgb_pth_path = Path('submit/work_dirs/rerank_xgboost/loveda/xgb_rerank_loveda.pth')
    mask_dir = Path('cheater/TestOrganized/masks')

    print('=' * 80)
    print('  DDPM-SegFormer Epoch 16 + XGB Rerank | LoveDA test-2')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  DDPM checkpoint : {checkpoint_path}')
    print(f'  XGB checkpoint  : {xgb_pth_path}')
    print(f'  GT mask dir     : {mask_dir}')
    print(f'  Split           : {TEST_SPLIT}')
    print(f'  Domain          : loveda')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'DDPM-SegFormer checkpoint not found: {checkpoint_path}')

    if not xgb_pth_path.exists():
        raise FileNotFoundError(f'XGB checkpoint not found: {xgb_pth_path}')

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

    print('[XGB] Loading XGBRerank (original)...')
    xgb_model = XGBRerank(str(xgb_pth_path), chunk_size=65536).to(device)
    xgb_model.eval()

    print('[XGB] Loading XGBRerankFast (flattened)...')
    xgb_model_fast = XGBRerankFast(str(xgb_pth_path), chunk_size=65536).to(device)
    xgb_model_fast.eval()

    print(f'[XGB] features       = {xgb_model.num_features}')
    print(f'[XGB] classes        = {xgb_model.num_classes}')
    print(f'[XGB] trees          = {xgb_model.num_trees}')
    print(f'[XGB] trees/class    = {xgb_model.trees_per_class}')
    print(f'[XGB] max depth      = {xgb_model.max_depth}')
    print(f'[XGB] chunk size     = {xgb_model.chunk_size}')

    print('[XGB] Warmup...')
    warmup = torch.rand(1, xgb_model.chunk_size + 123, xgb_model.num_features, device=device)
    _ = xgb_model(warmup)
    _ = xgb_model_fast(warmup)
    torch.cuda.synchronize() if device.type == 'cuda' else None

    confusion = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    confusion_fast = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    evaluated = 0
    skipped = 0
    mismatch_pixels = 0
    bitwise_checked = False

    total_start = time.perf_counter()
    ddpm_time = 0.0
    xgb_time = 0.0
    xgb_fast_time = 0.0

    print()
    print('=' * 80)
    print('  Full Test-2 Inference')
    print('=' * 80)

    for sample in tqdm(samples[:10], desc='DDPM + XGB inference'):
        image_path = Path(sample['image'])

        data = pipeline({'img_path': str(image_path)})

        ddpm_start = time.perf_counter()
        probability = infer_probability(model, data, device)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        ddpm_time += time.perf_counter() - ddpm_start

        xgb_input, h, w = prepare_xgb_input(probability, device)

        xgb_start = time.perf_counter()
        _, pred_mask = infer_xgb(xgb_model, xgb_input, h, w)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        xgb_time += time.perf_counter() - xgb_start

        xgb_fast_start = time.perf_counter()
        pred_mask_fast = infer_xgb_fast(xgb_model_fast, xgb_input, h, w)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        xgb_fast_time += time.perf_counter() - xgb_fast_start

        if not bitwise_checked:
            logits_old = xgb_model._predict_chunk(xgb_input.reshape(-1, xgb_model.num_features))
            logits_new = xgb_model_fast._predict_chunk(xgb_input.reshape(-1, xgb_model_fast.num_features))
            print(f'\n[CHECK] logits bitwise equal: {torch.equal(logits_old, logits_new)}')
            bitwise_checked = True

        mismatch_pixels += (pred_mask != pred_mask_fast).sum().item()

        pred_mask = pred_mask.cpu().numpy().astype(np.uint8)
        pred_mask_fast = pred_mask_fast.cpu().numpy().astype(np.uint8)

        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            print(f'[WARN] GT mask not found: {mask_path}')
            skipped += 1
            continue

        gt_mask = load_mask(mask_path)

        if gt_mask.shape != pred_mask.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, prediction={pred_mask.shape}')

        calculate_pixel_confusion(confusion, gt_mask, pred_mask)
        calculate_pixel_confusion(confusion_fast, gt_mask, pred_mask_fast)

        evaluated += 1

    total_time = time.perf_counter() - total_start

    ious = calculate_global_iou(confusion, EVAL_CLASSES)
    ious_fast = calculate_global_iou(confusion_fast, EVAL_CLASSES)

    print()
    print('=' * 80)
    print('  Inference Time')
    print('=' * 80)
    print(f'  Evaluated samples : {evaluated}')
    print(f'  Skipped samples   : {skipped}')
    print(f'  Total time        : {total_time:.3f} s')
    print(f'  DDPM total        : {ddpm_time:.3f} s')
    print(f'  XGB total         : {xgb_time:.3f} s')
    print(f'  XGB-Fast total    : {xgb_fast_time:.3f} s')

    if evaluated > 0:
        print(f'  DDPM / image      : {ddpm_time / evaluated:.4f} s')
        print(f'  XGB / image        : {xgb_time / evaluated:.4f} s')
        print(f'  XGB-Fast / image   : {xgb_fast_time / evaluated:.4f} s')
        if xgb_fast_time > 0:
            print(f'  Speedup            : {xgb_time / xgb_fast_time:.2f}x')

    print('=' * 80)

    print()
    print(f'[Result] JSON samples    : {len(samples)}')
    print(f'[Result] Evaluated       : {evaluated}')
    print(f'[Result] Skipped         : {skipped}')
    print(f'[Result] Mismatch pixels : {mismatch_pixels} (old vs fast)')

    print_iou_result(ious, EVAL_CLASSES, 'XGB Rerank (Original) Test-2 LoveDA Result')
    print_iou_result(ious_fast, EVAL_CLASSES, 'XGB RerankFast (Flattened) Test-2 LoveDA Result')


if __name__ == '__main__':
    main()
