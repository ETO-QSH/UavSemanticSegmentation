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
import UVDD.unl_uvdd_train

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint

from mmseg.utils import register_all_modules

from extract_dpsf_net import XGBRerankFast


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
XGB_CLASSES = [1, 2, 3, 4, 6, 8]
FULL_NUM_CLASSES = 9
IGNORE_INDEX = 0

FILTER_DOMAIN = 0
TEST_SPLIT = 'test-2'

SPEED_TEST_SAMPLES = 10


def load_samples_from_json(json_path, split='test-2', domain_filter=0):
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

    samples = samples[:100]
    print(f"[JSON] split='{split}' domain='{domain_filter}' | {len(samples)} samples")

    return samples


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    model = UVDD.unl_uvdd_train.MODELS.build(cfg.model)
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

    xgb_input = probability[:, :, XGB_CLASSES].reshape(-1, len(XGB_CLASSES))
    xgb_input = torch.from_numpy(xgb_input).to(device=device, dtype=torch.float32).reshape(1, h * w, len(XGB_CLASSES))

    return xgb_input, h, w


@torch.inference_mode()
def infer_xgb_fast(xgb_fast, xgb_input, h, w):
    pred = xgb_fast(xgb_input)
    pred = torch.tensor(XGB_CLASSES, device=pred.device, dtype=torch.long)[pred.long()]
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
    json_path = Path('submit/domain_labels_test.json')
    config_path = Path('submit/UVDD/unl_uvdd_config.py')
    checkpoint_path = Path('submit/work_dirs/upernet_swin_uvdd/best_uvdd_mIoU_epoch_36.pth')
    xgb_pth_path = Path('submit/work_dirs/rerank_xgboost/uvdd/xgb_rerank_uvdd.pth')
    mask_dir = Path('cheater/TestOrganized/masks')

    print('=' * 80)
    print('  UPerNet-Swin-L + XGB-Fast | UVDD test-2')
    print('=' * 80)
    print(f'  JSON            : {json_path}')
    print(f'  Config          : {config_path}')
    print(f'  UVDD checkpoint : {checkpoint_path}')
    print(f'  XGB checkpoint  : {xgb_pth_path}')
    print(f'  GT mask dir     : {mask_dir}')
    print(f'  Split           : {TEST_SPLIT}')
    print(f'  Domain          : uvdd')
    print(f'  XGB classes     : {XGB_CLASSES}')
    print(f'  Speed test      : first {SPEED_TEST_SAMPLES} samples')
    print(f'  Full inference  : after speed/accuracy validation')
    print('=' * 80)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON file not found: {json_path}')

    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')

    if not checkpoint_path.exists():
        raise FileNotFoundError(f'UVDD checkpoint not found: {checkpoint_path}')

    if not xgb_pth_path.exists():
        raise FileNotFoundError(f'XGB checkpoint not found: {xgb_pth_path}')

    if not mask_dir.exists():
        raise FileNotFoundError(f'GT mask directory not found: {mask_dir}')

    samples = load_samples_from_json(json_path, TEST_SPLIT, FILTER_DOMAIN)

    if not samples:
        raise RuntimeError('No test-2 UVDD samples found.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f'[Model] Loading UPerNet-Swin-L on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building inference pipeline...')
    pipeline = build_inference_pipeline(cfg)

    print('[XGB] Loading XGBRerankFast...')
    xgb_model_fast = XGBRerankFast(str(xgb_pth_path), chunk_size=65536).to(device)
    xgb_model_fast.eval()

    print(f'[XGB] features       = {xgb_model_fast.num_features}')
    print(f'[XGB] classes        = {xgb_model_fast.num_classes}')
    print(f'[XGB] trees          = {xgb_model_fast.num_trees}')
    print(f'[XGB] trees/class    = {xgb_model_fast.trees_per_class}')
    print(f'[XGB] max depth      = {xgb_model_fast.max_depth}')
    print(f'[XGB] chunk size     = {xgb_model_fast.chunk_size}')

    if xgb_model_fast.num_features != len(XGB_CLASSES):
        raise RuntimeError(f'XGB feature count mismatch: model={xgb_model_fast.num_features}, expected={len(XGB_CLASSES)}')

    if xgb_model_fast.num_classes != len(XGB_CLASSES):
        raise RuntimeError(f'XGB class count mismatch: model={xgb_model_fast.num_classes}, expected={len(XGB_CLASSES)}')

    print('[XGB] Warmup...')
    warmup = torch.rand(1, xgb_model_fast.chunk_size + 123, xgb_model_fast.num_features, device=device)
    _ = xgb_model_fast(warmup)
    torch.cuda.synchronize() if device.type == 'cuda' else None

    # =========================================================================
    # 1. Speed + Accuracy Verification
    # =========================================================================

    verify_samples = min(SPEED_TEST_SAMPLES, len(samples))

    print()
    print('=' * 80)
    print(f'  Step 1 | Speed + Accuracy Verification | {verify_samples} samples')
    print('=' * 80)

    confusion_verify_uvdd = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    confusion_verify_fast = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    verify_uvdd_time = 0.0
    verify_xgb_fast_time = 0.0

    verify_evaluated = 0
    verify_skipped = 0

    for index in tqdm(range(verify_samples), desc='Verification'):
        sample = samples[index]
        image_path = Path(sample['image'])

        data = pipeline({'img_path': str(image_path)})

        # ---------------------------------------------------------------------
        # UPerNet-Swin-L
        # ---------------------------------------------------------------------

        uvdd_start = time.perf_counter()

        probability = infer_probability(model, data, device)

        torch.cuda.synchronize() if device.type == 'cuda' else None

        uvdd_elapsed = time.perf_counter() - uvdd_start

        uvdd_pred_mask = np.argmax(probability, axis=-1).astype(np.uint8)

        # ---------------------------------------------------------------------
        # XGB Fast
        # ---------------------------------------------------------------------

        xgb_input, h, w = prepare_xgb_input(probability, device)

        xgb_fast_start = time.perf_counter()

        pred_mask_fast = infer_xgb_fast(xgb_model_fast, xgb_input, h, w)

        torch.cuda.synchronize() if device.type == 'cuda' else None

        xgb_fast_elapsed = time.perf_counter() - xgb_fast_start

        verify_uvdd_time += uvdd_elapsed
        verify_xgb_fast_time += xgb_fast_elapsed

        # ---------------------------------------------------------------------
        # GT
        # ---------------------------------------------------------------------

        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            print(f'[WARN] GT mask not found: {mask_path}')
            verify_skipped += 1
            continue

        pred_mask_fast = pred_mask_fast.cpu().numpy().astype(np.uint8)

        gt_mask = load_mask(mask_path)

        if gt_mask.shape != uvdd_pred_mask.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, UVDD={uvdd_pred_mask.shape}')

        if gt_mask.shape != pred_mask_fast.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, XGB-Fast={pred_mask_fast.shape}')

        calculate_pixel_confusion(confusion_verify_uvdd, gt_mask, uvdd_pred_mask)
        calculate_pixel_confusion(confusion_verify_fast, gt_mask, pred_mask_fast)

        verify_evaluated += 1

    verify_ious_uvdd = calculate_global_iou(confusion_verify_uvdd, EVAL_CLASSES)
    verify_ious_fast = calculate_global_iou(confusion_verify_fast, EVAL_CLASSES)

    verify_miou_uvdd = np.mean(list(verify_ious_uvdd.values())) if verify_ious_uvdd else 0.0
    verify_miou_fast = np.mean(list(verify_ious_fast.values())) if verify_ious_fast else 0.0

    print()
    print('=' * 80)
    print('  Step 1 Result | Speed')
    print('=' * 80)
    print(f'  Samples            : {verify_samples}')
    print(f'  UVDD total         : {verify_uvdd_time:.3f} s')
    print(f'  XGB-Fast total     : {verify_xgb_fast_time:.3f} s')
    print(f'  UVDD / image       : {verify_uvdd_time / verify_samples:.4f} s')
    print(f'  XGB-Fast / image   : {verify_xgb_fast_time / verify_samples:.4f} s')

    if verify_xgb_fast_time > 0:
        print(f'  UVDD / XGB-Fast     : {verify_uvdd_time / verify_xgb_fast_time:.2f}x')

    print('=' * 80)

    print()
    print('=' * 80)
    print('  Step 1 Result | Accuracy')
    print('=' * 80)
    print(f'  Evaluated          : {verify_evaluated}')
    print(f'  Skipped            : {verify_skipped}')
    print(f'  Raw UVDD mIoU      : {verify_miou_uvdd * 100:.4f}%')
    print(f'  XGB-Fast mIoU      : {verify_miou_fast * 100:.4f}%')
    print(f'  Improvement        : {(verify_miou_fast - verify_miou_uvdd) * 100:+.4f}%')
    print('=' * 80)

    print_iou_result(verify_ious_uvdd, EVAL_CLASSES, 'Verification | Raw UPerNet-Swin-L')
    print_iou_result(verify_ious_fast, EVAL_CLASSES, 'Verification | XGB-Fast')

    # =========================================================================
    # 2. Full Inference
    # =========================================================================

    print()
    print('=' * 80)
    print(f'  Step 2 | Full Test-2 Inference | {len(samples)} samples')
    print('=' * 80)
    print('  UPerNet-Swin-L : ENABLED')
    print('  XGB-Fast       : ENABLED')
    print('=' * 80)

    confusion_uvdd = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)
    confusion_fast = np.zeros((FULL_NUM_CLASSES, FULL_NUM_CLASSES), dtype=np.int64)

    evaluated = 0
    skipped = 0

    total_start = time.perf_counter()

    for sample in tqdm(samples, desc='Full UVDD + XGB-Fast inference'):
        image_path = Path(sample['image'])

        data = pipeline({'img_path': str(image_path)})

        probability = infer_probability(model, data, device)

        uvdd_pred_mask = np.argmax(probability, axis=-1).astype(np.uint8)

        xgb_input, h, w = prepare_xgb_input(probability, device)

        pred_mask_fast = infer_xgb_fast(xgb_model_fast, xgb_input, h, w)

        pred_mask_fast = pred_mask_fast.cpu().numpy().astype(np.uint8)

        mask_path = mask_dir / image_path.name

        if not mask_path.exists():
            print(f'[WARN] GT mask not found: {mask_path}')
            skipped += 1
            continue

        gt_mask = load_mask(mask_path)

        if gt_mask.shape != uvdd_pred_mask.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, UVDD={uvdd_pred_mask.shape}')

        if gt_mask.shape != pred_mask_fast.shape:
            raise ValueError(f'Shape mismatch for {image_path.name}: GT={gt_mask.shape}, XGB-Fast={pred_mask_fast.shape}')

        calculate_pixel_confusion(confusion_uvdd, gt_mask, uvdd_pred_mask)
        calculate_pixel_confusion(confusion_fast, gt_mask, pred_mask_fast)

        evaluated += 1

    total_time = time.perf_counter() - total_start

    ious_uvdd = calculate_global_iou(confusion_uvdd, EVAL_CLASSES)
    ious_fast = calculate_global_iou(confusion_fast, EVAL_CLASSES)

    miou_uvdd = np.mean(list(ious_uvdd.values())) if ious_uvdd else 0.0
    miou_fast = np.mean(list(ious_fast.values())) if ious_fast else 0.0

    print()
    print('=' * 80)
    print('  Step 2 Result | Full Test-2 Evaluation')
    print('=' * 80)
    print(f'  JSON samples    : {len(samples)}')
    print(f'  Evaluated       : {evaluated}')
    print(f'  Skipped         : {skipped}')
    print(f'  Total time      : {total_time:.3f} s')

    if evaluated > 0:
        print(f'  Total / image   : {total_time / evaluated:.4f} s')

    print('=' * 80)

    print_iou_result(ious_uvdd, EVAL_CLASSES, 'Full Test-2 | Raw UPerNet-Swin-L')
    print_iou_result(ious_fast, EVAL_CLASSES, 'Full Test-2 | XGB RerankFast')

    print()
    print('=' * 80)
    print('  Final UVDD vs XGB-Fast')
    print('=' * 80)
    print(f'  UVDD mIoU     : {miou_uvdd * 100:.4f}%')
    print(f'  XGB-Fast mIoU : {miou_fast * 100:.4f}%')
    print(f'  Improvement   : {(miou_fast - miou_uvdd) * 100:+.4f}%')
    print('=' * 80)


if __name__ == '__main__':
    main()
