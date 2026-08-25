#!/usr/bin/env python3
"""
Domain Classifier 独立推理脚本
对 domain_labels.json 中的全部样本进行推理，输出每张图的 domain 预测结果。

用法：
    python infer_domain.py         --config configs/domain_b5.py         --checkpoint work_dirs/domain_b5/best_domain_accuracy_epoch_4.pth         --json domain_labels.json         --out domain_inference_results.json         --csv domain_inference_results.csv         --device cuda:0
"""

import argparse
import json
import csv
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm

from mmengine.config import Config
from mmengine.runner import load_checkpoint
from mmseg.utils import register_all_modules
from mmengine.registry import init_default_scope


def build_model_from_cfg(cfg):
    """从 config 构建 DomainClsModel."""
    from mmengine.registry import MODELS
    from mmseg.registry import MODELS as SEG_MODELS

    register_all_modules()
    init_default_scope('mmseg')

    # 构建 data_preprocessor（注意 pop 掉 type）
    data_preprocessor = None
    if hasattr(cfg.model, 'data_preprocessor'):
        dp_cfg = dict(cfg.model.data_preprocessor)
        dp_cfg.pop('type', None)
        from mmseg.models import SegDataPreProcessor
        data_preprocessor = SegDataPreProcessor(**dp_cfg)

    # 构建 backbone
    backbone = SEG_MODELS.build(cfg.model.backbone)

    # 构建 decode_head
    decode_head = SEG_MODELS.build(cfg.model.decode_head)

    # 构建模型
    model = SEG_MODELS.build(dict(
        type='DomainClsModel',
        backbone=backbone,
        decode_head=decode_head,
        data_preprocessor=data_preprocessor,
    ))
    return model


def _to_numpy(val):
    """兼容 tensor / list / numpy 的转换，squeeze 多余维度."""
    if isinstance(val, torch.Tensor):
        val = val.cpu().numpy()
    val = np.array(val, dtype=np.float32)
    while val.ndim > 1:
        val = val.squeeze()
    return val


def preprocess_image(img_path, data_preprocessor, device):
    """单图预处理，对齐训练时的变换."""
    img = Image.open(img_path).convert('RGB')

    # Resize to 512x512
    img = img.resize((512, 512), Image.BILINEAR)

    img_np = np.array(img, dtype=np.float32)

    # BGR -> RGB
    if getattr(data_preprocessor, 'bgr_to_rgb', False):
        img_np = img_np[:, :, ::-1]

    # Normalize（确保 mean/std 是 (3,) 广播到 (H,W,3)）
    mean = _to_numpy(data_preprocessor.mean)
    std = _to_numpy(data_preprocessor.std)
    img_np = (img_np - mean) / std

    # HWC -> CHW
    img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0)

    # Pad to 32 的倍数
    h, w = img_tensor.shape[-2:]
    pad_h = ((h + 31) // 32) * 32 - h
    pad_w = ((w + 31) // 32) * 32 - w
    if pad_h > 0 or pad_w > 0:
        img_tensor = torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h), value=0)

    return img_tensor.to(device), (h, w)


def main():
    parser = argparse.ArgumentParser(description="Domain Classifier 全集推理")
    parser.add_argument("--config", type=str, default="domain/domain_b5.py")
    parser.add_argument("--checkpoint", type=str, default="domain/work_dirs/domain_b5/best_domain_accuracy_epoch_6.pth")
    parser.add_argument("--json", type=str, default="domain/domain_labels.json")
    parser.add_argument("--out", type=str, default="domain/domain_inference_results.json", help="输出 JSON")
    parser.add_argument("--csv", type=str, default="domain/domain_inference_results.csv", help="输出 CSV")
    parser.add_argument("--device", type=str, default="cuda:0", help="推理设备")
    parser.add_argument("--batch-size", type=int, default=4, help="推理 batch size")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[INFO] 使用设备: {device}")

    # 1. 加载 config
    cfg = Config.fromfile(args.config)

    # 2. 构建模型
    print("[INFO] 构建模型...")
    model = build_model_from_cfg(cfg)
    model = model.to(device)
    model.eval()

    # 3. 加载权重
    print(f"[INFO] 加载 checkpoint: {args.checkpoint}")
    load_checkpoint(model, args.checkpoint, map_location=device.type)

    # 4. 读取 JSON
    print(f"[INFO] 读取标注: {args.json}")
    with open(args.json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_samples = data.get('samples', [])
    print(f"[INFO] 总样本数: {len(all_samples)}")

    # 5. 推理
    results = []
    correct = 0
    uav_correct = 0
    loveda_correct = 0
    uav_total = 0
    loveda_total = 0

    data_preprocessor = model.data_preprocessor

    for i in tqdm(range(0, len(all_samples), args.batch_size), desc="推理中"):
        batch_samples = all_samples[i:i + args.batch_size]

        batch_imgs = []
        for s in batch_samples:
            img_tensor, _ = preprocess_image(s['img_path'], data_preprocessor, device)
            batch_imgs.append(img_tensor)

        # 拼 batch
        if len(batch_imgs) == 1:
            batch_input = batch_imgs[0]
        else:
            max_h = max(t.shape[-2] for t in batch_imgs)
            max_w = max(t.shape[-1] for t in batch_imgs)
            padded = []
            for t in batch_imgs:
                pad_h = max_h - t.shape[-2]
                pad_w = max_w - t.shape[-1]
                if pad_h > 0 or pad_w > 0:
                    t = torch.nn.functional.pad(t, (0, pad_w, 0, pad_h), value=0)
                padded.append(t)
            batch_input = torch.cat(padded, dim=0)

        with torch.no_grad():
            logits = model(batch_input, mode='tensor')
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

        for j, s in enumerate(batch_samples):
            gt_domain = s['domain']
            pred_domain = preds[j].cpu().item()
            pred_prob = probs[j].cpu().numpy()

            is_correct = (pred_domain == gt_domain)
            correct += int(is_correct)

            if gt_domain == 0:
                uav_total += 1
                uav_correct += int(is_correct)
            else:
                loveda_total += 1
                loveda_correct += int(is_correct)

            results.append({
                'basename': s['basename'],
                'img_path': s['img_path'],
                'split': s['split'],
                'gt_domain_name': s['domain_name'],
                'pred_domain_name': 'UDD+VDD' if pred_domain == 0 else 'LoveDA',
                'prob_uav': float(pred_prob[0]),
                'prob_loveda': float(pred_prob[1]),
                'confidence': float(pred_prob[pred_domain]),
                'correct': bool(is_correct),
            })

    # 6. 统计
    total = len(all_samples)
    acc = correct / total if total > 0 else 0.0
    uav_acc = uav_correct / uav_total if uav_total > 0 else 0.0
    loveda_acc = loveda_correct / loveda_total if loveda_total > 0 else 0.0

    print("\n" + "=" * 60)
    print("  推理结果统计")
    print("=" * 60)
    print(f"  总样本:     {total}")
    print(f"  整体准确率: {acc:.4f} ({correct}/{total})")
    print(f"  UAV 准确率: {uav_acc:.4f} ({uav_correct}/{uav_total})")
    print(f"  LoveDA准确率: {loveda_acc:.4f} ({loveda_correct}/{loveda_total})")
    print("=" * 60)

    # 7. 错误样本
    errors = [r for r in results if not r['correct']]
    if errors:
        print(f"\n[INFO] 错误样本共 {len(errors)} 个:")
        for e in errors:
            print(f"  {e['basename']} | split={e['split']} | "
                  f"GT={e['gt_domain_name']} | Pred={e['pred_domain_name']} | "
                  f"conf={e['confidence']:.4f}")
    else:
        print("\n[INFO] 完美！没有错误样本。")

    # 8. 保存 JSON
    output_data = {
        'meta': {
            'config': args.config,
            'checkpoint': args.checkpoint,
            'total_samples': total,
            'accuracy': acc,
            'uav_accuracy': uav_acc,
            'loveda_accuracy': loveda_acc,
            'error_count': len(errors),
        },
        'results': results,
        'errors': errors,
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] JSON 已保存: {args.out}")

    # 9. 保存 CSV（只保留 fieldnames 里的字段）
    csv_fieldnames = [
        'basename', 'split', 'gt_domain_name', 'pred_domain_name',
        'prob_uav', 'prob_loveda', 'confidence', 'correct', 'img_path'
    ]
    with open(args.csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        # 过滤掉不在 fieldnames 里的字段
        csv_rows = [{k: r[k] for k in csv_fieldnames} for r in results]
        writer.writerows(csv_rows)
    print(f"[INFO] CSV 已保存: {args.csv}")


if __name__ == "__main__":
    import mmcv
    mmcv.__version__ = '2.0.0'
    main()