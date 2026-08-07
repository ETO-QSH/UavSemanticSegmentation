"""
Mask2Former 推理脚本
用法:
    python scripts/inference.py --checkpoint work_dirs/mask2former/best_mIoU.pth --test-dir ../../dataset/test-1/images --output-dir results/test1
"""
import os
import sys
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
import uav_dataset  # noqa: F401

from mmseg.utils import register_all_modules
from mmseg.apis import inference_model, init_model


def validate_submission(result_dir, test_dir):
    """严格校验提交格式"""
    print(f"\n{'='*60}")
    print(f"  提交格式校验")
    print(f"{'='*60}")

    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    errors = []

    for img_name in tqdm(test_images, desc="校验中"):
        pred_path = os.path.join(result_dir, img_name)

        if not os.path.exists(pred_path):
            errors.append(f"缺失: {img_name}")
            continue

        pred = Image.open(pred_path)
        if pred.mode != 'L':
            pred_arr = np.array(pred)
            if len(pred_arr.shape) == 3:
                errors.append(f"非单通道 (shape={pred_arr.shape}): {img_name}")
                continue

        if pred.size != (1024, 1024):
            errors.append(f"尺寸错误 ({pred.size}): {img_name}")
            continue

        pred_arr = np.array(pred)
        if pred_arr.min() < 0 or pred_arr.max() > 8:
            errors.append(f"像素值越界 [{pred_arr.min()}, {pred_arr.max()}]: {img_name}")

    if errors:
        print(f"\n  ERROR: 发现 {len(errors)} 个问题!")
        for e in errors[:20]:
            print(f"    - {e}")
    else:
        print(f"\n  PASS: 全部 {len(test_images)} 张预测图格式正确!")

    return len(errors) == 0


def main():
    parser = argparse.ArgumentParser(description="Mask2Former 推理")
    parser.add_argument("--config", type=str, default=str(PROJECT_DIR / "configs" / "mask2former_swin_l_uav.py"))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    register_all_modules()

    print(f"=" * 60)
    print(f"  Mask2Former 推理")
    print(f"=" * 60)
    print(f"  配置文件: {args.config}")
    print(f"  权重文件: {args.checkpoint}")
    print(f"  测试目录: {args.test_dir}")
    print(f"  输出目录: {args.output_dir}")

    model = init_model(args.config, args.checkpoint, device='cuda:0')

    test_images = sorted([f for f in os.listdir(args.test_dir) if f.endswith('.png')])
    os.makedirs(args.output_dir, exist_ok=True)

    for img_name in tqdm(test_images, desc="推理中"):
        img_path = os.path.join(args.test_dir, img_name)
        result = inference_model(model, img_path)
        pred = result.pred_sem_seg.data.cpu().numpy().astype(np.uint8)
        Image.fromarray(pred).save(os.path.join(args.output_dir, img_name))

    print(f"  完成! 共处理 {len(test_images)} 张 → {args.output_dir}")

    if args.validate:
        validate_submission(args.output_dir, args.test_dir)


if __name__ == "__main__":
    main()
