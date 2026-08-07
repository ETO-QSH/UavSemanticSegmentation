"""
数据集拆分脚本 - 将训练集按 85/15 拆分为 MMSeg 标准格式
用法: python scripts/split_data.py [--ratio 0.15] [--seed 42]
"""
import os
import sys
import random
import shutil
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
TRAIN_IMG_DIR = DATASET_DIR / "train" / "images"
TRAIN_MASK_DIR = DATASET_DIR / "train" / "masks"


def create_mmseg_structure():
    dirs = [
        DATASET_DIR / "format" / "img_dir" / "train",
        DATASET_DIR / "format" / "img_dir" / "val",
        DATASET_DIR / "format" / "ann_dir" / "train",
        DATASET_DIR / "format" / "ann_dir" / "val",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def split_dataset(val_ratio=0.15, random_seed=42):
    random.seed(random_seed)

    if not TRAIN_IMG_DIR.exists() or not TRAIN_MASK_DIR.exists():
        print(f"ERROR: 训练数据目录不存在!")
        print(f"  Images: {TRAIN_IMG_DIR} (exists={TRAIN_IMG_DIR.exists()})")
        print(f"  Masks:  {TRAIN_MASK_DIR} (exists={TRAIN_MASK_DIR.exists()})")
        sys.exit(1)

    img_files = sorted([f for f in os.listdir(TRAIN_IMG_DIR) if f.endswith('.png')])
    mask_files = sorted([f for f in os.listdir(TRAIN_MASK_DIR) if f.endswith('.png')])

    assert img_files == mask_files, f"文件名不一致! images={len(img_files)} masks={len(mask_files)}"

    total = len(img_files)
    val_count = int(total * val_ratio)
    train_count = total - val_count

    print(f"=" * 50)
    print(f"  数据集拆分")
    print(f"=" * 50)
    print(f"  总样本数:   {total}")
    print(f"  训练集:     {train_count} ({100-val_ratio*100:.0f}%)")
    print(f"  验证集:     {val_count}  ({val_ratio*100:.0f}%)")
    print(f"  随机种子:   {random_seed}")

    indices = list(range(total))
    random.shuffle(indices)
    val_indices = set(indices[:val_count])

    create_mmseg_structure()
    mmseg_base = DATASET_DIR / "format"
    train_list, val_list = [], []

    for i, fname in enumerate(img_files):
        src_img = TRAIN_IMG_DIR / fname
        src_mask = TRAIN_MASK_DIR / fname
        if i in val_indices:
            dst_img = mmseg_base / "img_dir" / "val" / fname
            dst_mask = mmseg_base / "ann_dir" / "val" / fname
            val_list.append(fname)
        else:
            dst_img = mmseg_base / "img_dir" / "train" / fname
            dst_mask = mmseg_base / "ann_dir" / "train" / fname
            train_list.append(fname)
        try:
            if dst_img.exists(): dst_img.unlink()
            if dst_mask.exists(): dst_mask.unlink()
            os.symlink(src_img, dst_img)
            os.symlink(src_mask, dst_mask)
        except OSError:
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_mask, dst_mask)
        if (i + 1) % 1000 == 0:
            print(f"    已处理 {i+1}/{total}...")

    split_file = ROOT / "scripts" / "split_info.json"
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump({
            "total": total, "train_count": train_count, "val_count": val_count,
            "val_ratio": val_ratio, "random_seed": random_seed,
            "train_files": train_list, "val_files": val_list,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  DONE! 拆分完成")
    print(f"  MMSeg 格式: {mmseg_base}")
    print(f"  拆分信息:   {split_file}")
    return train_list, val_list


def main():
    parser = argparse.ArgumentParser(description="拆分训练集为 train/val")
    parser.add_argument("--ratio", type=float, default=0.15, help="验证集比例 (默认 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认 42)")
    args = parser.parse_args()
    split_dataset(val_ratio=args.ratio, random_seed=args.seed)


if __name__ == "__main__":
    main()
