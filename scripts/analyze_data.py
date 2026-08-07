"""
数据集分析脚本 — 统计类别分布、像素频率、可视化
用法: python scripts/analyze_data.py
"""
import os
import sys
import numpy as np
from PIL import Image
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
TRAIN_IMG_DIR = DATASET_DIR / "train" / "images"
TRAIN_MASK_DIR = DATASET_DIR / "train" / "masks"

LABEL_NAMES = {
    0: "Ignore", 1: "Background", 2: "Building", 3: "Road",
    4: "Water", 5: "Barren", 6: "Vegetation", 7: "Agricultural", 8: "Vehicle",
}
NUM_CLASSES = 9


def analyze_pixel_distribution():
    print("=" * 60)
    print("1. 像素级类别分布统计")
    print("=" * 60)
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total_pixels = 0
    total_images = 0
    mask_files = sorted(os.listdir(TRAIN_MASK_DIR))
    for i, mask_file in enumerate(mask_files):
        mask_path = os.path.join(TRAIN_MASK_DIR, mask_file)
        mask = np.array(Image.open(mask_path))
        total_pixels += mask.size
        total_images += 1
        for c in range(NUM_CLASSES):
            class_pixel_counts[c] += (mask == c).sum()
        if (i + 1) % 500 == 0:
            print(f"  已处理 {i+1}/{len(mask_files)} 张...")

    print(f"\n  总图像数: {total_images}")
    print(f"  总像素数: {total_pixels:,}")
    print(f"\n  {'ID':<5} {'类别':<15} {'像素数':>14} {'占比':>10} {'权重':>10}")
    print(f"  {'-'*54}")
    freq = class_pixel_counts / total_pixels
    freq_sum = np.sum(freq[1:])
    weights = np.zeros(NUM_CLASSES)
    for c in range(1, NUM_CLASSES):
        weights[c] = freq_sum / freq[c] / (NUM_CLASSES - 1)
    weights[0] = 0
    for c in range(NUM_CLASSES):
        ratio = class_pixel_counts[c] / total_pixels * 100
        print(f"  {c:<5} {LABEL_NAMES[c]:<15} {class_pixel_counts[c]:>14,} {ratio:>9.3f}% {weights[c]:>10.4f}")
    return class_pixel_counts, weights


def analyze_image_level_distribution():
    print("\n" + "=" * 60)
    print("2. 图像级类别出现频率统计")
    print("=" * 60)
    class_image_counts = defaultdict(int)
    total_images = 0
    mask_files = sorted(os.listdir(TRAIN_MASK_DIR))
    for mask_file in mask_files:
        mask_path = os.path.join(TRAIN_MASK_DIR, mask_file)
        mask = np.array(Image.open(mask_path))
        total_images += 1
        present_classes = np.unique(mask)
        for c in present_classes:
            if c > 0:
                class_image_counts[c] += 1
    sorted_classes = sorted(class_image_counts.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  总图像数: {total_images}")
    print(f"\n  {'ID':<5} {'类别':<15} {'出现图像数':>12} {'占比':>10}")
    print(f"  {'-'*42}")
    for c, cnt in sorted_classes:
        ratio = cnt / total_images * 100
        bar = "#" * int(ratio / 2)
        print(f"  {c:<5} {LABEL_NAMES[c]:<15} {cnt:>12} {ratio:>8.2f}%  {bar}")
    return class_image_counts


def analyze_per_image_complexity():
    print("\n" + "=" * 60)
    print("3. 单图类别复杂度分析")
    print("=" * 60)
    complexity = defaultdict(int)
    mask_files = sorted(os.listdir(TRAIN_MASK_DIR))
    for mask_file in mask_files:
        mask_path = os.path.join(TRAIN_MASK_DIR, mask_file)
        mask = np.array(Image.open(mask_path))
        n_classes = len(np.unique(mask)) - (1 if 0 in mask else 0)
        complexity[n_classes] += 1
    print(f"\n  {'类别数':<8} {'图像数':>8} {'占比':>10}")
    print(f"  {'-'*28}")
    for k in sorted(complexity.keys()):
        print(f"  {k:<8} {complexity[k]:>8} {complexity[k]/len(mask_files)*100:>9.1f}%")
    avg = sum(k * v for k, v in complexity.items()) / len(mask_files)
    print(f"\n  平均每张图包含类别数: {avg:.2f}")


def analyze_test_set_info():
    print("\n" + "=" * 60)
    print("4. 测试集信息")
    print("=" * 60)
    test1_dir = DATASET_DIR / "test-1" / "images"
    if not test1_dir.exists():
        print("  test-1/images 目录不存在")
        return
    test1_images = sorted(os.listdir(test1_dir))
    print(f"  测试集 1 图像数: {len(test1_images)}")
    sizes = set()
    for img_name in test1_images[:10]:
        img_path = os.path.join(test1_dir, img_name)
        img = Image.open(img_path)
        sizes.add(img.size)
    print(f"  抽样尺寸: {sizes}")
    print(f"  命名格式: {test1_images[0]} ~ {test1_images[-1]}")


def compute_distribution_gap():
    print("\n" + "=" * 60)
    print("5. 训练-测试分布差异 (赛题公布数据)")
    print("=" * 60)
    train_counts = {7: 1192, 4: 2537, 5: 1098, 8: 1846, 0: 415, 1: 6777, 2: 4592, 3: 4367, 6: 6094}
    test_counts  = {7: 1281, 4: 1754, 5: 721,  8: 752,  0: 193, 1: 3523, 2: 2329, 3: 2288, 6: 3021}
    train_total = 6996
    test_total = sum(test_counts.values())
    print(f"\n  {'ID':<5} {'类别':<15} {'训练占比':>10} {'测试占比':>10} {'比率':>12} {'风险'}")
    print(f"  {'-'*65}")
    for c in range(1, NUM_CLASSES):
        tr = train_counts[c] / train_total
        ts = test_counts[c] / test_total
        ratio = tr / (ts + 1e-8)
        if ratio < 0.7:
            risk = "RED 测试远多于训练!"
        elif ratio < 0.9:
            risk = "YEL 测试多于训练"
        else:
            risk = "GRN 相对均衡"
        print(f"  {c:<5} {LABEL_NAMES[c]:<15} {tr:>9.3f}% {ts:>9.3f}% {ratio:>11.3f}x  {risk}")


def main():
    print("=" * 60)
    print("  无人机航拍图像语义分割 - 数据集分析")
    print("=" * 60)
    if not TRAIN_MASK_DIR.exists():
        print(f"\n训练标签目录不存在: {TRAIN_MASK_DIR}")
        sys.exit(1)
    pixel_counts, weights = analyze_pixel_distribution()
    analyze_image_level_distribution()
    analyze_per_image_complexity()
    analyze_test_set_info()
    compute_distribution_gap()
    print("\n分析完成!")
    return weights

if __name__ == "__main__":
    main()
