#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UDD 数据集深度对比分析脚本 v2
修复: JSON序列化、智能文件名匹配、UDD7新增类别溯源
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Set, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm


# ==================== 配置 ====================
BASE_DIR = Path(r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD")
SUBSETS = ["UDD5", "UDD6", "UDD7"]
SPLITS = ["train", "val"]
FOLDERS = {"src": "原图", "gt": "掩码"}

# 根据文献和实际数据推断的类别定义
UDD_CLASS_DEF = {
    "UDD5": {0: "Background", 1: "Vegetation", 2: "Building", 3: "Road", 4: "Vehicle"},
    "UDD6": {0: "Background", 1: "Facade", 2: "Road", 3: "Vegetation", 4: "Vehicle", 5: "Roof"},
    "UDD7": {0: "Background", 1: "Facade", 2: "Road", 3: "Vegetation", 4: "Vehicle", 5: "Roof", 6: "???新增类别"},
}


@dataclass
class ImageInfo:
    path: Path
    name: str
    stem: str  # 无扩展名
    size: Tuple[int, int]
    mode: str
    file_size: int
    md5: str = ""


@dataclass
class MaskStats:
    unique_values: Set[int]
    value_counts: Dict[int, int]
    value_ratios: Dict[int, float]


@dataclass
class SubsetAnalysis:
    name: str
    train_src: List[ImageInfo]
    train_gt: List[ImageInfo]
    val_src: List[ImageInfo]
    val_gt: List[ImageInfo]
    mask_stats: Dict[str, MaskStats]
    class_map: Dict[int, str]


def get_md5(filepath: Path, chunk_size: int = 8192) -> str:
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def analyze_image(img_path: Path) -> Optional[ImageInfo]:
    try:
        with Image.open(img_path) as img:
            size = img.size
            mode = img.mode
        file_size = img_path.stat().st_size
        return ImageInfo(
            path=img_path,
            name=img_path.name,
            stem=img_path.stem,
            size=size,
            mode=mode,
            file_size=file_size,
            md5=get_md5(img_path)
        )
    except Exception as e:
        print(f"  [!] 无法读取 {img_path}: {e}")
        return None


def analyze_mask(mask_path: Path) -> Optional[MaskStats]:
    try:
        with Image.open(mask_path) as img:
            arr = np.array(img)
        unique, counts = np.unique(arr, return_counts=True)
        total = arr.size
        return MaskStats(
            unique_values=set(unique.tolist()),
            value_counts={int(u): int(c) for u, c in zip(unique, counts)},
            value_ratios={int(u): round(c / total * 100, 4) for u, c in zip(unique, counts)}
        )
    except Exception as e:
        print(f"  [!] 无法分析掩码 {mask_path}: {e}")
        return None


def check_match(src_list: List[ImageInfo], gt_list: List[ImageInfo]) -> Tuple[List, List, List]:
    """按 stem（无扩展名）匹配"""
    src_map = {s.stem: s for s in src_list}
    gt_map = {g.stem: g for g in gt_list}

    matched = []
    src_only = []
    gt_only = []

    for stem in set(list(src_map.keys()) + list(gt_map.keys())):
        if stem in src_map and stem in gt_map:
            matched.append((src_map[stem], gt_map[stem]))
        elif stem in src_map:
            src_only.append(src_map[stem])
        else:
            gt_only.append(gt_map[stem])

    return matched, src_only, gt_only


def analyze_subset(subset_path: Path, subset_name: str) -> SubsetAnalysis:
    print(f"\n{'='*60}")
    print(f"正在分析: {subset_name}")
    print(f"{'='*60}")

    result = SubsetAnalysis(
        name=subset_name,
        train_src=[], train_gt=[], val_src=[], val_gt=[],
        mask_stats={}, class_map={}
    )

    for split in SPLITS:
        for folder, folder_desc in FOLDERS.items():
            folder_path = subset_path / split / folder
            if not folder_path.exists():
                print(f"  [!] 路径不存在: {folder_path}")
                continue

            files = sorted([f for f in folder_path.iterdir() 
                          if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")])
            print(f"  [{split}/{folder}] 找到 {len(files)} 个文件")

            infos = []
            for f in tqdm(files, desc=f"  读取 {split}/{folder}", leave=False):
                info = analyze_image(f)
                if info:
                    infos.append(info)

            attr_name = f"{split}_{folder}"
            setattr(result, attr_name, infos)

            if folder == "gt":
                for info in tqdm(infos, desc=f"  分析掩码 {split}/{folder}", leave=False):
                    stats = analyze_mask(info.path)
                    if stats:
                        result.mask_stats[str(info.path)] = stats

    all_unique = set()
    for stats in result.mask_stats.values():
        all_unique.update(stats.unique_values)
    result.class_map = {v: UDD_CLASS_DEF.get(subset_name, {}).get(v, f"未知/Class_{v}") 
                        for v in sorted(all_unique)}

    return result


def analyze_udd7_origin(results: List[SubsetAnalysis]):
    """分析 UDD7 的新增类别 6 来自 UDD6 的哪些类别"""
    print("\n" + "="*80)
    print("【UDD7 新增类别 6 溯源分析】")
    print("="*80)

    udd6 = next((r for r in results if r.name == "UDD6"), None)
    udd7 = next((r for r in results if r.name == "UDD7"), None)

    if not udd6 or not udd7:
        print("  缺少 UDD6 或 UDD7 数据，无法分析")
        return

    # 按 stem 建立 mask 路径映射
    udd6_masks = {}
    for split in SPLITS:
        for gt in getattr(udd6, f"{split}_gt"):
            udd6_masks[gt.stem] = str(gt.path)

    udd7_masks = {}
    for split in SPLITS:
        for gt in getattr(udd7, f"{split}_gt"):
            udd7_masks[gt.stem] = str(gt.path)

    common_stems = set(udd6_masks.keys()) & set(udd7_masks.keys())
    print(f"  共同图片数: {len(common_stems)}")

    # 逐图对比像素变化
    transfer_matrix = defaultdict(lambda: defaultdict(int))  # old_val -> new_val -> count
    images_with_class6 = []

    for stem in tqdm(common_stems, desc="  逐图对比像素变化", leave=False):
        udd6_path = udd6_masks[stem]
        udd7_path = udd7_masks[stem]

        with Image.open(udd6_path) as img:
            arr6 = np.array(img)
        with Image.open(udd7_path) as img:
            arr7 = np.array(img)

        if arr6.shape != arr7.shape:
            continue

        # 只关注变化了的像素
        diff_mask = arr6 != arr7
        if not np.any(diff_mask):
            continue

        changed_pixels = np.stack([arr6[diff_mask], arr7[diff_mask]], axis=1)

        # 统计变化方向
        for old_v, new_v in changed_pixels:
            transfer_matrix[int(old_v)][int(new_v)] += 1

        # 记录包含 class 6 的图片
        if 6 in arr7:
            class6_count = np.sum(arr7 == 6)
            images_with_class6.append((stem, class6_count, udd7_path))

    # 打印转移矩阵
    print("\n  像素值转移矩阵 (UDD6 -> UDD7):")
    print(f"  {'旧值':>6} -> {'新值':>6} | {'像素数':>12} | {'说明':<20}")
    print("  " + "-"*55)
    for old_v in sorted(transfer_matrix.keys()):
        for new_v in sorted(transfer_matrix[old_v].keys()):
            count = transfer_matrix[old_v][new_v]
            old_name = UDD_CLASS_DEF["UDD6"].get(old_v, f"Class_{old_v}")
            new_name = UDD_CLASS_DEF["UDD7"].get(new_v, f"Class_{new_v}")
            print(f"  {old_v:>6} -> {new_v:>6} | {count:>12,} | {old_name} -> {new_name}")

    # 分析 class 6 的来源
    print("\n  类别 6 的来源细分:")
    if 6 in transfer_matrix:
        for old_v in sorted(transfer_matrix[6].keys()):
            count = transfer_matrix[6][old_v]
            print(f"    从值 {old_v} 变为 6: {count:,} 像素")

    # 反向：哪些旧值变成了 6
    print("\n  哪些 UDD6 类别被重新标注为 UDD7 的类别 6:")
    for old_v in sorted(transfer_matrix.keys()):
        if 6 in transfer_matrix[old_v]:
            count = transfer_matrix[old_v][6]
            old_name = UDD_CLASS_DEF["UDD6"].get(old_v, f"Class_{old_v}")
            print(f"    {old_name} (值 {old_v}) -> 类别 6: {count:,} 像素")

    # 列出包含 class 6 的图片
    images_with_class6.sort(key=lambda x: x[1], reverse=True)
    print(f"\n  包含类别 6 的图片 Top 10 (共 {len(images_with_class6)} 张):")
    for stem, count, path in images_with_class6[:10]:
        print(f"    {stem}: {count:,} 像素 ({path})")

    return transfer_matrix, images_with_class6


def print_summary(results: List[SubsetAnalysis]):
    print("\n" + "="*80)
    print("                        UDD 数据集对比分析报告")
    print("="*80)

    # 1. 基本数量
    print("\n【一、图片数量统计】")
    header = f"{'子集':<10}{'Train/src':<12}{'Train/gt':<12}{'Val/src':<12}{'Val/gt':<12}{'总计':<10}"
    print(header)
    print("-" * 70)
    for r in results:
        total = len(r.train_src) + len(r.train_gt) + len(r.val_src) + len(r.val_gt)
        print(f"{r.name:<10}{len(r.train_src):<12}{len(r.train_gt):<12}"
              f"{len(r.val_src):<12}{len(r.val_gt):<12}{total:<10}")

    # 2. 匹配情况 (按 stem)
    print("\n【二、Src/Gt 匹配检查 (按文件名去除扩展名)】")
    for r in results:
        for split in SPLITS:
            src = getattr(r, f"{split}_src")
            gt = getattr(r, f"{split}_gt")
            matched, src_only, gt_only = check_match(src, gt)
            status = "✓ 完全匹配" if len(src_only) == 0 and len(gt_only) == 0 else "✗ 存在不匹配"
            print(f"  {r.name}/{split}: {status} | 匹配:{len(matched)} | 仅src:{len(src_only)} | 仅gt:{len(gt_only)}")
            if src_only:
                print(f"    仅src: {[s.name for s in src_only[:5]]}{'...' if len(src_only)>5 else ''}")
            if gt_only:
                print(f"    仅gt:  {[g.name for g in gt_only[:5]]}{'...' if len(gt_only)>5 else ''}")

    # 3. 分辨率
    print("\n【三、分辨率分布】")
    for r in results:
        all_images = r.train_src + r.val_src
        sizes = Counter([img.size for img in all_images])
        print(f"\n  {r.name} (原图):")
        for size, count in sizes.most_common():
            print(f"    {size[0]}x{size[1]}: {count} 张")

        all_masks = r.train_gt + r.val_gt
        mask_sizes = Counter([img.size for img in all_masks])
        print(f"  {r.name} (掩码):")
        for size, count in mask_sizes.most_common():
            print(f"    {size[0]}x{size[1]}: {count} 张")

    # 4. 类别分布
    print("\n【四、掩码类别（像素值）分布】")
    for r in results:
        print(f"\n  {r.name} 检测到的类别值: {sorted(r.class_map.keys())}")

        total_counts = Counter()
        total_pixels = 0
        for stats in r.mask_stats.values():
            for val, cnt in stats.value_counts.items():
                total_counts[val] += cnt
                total_pixels += cnt

        print(f"  总像素数: {total_pixels:,}")
        for val in sorted(r.class_map.keys()):
            cnt = total_counts.get(val, 0)
            ratio = cnt / total_pixels * 100 if total_pixels > 0 else 0
            class_name = r.class_map.get(val, f"未知/Class_{val}")
            print(f"    值 {val:>3} ({class_name:<15}): {cnt:>15,} 像素 ({ratio:>6.2f}%)")

    # 5. 跨数据集重复
    print("\n【五、跨数据集重复检测 (MD5)】")
    md5_map = defaultdict(list)
    for r in results:
        for img in (r.train_src + r.val_src + r.train_gt + r.val_gt):
            folder = "src" if "src" in str(img.path) else "gt"
            md5_map[img.md5].append((r.name, img.name, folder))

    duplicates = {k: v for k, v in md5_map.items() if len(v) > 1}
    if duplicates:
        # 分类统计
        src_duplicates = defaultdict(list)  # (subset1, subset2) -> count
        for md5, files in duplicates.items():
            src_files = [f for f in files if f[2] == "src"]
            gt_files = [f for f in files if f[2] == "gt"]

            if len(src_files) > 1:
                subsets = sorted(set(f[0] for f in src_files))
                if len(subsets) > 1:
                    src_duplicates[tuple(subsets)].append(md5)

            if len(gt_files) > 1:
                subsets = sorted(set(f[0] for f in gt_files))
                if len(subsets) > 1:
                    src_duplicates[tuple(subsets)].append(md5)

        print(f"  发现 {len(duplicates)} 组重复文件")
        print(f"\n  跨数据集重复统计:")
        for pair, md5s in src_duplicates.items():
            print(f"    {' <-> '.join(pair)}: {len(md5s)} 组重复")

        print(f"\n  示例 (前 5 组):")
        for md5, files in list(duplicates.items())[:5]:
            print(f"    MD5: {md5[:16]}...")
            for subset, name, folder in files:
                print(f"      -> {subset}/{folder}: {name}")
    else:
        print("  未发现跨数据集重复文件")

    # 6. 文件大小
    print("\n【六、文件大小统计】")
    for r in results:
        src_imgs = r.train_src + r.val_src
        gt_imgs = r.train_gt + r.val_gt
        if src_imgs:
            src_sizes = [img.file_size for img in src_imgs]
            print(f"  {r.name} 原图: 平均 {np.mean(src_sizes)/1024:.1f} KB, "
                  f"中位数 {np.median(src_sizes)/1024:.1f} KB, "
                  f"范围 [{min(src_sizes)/1024:.1f}, {max(src_sizes)/1024:.1f}] KB")
        if gt_imgs:
            gt_sizes = [img.file_size for img in gt_imgs]
            print(f"  {r.name} 掩码: 平均 {np.mean(gt_sizes)/1024:.1f} KB, "
                  f"中位数 {np.median(gt_sizes)/1024:.1f} KB, "
                  f"范围 [{min(gt_sizes)/1024:.1f}, {max(gt_sizes)/1024:.1f}] KB")

    # 7. UDD6 vs UDD7 类别差异
    udd6 = next((r for r in results if r.name == "UDD6"), None)
    udd7 = next((r for r in results if r.name == "UDD7"), None)
    if udd6 and udd7:
        print("\n【七、UDD6 vs UDD7 类别像素差异】")
        udd6_total = Counter()
        udd7_total = Counter()
        for stats in udd6.mask_stats.values():
            for v, c in stats.value_counts.items():
                udd6_total[v] += c
        for stats in udd7.mask_stats.values():
            for v, c in stats.value_counts.items():
                udd7_total[v] += c

        print(f"  {'值':>4} | {'UDD6 像素':>15} | {'UDD7 像素':>15} | {'差异':>15} | {'说明':<20}")
        print("  " + "-"*80)
        all_vals = sorted(set(udd6_total.keys()) | set(udd7_total.keys()))
        for v in all_vals:
            c6 = udd6_total.get(v, 0)
            c7 = udd7_total.get(v, 0)
            diff = c7 - c6
            name = UDD_CLASS_DEF["UDD7"].get(v, UDD_CLASS_DEF["UDD6"].get(v, f"Class_{v}"))
            print(f"  {v:>4} | {c6:>15,} | {c7:>15,} | {diff:>+15,} | {name}")


def save_json_report(results: List[SubsetAnalysis], output_path: Path):
    """保存报告为 JSON (修复 tuple key 问题)"""
    report = {}
    for r in results:
        # 分辨率统计：tuple -> str
        src_res = Counter([img.size for img in r.train_src + r.val_src])
        gt_res = Counter([img.size for img in r.train_gt + r.val_gt])

        report[r.name] = {
            "train_src_count": len(r.train_src),
            "train_gt_count": len(r.train_gt),
            "val_src_count": len(r.val_src),
            "val_gt_count": len(r.val_gt),
            "detected_classes": {str(k): v for k, v in r.class_map.items()},
            "resolutions": {
                "src": {f"{w}x{h}": c for (w, h), c in src_res.items()},
                "gt": {f"{w}x{h}": c for (w, h), c in gt_res.items()}
            },
            "mask_value_distribution": {}
        }

        total_counts = Counter()
        for stats in r.mask_stats.values():
            for val, cnt in stats.value_counts.items():
                total_counts[val] += cnt
        report[r.name]["mask_value_distribution"] = {str(k): v for k, v in total_counts.items()}

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n详细报告已保存至: {output_path}")


def main():
    print("="*80)
    print("UDD 数据集深度对比分析工具 v2")
    print("="*80)

    results = []
    for subset in SUBSETS:
        subset_path = BASE_DIR / subset
        if not subset_path.exists():
            print(f"[!] 跳过不存在的子集: {subset_path}")
            continue
        results.append(analyze_subset(subset_path, subset))

    print_summary(results)

    # UDD7 新增类别溯源
    transfer_matrix, class6_images = analyze_udd7_origin(results)

    # 保存 JSON
    output_json = BASE_DIR / "udd_comparison_report.json"
    save_json_report(results, output_json)

    # 保存 class6 图片列表
    if class6_images:
        class6_report = {
            "total_images_with_class6": len(class6_images),
            "top_images": [
                {"stem": stem, "class6_pixels": int(cnt), "path": path}
                for stem, cnt, path in class6_images[:20]
            ]
        }
        output_class6 = BASE_DIR / "udd7_class6_analysis.json"
        with open(output_class6, "w", encoding="utf-8") as f:
            json.dump(class6_report, f, ensure_ascii=False, indent=2)
        print(f"类别 6 分析已保存至: {output_class6}")

    print("\n分析完成！")


if __name__ == "__main__":
    main()