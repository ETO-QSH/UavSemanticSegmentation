import os
import csv
import json
import argparse

from pathlib import Path
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="准备 domain 标注 JSON")
    parser.add_argument("--csv", type=str, default="domain/uvdd.csv")
    parser.add_argument("--out", type=str, default="Domain/work_dirs/domain_labels.json")
    parser.add_argument("--dataset-train-img", type=str, default="dataset/train/images")
    parser.add_argument("--dataset-train-mask", type=str, default="dataset/train/masks")
    parser.add_argument("--cheater-img", type=str, default="cheater/TestOrganized/images")
    parser.add_argument("--cheater-mask", type=str, default="cheater/TestOrganized/masks")
    args = parser.parse_args()

    csv_basenames = set()
    csv_raw_paths = set()
    with open(args.csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            raw_path = row[0].strip()
            if raw_path:
                csv_raw_paths.add(raw_path)
                csv_basenames.add(Path(raw_path).name)

    print(f"[INFO] CSV 中共有 {len(csv_basenames)} 条唯一图像记录")

    splits = [
        {
            "name": "test",
            "img_dir": args.dataset_train_img,
            "mask_dir": args.dataset_train_mask,
        },
        {
            "name": "val",
            "img_dir": args.cheater_img,
            "mask_dir": args.cheater_mask,
        },
    ]

    samples = []
    stats = defaultdict(lambda: {"uav": 0, "loveda": 0, "total": 0, "missing_mask": 0})

    for split in splits:
        img_dir = Path(split["img_dir"])
        mask_dir = Path(split["mask_dir"])

        if not img_dir.exists():
            print(f"[WARN] 图像目录不存在: {img_dir}")
            continue

        img_files = sorted(img_dir.glob("*.png"))
        print(f"[INFO] {split['name']}: 在 {img_dir} 找到 {len(img_files)} 张图像")

        for img_path in img_files:
            basename = img_path.name

            is_uav = basename in csv_basenames
            domain = 0 if is_uav else 1
            domain_name = "UDD+VDD" if is_uav else "LoveDA"

            mask_path = mask_dir / basename
            if not mask_path.exists():
                mask_path = mask_dir / basename
                stats[split["name"]]["missing_mask"] += 1
                mask_exists = False
            else:
                mask_exists = True

            sample = {
                "img_path": str(img_path),
                "mask_path": str(mask_path) if mask_exists else None,
                "domain": domain,
                "domain_name": domain_name,
                "split": split["name"],
                "basename": basename,
            }
            samples.append(sample)

            stats[split["name"]]["total"] += 1
            if is_uav:
                stats[split["name"]]["uav"] += 1
            else:
                stats[split["name"]]["loveda"] += 1

    output = {
        "meta": {
            "splits": {
                name: {
                    "total": info["total"],
                    "udd_vdd": info["uav"],
                    "loveda": info["loveda"],
                    "missing_mask": info["missing_mask"],
                }
                for name, info in stats.items()
            },
        },
        "samples": samples,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)

    print(f"\n[INFO] 已保存到: {args.out}")
    print(f"[INFO] 总样本数: {len(samples)}")
    for name, info in stats.items():
        print(f"  [{name}] 总计={info['total']}, UDD+VDD={info['uav']}, LoveDA={info['loveda']}, 缺失mask={info['missing_mask']}")


if __name__ == "__main__":
    main()
