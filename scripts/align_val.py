import os
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path
from itertools import combinations, product


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
NUM_CLASSES = len(LABELS["CLASSES"])


def compute_img_counts(mask_dir, fnames):
    result = {}
    for fn in tqdm(fnames, desc="Computing per-image class counts", ncols=80):
        m = np.array(Image.open(os.path.join(mask_dir, fn)))
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        for c in range(NUM_CLASSES):
            counts[c] = (m == c).sum()
        result[fn] = counts
    return result


def get_class_dist(mask_dir, fnames):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total = 0
    for fn in fnames:
        m = np.array(Image.open(os.path.join(mask_dir, fn)))
        for c in range(NUM_CLASSES):
            counts[c] += (m == c).sum()
        total += m.size
    return counts / total


def select_val_closest(mask_dir, target_arr, val_count):
    all_files = sorted(os.listdir(mask_dir))
    img_counts = compute_img_counts(mask_dir, all_files)

    selected = []
    selected_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    selected_pixels = 0
    remaining = set(all_files)

    for _ in tqdm(range(val_count), desc="Greedy selecting val set", ncols=80):
        best_fn, best_score = None, 1e9
        for fn in list(remaining):
            new_counts = selected_counts + img_counts[fn]
            new_pixels = selected_pixels + int(img_counts[fn].sum())
            dist = new_counts / new_pixels
            score = np.sum((dist - target_arr) ** 2)
            if score < best_score:
                best_score, best_fn = score, fn

        selected.append(best_fn)
        selected_counts += img_counts[best_fn]
        selected_pixels += int(img_counts[best_fn].sum())
        remaining.remove(best_fn)

    val_dist = selected_counts / selected_pixels
    
    total_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total_pixels = 0
    for fn, counts in img_counts.items():
        total_counts += counts
        total_pixels += int(counts.sum())
    total_dist = total_counts / total_pixels
    
    print("\n  [Distribution Comparison]")
    print("  %-6s %12s %12s %12s" % ("Class", "Total(100%)", "Test(target)", "Val(15%)"))
    print("  %s" % ("-" * 50))
    for c in range(NUM_CLASSES):
        print("  %-6d %11.4f %11.4f %11.4f" % (c, total_dist[c], target_arr[c], val_dist[c]))

    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mask-dir", required=True, help="Full train mask directory")
    p.add_argument("--target", required=True, help="Target distribution JSON (class: pixel_ratio)")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--output", default="metrics/val_split.json")
    args = p.parse_args()
    
    with open(args.target) as f:
        target_dist = json.load(f)
    target = np.array([target_dist.get(str(c), target_dist.get(c, 0)) for c in range(NUM_CLASSES)])
    target = target / target.sum()
    
    all_fnames = sorted(os.listdir(args.mask_dir))
    val_count = int(len(all_fnames) * args.val_ratio)
    print(f"Total: {len(all_fnames)}, Val: {val_count}, Target dist: {target.round(4).tolist()}")
    
    val_files, val_dist = select_val(args.mask_dir, all_fnames, target, val_count)
    train_files = [f for f in all_fnames if f not in val_files]
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump({"val": val_files, "train": train_files}, f, indent=2)
    
    print(f"Val dist:   {val_dist.round(4).tolist()}")
    print(f"Train dist: {get_class_dist(args.mask_dir, train_files).round(4).tolist()}")
    print(f"Written to: {args.output}")
