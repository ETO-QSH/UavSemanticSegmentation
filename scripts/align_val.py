import os
import json
import argparse
import numpy as np

from PIL import Image
from pathlib import Path
from itertools import combinations, product


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
NUM_CLASSES = len(LABELS["CLASSES"])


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
    selected = []
    remaining = set(all_files)
    for _ in range(val_count):
        best_fn, best_score = None, 1e9
        for fn in list(remaining)[:min(500, len(remaining))]:
            candidate = selected + [fn]
            dist = get_class_dist(mask_dir, candidate)
            score = np.sum((dist - target_arr) ** 2)
            if score < best_score:
                best_score, best_fn = score, fn
        selected.append(best_fn)
        remaining.remove(best_fn)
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
