import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from pathlib import Path
from collections import defaultdict


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
NUM_CLASSES = LABELS["NUM_CLASSES"]


def compute_weights(mask_dir):
    mask_files = sorted(os.listdir(mask_dir))
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_image_counts = defaultdict(int)
    total_pixels = 0
    print("  Computing weights from: %s (%d masks)" % (mask_dir, len(mask_files)))
    for fname in mask_files:
        mask = np.array(Image.open(os.path.join(mask_dir, fname)))
        total_pixels += mask.size
        for c in range(NUM_CLASSES):
            cnt = (mask == c).sum()
            class_pixel_counts[c] += cnt
            if cnt > 0:
                class_image_counts[c] += 1
    freq = class_pixel_counts / total_pixels
    freq_sum = np.sum(freq[1:])
    weights = np.zeros(NUM_CLASSES)
    for c in range(1, NUM_CLASSES):
        weights[c] = freq_sum / freq[c] / (NUM_CLASSES - 1)
    return [round(float(w), 4) for w in weights], class_pixel_counts, class_image_counts, len(mask_files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="Use 100% training set (default: 85% split)")
    args = p.parse_args()
    mask_dir = ROOT / "dataset" / "train" / "masks" if args.full else ROOT / "dataset" / "format" / "ann_dir" / "train"
    weights, pix_counts, img_counts, total = compute_weights(mask_dir)
    total_pixels = int(pix_counts.sum())
    print("  %-4s %-14s %10s %10s %10s" % ("ID","Class","Pixel %","Image %","Weight"))
    print("  %s" % ("-"*50))
    for c in range(NUM_CLASSES):
        pr = pix_counts[c] / total_pixels * 100
        ir = img_counts.get(c, 0) / total * 100
        print("  %-4d %-14s %9.2f%% %9.2f%% %10.4f" % (c, LABEL_NAMES[c], pr, ir, weights[c]))
    labels_path = ROOT / "metrics" / "labels.json"
    labels = json.load(open(labels_path))
    labels["WEIGHTS"] = weights
    json.dump(labels, open(labels_path, "w"), indent=2)
    print("\n  WEIGHTS saved to: %s" % labels_path)


if __name__ == "__main__":
    main()
