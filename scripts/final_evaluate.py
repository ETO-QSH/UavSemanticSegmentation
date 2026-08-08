import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
NUM_CLASSES = LABELS["NUM_CLASSES"]
IGNORE_ID = LABELS["IGNORE_INDEX"]


def compute_iou(pred, gt, class_id):
    pc = (pred == class_id)
    gc = (gt == class_id)
    inter = np.logical_and(pc, gc).sum()
    union = np.logical_or(pc, gc).sum()
    return inter / union if union > 0 else 0.0


def evaluate(pred_dir, gt_dir):
    pred_files = sorted(Path(pred_dir).glob("*.png"))
    gt_files   = sorted(Path(gt_dir).glob("*.png"))
    assert len(pred_files) == len(gt_files), "Count mismatch: %d vs %d" % (len(pred_files), len(gt_files))

    class_iou = {c: [] for c in range(1, NUM_CLASSES)}
    errors = []

    for pf, gf in tqdm(zip(pred_files, gt_files), total=len(pred_files), desc="Evaluating"):
        p = np.array(Image.open(pf))
        g = np.array(Image.open(gf))
        if p.shape != g.shape:
            errors.append("Size mismatch: %s %s vs %s %s" % (pf.name, str(p.shape), gf.name, str(g.shape)))
            continue
        for c in range(1, NUM_CLASSES):
            class_iou[c].append(compute_iou(p, g, c))

    print("")
    print("=" * 55)
    print("  mIoU Evaluation Results")
    print("=" * 55)
    print("  %-4s %-14s %8s  %8s" % ("ID", "Class", "IoU", "Samples"))
    print("  %s" % ("-" * 40))

    per_class = {}
    for c in range(1, NUM_CLASSES):
        ious = class_iou[c]
        miou = np.mean(ious) * 100 if ious else 0.0
        per_class[c] = miou
        print("  %-4d %-14s %7.2f%%  %8d" % (c, LABEL_NAMES[c], miou, len(ious)))

    overall_miou = np.mean(list(per_class.values()))
    print("  %s" % ("-" * 40))
    print("  %-20s %7.2f%%" % ("Overall mIoU", overall_miou))
    print("=" * 55)

    if errors:
        print("")
        print("  WARNINGS: %d files had issues" % len(errors))
        for e in errors[:10]:
            print("    %s" % e)

    return overall_miou


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    a = p.parse_args()
    evaluate(a.pred_dir, a.gt_dir)
