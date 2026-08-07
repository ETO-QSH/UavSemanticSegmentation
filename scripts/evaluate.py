"""官方评分脚本 — 计算 mIoU，忽略类不参与"""
import os, sys, argparse, numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm

LABEL_NAMES = {0:"Ignore",1:"Background",2:"Building",3:"Road",4:"Water",5:"Barren",6:"Vegetation",7:"Agricultural",8:"Vehicle"}
NUM_CLASSES = 9
IGNORE_ID = 0

def compute_iou(pred, gt, class_id):
    pc = (pred == class_id)
    gc = (gt == class_id)
    inter = np.logical_and(pc, gc).sum()
    union = np.logical_or(pc, gc).sum()
    return inter / union if union > 0 else 0.0

def evaluate(pred_dir, gt_dir):
    pred_files = sorted(Path(pred_dir).glob("*.png"))
    gt_files   = sorted(Path(gt_dir).glob("*.png"))
    assert len(pred_files) == len(gt_files), f"Count mismatch: {len(pred_files)} vs {len(gt_files)}"

    class_iou = {c: [] for c in range(1, NUM_CLASSES)}
    errors = []

    for pf, gf in tqdm(zip(pred_files, gt_files), total=len(pred_files), desc="Evaluating"):
        p = np.array(Image.open(pf))
        g = np.array(Image.open(gf))
        if p.shape != g.shape:
            errors.append(f"Size mismatch: {pf.name} {p.shape} vs {gf.name} {g.shape}")
            continue
        for c in range(1, NUM_CLASSES):
            iou = compute_iou(p, g, c)
            class_iou[c].append(iou)

    print(f"
{'='*55}")
    print(f"  mIoU Evaluation Results")
    print(f"{'='*55}")
    print(f"  {'ID':<4} {'Class':<14} {'IoU':>8}  {'Samples':>8}")
    print(f"  {'-'*40}")

    per_class = {}
    for c in range(1, NUM_CLASSES):
        ious = class_iou[c]
        miou = np.mean(ious) * 100 if ious else 0.0
        per_class[c] = miou
        print(f"  {c:<4} {LABEL_NAMES[c]:<14} {miou:>7.2f}% {len(ious):>8}")

    overall_miou = np.mean(list(per_class.values()))
    print(f"  {'-'*40}")
    print(f"  {'Overall mIoU':<20} {overall_miou:>7.2f}%")
    print(f"{'='*55}")

    if errors:
        print(f"
  WARNINGS: {len(errors)} files had issues")
        for e in errors[:10]: print(f"    {e}")

    return overall_miou

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    a = p.parse_args()
    evaluate(a.pred_dir, a.gt_dir)
