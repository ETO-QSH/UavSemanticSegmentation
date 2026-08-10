import os
import json
import shutil
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

from mmseg.apis import init_model
from mmseg.utils import register_all_modules


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
NUM_CLASSES = LABELS["NUM_CLASSES"]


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


def predict(model, img_dir, output_dir):
    register_all_modules()
    model = init_model(config, checkpoint, device='cuda:0')
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir, exist_ok=True)
    fnames = sorted(os.listdir(img_dir))
    for fn in tqdm(fnames, desc="Predicting"):
        img_path = os.path.join(img_dir, fn)
        result = model.predict(img_path)
        pred = result.pred_sem_seg.data.cpu().numpy().astype(np.uint8)
        Image.fromarray(pred).save(os.path.join(output_dir, fn))
    print(f"Saved {len(fnames)} predictions to {output_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--output-dir", default="results")
    args = p.parse_args()

    img_dir = os.path.join(args.test_dir, "images")
    predict(args.config, args.checkpoint, img_dir, args.output_dir)

    mask_candidates = [
        os.path.join(args.test_dir, "masks"),
        os.path.join(args.test_dir, "annotations"),
    ]
    mask_dir = next((d for d in mask_candidates if os.path.isdir(d)), None)

    if mask_dir:
        evaluate(args.output_dir, mask_dir)
    else:
        print(f"Predictions: {args.output_dir}/")
