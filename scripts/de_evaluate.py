import os
import json
import random
import argparse
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from pathlib import Path
from matplotlib.gridspec import GridSpec
from matplotlib.backends.backend_pdf import PdfPages

import mmcv
mmcv.__version__ = '2.0.0'
import uav_dataset

from mmseg.utils import register_all_modules

from predict_utils import load_model, predict_image, validate_submission


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
PALETTE = np.array(LABELS["PALETTE"], dtype=np.uint8)
NUM_CLASSES = len(LABELS["CLASSES"])


def mask_to_color(mask, palette=PALETTE):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(NUM_CLASSES):
        color[mask == c] = palette[c]
    return color


def save_visualization_pdf(img_dir, mask_dir, pred_dir, fnames, pdf_path):
    rows = []

    for fn in fnames:
        ip = Path(img_dir) / fn
        mp = Path(mask_dir) / fn
        pp = Path(pred_dir) / fn

        if not pp.exists():
            continue

        row_items = []
        img = np.array(Image.open(ip).convert('RGB'))

        pred = np.array(Image.open(pp))
        if pred.shape != img.shape[:2]:
            pred = np.array(Image.fromarray(pred).resize((img.shape[1], img.shape[0]), Image.NEAREST))

        row_items.append((fn, 'Original', img))
        has_mask = mp.exists()

        if has_mask:
            gt = np.array(Image.open(mp))
            if gt.shape != img.shape[:2]:
                gt = np.array(Image.fromarray(gt).resize((img.shape[1], img.shape[0]), Image.NEAREST))
            gt_color = mask_to_color(gt)
            row_items.append((fn, 'Official', gt_color))

        pred_color = mask_to_color(pred)
        row_items.append((fn, 'Prediction', pred_color))

        if row_items:
            rows.append(row_items)

    if not rows:
        print("  [Visualize] No valid rows, skip PDF")
        return

    ROWS_PER_PAGE = 4

    os.makedirs(Path(pdf_path).parent, exist_ok=True)

    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(rows), ROWS_PER_PAGE):
            page_rows = rows[start:start + ROWS_PER_PAGE]
            fig = plt.figure(figsize=(8.27, 11.69))

            outer_gs = GridSpec(
                ROWS_PER_PAGE, 1,
                figure=fig,
                left=0.02, right=0.98,
                top=0.96, bottom=0.02,
                hspace=0.16,
            )

            for row_idx, row_items in enumerate(page_rows):
                n_cols = len(row_items)

                inner_gs = outer_gs[row_idx].subgridspec(1, 3, wspace=0.05)

                if n_cols == 3:
                    col_indices = [0, 1, 2]
                elif n_cols == 2:
                    col_indices = [0, 2]
                else:
                    col_indices = [1]

                for col_idx, (fname, label, img_arr) in zip(col_indices, row_items):
                    ax = fig.add_subplot(inner_gs[0, col_idx])
                    ax.imshow(img_arr)
                    ax.axis('off')
                    ax.set_title(f"{fname}\n[{label}]", fontsize=8, pad=4)

            pdf.savefig(fig, dpi=200)
            plt.close(fig)

    print(f"  [Visualize] PDF saved: {pdf_path}")


def evaluate(pred_dir, gt_dir, fnames=None):
    if fnames is not None:
        pred_files = [Path(pred_dir) / f for f in fnames]
        gt_files = [Path(gt_dir) / f for f in fnames]
    else:
        pred_files = sorted(Path(pred_dir).glob("*.png"))
        gt_files = sorted(Path(gt_dir).glob("*.png"))

    assert len(pred_files) == len(gt_files), "Count mismatch: %d vs %d" % (len(pred_files), len(gt_files))

    global_stats = {c: [0, 0, 0] for c in range(1, NUM_CLASSES)}
    errors = []

    for pf, gf in tqdm(zip(pred_files, gt_files), total=len(pred_files), desc="Evaluating"):
        if not gf.exists():
            errors.append("GT missing: %s" % gf.name)
            continue

        p = np.array(Image.open(pf))
        g = np.array(Image.open(gf))
        if p.shape != g.shape:
            errors.append("Size mismatch: %s %s vs %s %s" % (pf.name, str(p.shape), gf.name, str(g.shape)))
            continue

        valid = (g != 0)
        if not valid.any():
            continue

        p_valid = p[valid]
        g_valid = g[valid]

        for c in range(1, NUM_CLASSES):
            pc = (p_valid == c)
            gc = (g_valid == c)
            tp = np.logical_and(pc, gc).sum()
            fp = np.logical_and(pc, ~gc).sum()
            fn = np.logical_and(~pc, gc).sum()
            global_stats[c][0] += int(tp)
            global_stats[c][1] += int(fp)
            global_stats[c][2] += int(fn)

    print("")
    print("=" * 55)
    print("  mIoU Evaluation Results")
    print("=" * 55)
    print("  %-4s %-14s %8s" % ("ID", "Class", "IoU"))
    print("  %s" % ("-" * 30))

    per_class = {}
    for c in range(1, NUM_CLASSES):
        tp, fp, fn = global_stats[c]
        union = tp + fp + fn
        miou = (tp / union * 100) if union > 0 else 0.0
        per_class[c] = miou
        print("  %-4d %-14s %7.2f%%" % (c, LABEL_NAMES[c], miou))

    overall_miou = np.mean(list(per_class.values()))
    print("  %s" % ("-" * 30))
    print("  %-20s %7.2f%%" % ("Overall mIoU", overall_miou))
    print("=" * 55)

    if errors:
        print("")
        print("  WARNINGS: %d files had issues" % len(errors))
        for e in errors[:10]:
            print("    %s" % e)

    return overall_miou


def run_predict(config, checkpoint, img_dir, output_dir, seed=42, sample=None, use_ema=False):
    model = load_model(config, checkpoint, device='cuda:0', use_ema=use_ema)
    num_classes = model.decode_head.num_classes

    os.makedirs(output_dir, exist_ok=True)
    all_fnames = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])

    if sample is not None and sample < len(all_fnames):
        random.seed(seed)
        fnames = random.sample(all_fnames, sample)
        print(f"  Sampled {sample}/{len(all_fnames)} images (seed={seed})")
    else:
        fnames = all_fnames
        print(f"  Full set: {len(fnames)} images")

    for fn in tqdm(fnames, desc="Predicting"):
        img_path = os.path.join(img_dir, fn)
        pred, _ = predict_image(model, img_path, num_classes)
        Image.fromarray(pred).save(os.path.join(output_dir, fn))

    print(f"  Predictions saved to: {output_dir}")
    return fnames


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test-dir", required=True)
    p.add_argument("--output-dir", default="results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--viz-path", default=None)
    p.add_argument("--ema", action="store_true")
    args = p.parse_args()

    img_dir = os.path.join(args.test_dir, "images")
    mask_dir = os.path.join(args.test_dir, "masks")

    sampled_fnames = run_predict(
        args.config, args.checkpoint, img_dir, args.output_dir,
        seed=args.seed, sample=args.sample, use_ema=args.ema
    )

    if os.path.isdir(mask_dir):
        evaluate(args.output_dir, mask_dir, fnames=sampled_fnames)

    if args.viz_path:
        save_visualization_pdf(img_dir, mask_dir, args.output_dir, sampled_fnames, args.viz_path)

    validate_submission(args.output_dir, args.test_dir)
    