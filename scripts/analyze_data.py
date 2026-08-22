import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict

import mmcv
mmcv.__version__ = '2.0.0'
import uav_dataset

from mmseg.utils import register_all_modules
from mmseg.apis import inference_model, init_model

from predict_utils import predict_image


ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "SegFormer-B5"))
sys.path.insert(0, str(ROOT / "SegFormer-B5" / "scripts"))

LABELS_PATH = ROOT / "metrics" / "labels.json"
LABELS = json.load(open(LABELS_PATH))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
NUM_CLASSES = len(LABELS["CLASSES"])


def compute_weights(mask_dir):
    mask_files = sorted(os.listdir(mask_dir))
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_image_counts = defaultdict(int)
    total_pixels = 0

    for fname in tqdm(mask_files, desc="Computing weights"):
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

    return [round(float(w), 4) for w in weights], class_pixel_counts, class_image_counts, len(mask_files), freq.tolist()


def compute_weights_positive(mask_dir):
    mask_files = sorted(os.listdir(mask_dir))
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_image_counts = defaultdict(int)
    total_pixels = 0

    for fname in tqdm(mask_files, desc="Computing positive weights"):
        mask = np.array(Image.open(os.path.join(mask_dir, fname)))
        total_pixels += mask.size
        for c in range(NUM_CLASSES):
            cnt = (mask == c).sum()
            class_pixel_counts[c] += cnt
            if cnt > 0:
                class_image_counts[c] += 1

    freq = class_pixel_counts / total_pixels
    freq_valid = freq[1:]
    freq_sum = freq_valid.sum()

    weights = np.zeros(NUM_CLASSES)
    for c in range(1, NUM_CLASSES):
        weights[c] = np.sqrt(freq[c] / freq_sum) * (NUM_CLASSES - 1)

    return [round(float(w), 4) for w in weights], class_pixel_counts, class_image_counts, len(mask_files), freq.tolist()


def save_weights(weights, class_pixel_counts, class_image_counts, total, dist=None, label=""):
    total_pixels = int(class_pixel_counts.sum())
    print(f"\n  [{label}]  Total: {total} images, {total_pixels:,} pixels")
    print("  %-4s %-14s %10s %10s %10s" % ("ID","Class","Pixel %","Image %","Weight"))
    print("  %s" % ("-"*50))

    for c in range(NUM_CLASSES):
        pr = class_pixel_counts[c] / total_pixels * 100
        ir = class_image_counts.get(c, 0) / total * 100
        print("  %-4d %-14s %9.2f%% %9.2f%% %10.4f" % (c, LABEL_NAMES[c], pr, ir, weights[c]))

    labels = json.load(open(LABELS_PATH))
    labels["WEIGHTS"] = weights
    labels["TEST_DIST"] = dist
    json.dump(labels, open(LABELS_PATH, "w"), indent=4)
    print(f"  WEIGHTS saved to: {LABELS_PATH}")


def stage_a():
    mask_dir = ROOT / "dataset" / "format" / "ann_dir" / "train"
    w, pc, ic, t, d = compute_weights(mask_dir)
    save_weights(w, pc, ic, t, d, "Stage A (85% split)")


def stage_b():
    mask_dir = ROOT / "dataset" / "format" / "ann_dir" / "train"
    w, pc, ic, t, d = compute_weights(mask_dir)
    save_weights(w, pc, ic, t, d, "Stage B (100% full)")


def stage_c(checkpoint, config, test):
    register_all_modules()
    
    test_dir = ROOT / "dataset" / test / "images"
    pseudo_dir = ROOT / "dataset" / test / "pseudo_masks"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    
    model = init_model(config, checkpoint, device='cuda:0')
    fnames = sorted(os.listdir(test_dir))
    num_classes = model.decode_head.num_classes
    
    kept = 0
    skipped = 0

    image_filter = 0.9
    pixiv_filter = 0.9
    
    total_images = len(fnames)
    total_pixels_all = 0
    total_pixels_kept_img = 0 
    total_pixels_high_conf = 0 
    class_counts = np.zeros(num_classes, dtype=np.int64)
    
    for fn in tqdm(fnames, desc="Generating pseudo masks", ncols=80):
        img_path = os.path.join(test_dir, fn)
        pred, mean_conf = predict_image(model, img_path, num_classes, pixiv_filter)
        
        img_pixels = pred.size
        total_pixels_all += img_pixels
        
        if mean_conf < image_filter:
            skipped += 1
            continue
        
        total_pixels_kept_img += img_pixels
        
        high_conf_pixels = int((pred != 0).sum())
        total_pixels_high_conf += high_conf_pixels
        
        for c in range(num_classes):
            class_counts[c] += int((pred == c).sum())
        
        Image.fromarray(pred).save(os.path.join(pseudo_dir, fn))
        kept += 1
    
    print("\n" + "=" * 55)
    print(f"  Pseudo Label Report (Two-Stage {image_filter} × {pixiv_filter})")
    print("=" * 55)
    print(f"  Total images:        {total_images}")
    print(f"  Passed image filter:   {kept}/{total_images} ({kept/total_images*100:.1f}%)")
    print(f"  Dropped images:        {skipped}/{total_images} ({skipped/total_images*100:.1f}%)")
    
    if total_pixels_kept_img > 0:
        in_kept_rate = total_pixels_high_conf / total_pixels_kept_img * 100
        overall_rate = total_pixels_high_conf / total_pixels_all * 100
        print(f"  High-conf in kept:     {in_kept_rate:.1f}% (of kept images)")
        print(f"  Effective signal:      {overall_rate:.1f}% (of all pixels)")
    
    print("\n  Class distribution in pseudo labels:")
    for c in range(num_classes):
        pct = class_counts[c] / total_pixels_high_conf * 100 if total_pixels_high_conf > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"    Class {c}: {pct:6.2f}%  {bar}")
    
    for c in range(num_classes):
        if class_counts[c] == 0:
            print(f"\n  ⚠️  Class {c} completely missing after filtering!")
    
    print("=" * 55)
    
    if kept == 0:
        print("  [WARN] No pseudo masks passed confidence threshold!")
        return
    
    print(f"\n  Saved {kept} pseudo masks -> {pseudo_dir}")
    
    w, pc, ic, t, d = compute_weights_positive(pseudo_dir)
    save_weights(w, pc, ic, t, d, f"Stage C ({test} pseudo)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["a","b","c"])
    p.add_argument("--checkpoint")
    p.add_argument("--config")
    p.add_argument("--test")
    args = p.parse_args()
    
    if args.stage == "a":
        stage_a()
    elif args.stage == "b":
        stage_b()
    elif args.stage == "c":
        stage_c(args.checkpoint, args.config, args.test)
