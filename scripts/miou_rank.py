import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

from mmseg.apis import init_model
from mmseg.utils import register_all_modules


ROOT = Path.cwd()
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
NUM_CLASSES = len(LABELS["NUM_CLASSES"])

sys.path.insert(0, str(ROOT / "SegFormer-B5" / "scripts"))
sys.path.insert(0, str(ROOT / "SegFormer-B5"))


def compute_miou(pred, gt, ignore=0):
    ious = []
    for c in range(NUM_CLASSES):
        if c == ignore: continue
        inter = ((pred == c) & (gt == c)).sum()
        union = ((pred == c) | (gt == c)).sum()
        ious.append(inter / union if union > 0 else 0.0)
    return np.mean(ious)


def rank_by_miou(config, checkpoint, img_dir, mask_dir):
    register_all_modules()
    model = init_model(config, checkpoint, device='cuda:0')
    fnames = sorted(os.listdir(img_dir))
    results = {}
    for fn in tqdm(fnames, desc="Computing mIoU"):
        img_path = os.path.join(img_dir, fn)
        mask = np.array(Image.open(os.path.join(mask_dir, fn)))
        result = model.predict(img_path)
        pred = result.pred_sem_seg.data.cpu().numpy()
        results[fn] = round(float(compute_miou(pred, mask)), 4)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--mask-dir", required=True)
    args = p.parse_args()

    results = rank_by_miou(args.config, args.checkpoint, args.img_dir, args.mask_dir)
    s = sorted(results.items(), key=lambda x: x[1], reverse=True)
    print(f"Top 5: {[(n, round(v,4)) for n,v in s[:5]]}")
    print(f"Bottom 5: {[(n, round(v,4)) for n,v in s[-5:]]}")
