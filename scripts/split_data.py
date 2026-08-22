import os
import sys
import json
import random
import shutil
import argparse
import numpy as np

from pathlib import Path

from miou_rank import rank_by_miou
from align_val import select_val_closest


ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts"))

TRAIN_IMG = ROOT / "dataset" / "train" / "images"
TRAIN_MASK = ROOT / "dataset" / "train" / "masks"


def symlink_files(fnames, src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in fnames:
        src = src_dir / fn
        dst = dst_dir / fn
        if dst.exists(): 
            dst.unlink()
        try: 
            os.symlink(src, dst)
        except OSError: 
            shutil.copy2(src, dst)


def write_format(train_files, val_files, format_dir, label=""):
    fd = ROOT / "dataset" / format_dir
    
    for sub in ["img_dir/train", "img_dir/val", "ann_dir/train", "ann_dir/val"]:
        d = fd / sub
        if d.exists():
            for f in d.iterdir():
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)

    symlink_files(train_files, TRAIN_IMG, fd / "img_dir" / "train")
    symlink_files(train_files, TRAIN_MASK, fd / "ann_dir" / "train")
    symlink_files(val_files,   TRAIN_IMG, fd / "img_dir" / "val")
    symlink_files(val_files,   TRAIN_MASK, fd / "ann_dir" / "val")
    
    print(f"  [{label}] train={len(train_files)} val={len(val_files)} -> {format_dir}")


def stage_a(val_ratio=0.15, seed=42):
    random.seed(seed)
    all_files = sorted(os.listdir(TRAIN_IMG))
    total = len(all_files)
    val_count = int(total * val_ratio)
    
    indices = list(range(total))
    random.shuffle(indices)
    val_set = set(all_files[i] for i in indices[:val_count])
    
    train = [f for f in all_files if f not in val_set]
    val = list(val_set)
    
    write_format(train, val, "format", "Stage A")
    return train, val


def stage_b(config, checkpoint):
    a_train, a_val = stage_a()
    
    # rank = rank_by_miou(config, checkpoint, str(TRAIN_IMG), str(TRAIN_MASK), fnames=a_train)
    # rank = {k: v for k, v in rank.items() if k in a_train}
    # sorted_by_miou = sorted(rank.items(), key=lambda x: x[1], reverse=True)
    
    # b_val = [fn for fn, _ in sorted_by_miou[:len(a_val)]]
    # b_train = [fn for fn in a_train if fn not in b_val] + a_val

    random.seed(42)

    b_val = random.sample(a_train, len(a_val))
    b_train = [fn for fn in a_train if fn not in b_val] + a_val
    
    write_format(b_train, b_val, "format", "Stage B")
    return b_train, b_val


def stage_c(test):
    metrics = json.load(open(ROOT / "metrics" / "labels.json"))
    target_arr = np.array(metrics["TEST_DIST"]) 

    all_files = sorted(os.listdir(TRAIN_MASK))
    val_count = int(len(all_files) * 0.15)
    mask_dir = str(TRAIN_MASK)

    c_val = select_val_closest(mask_dir, target_arr, val_count)
    c_train = list(all_files)

    write_format(c_train, c_val, "format", "Stage C")
    
    train_img_dir = ROOT / "dataset" / "format" / "img_dir" / "train"
    train_mask_dir = ROOT / "dataset" / "format" / "ann_dir" / "train"
            
    pseudo_img_dir = ROOT / "dataset" / test / "images"
    pseudo_mask_dir = ROOT / "dataset" / test / "pseudo_masks"
    
    if not pseudo_mask_dir.exists():
        print(f"  [WARN] {pseudo_mask_dir} not found, skipping pseudo merge")
        return c_train, c_val

    pseudo_merged = 0

    for fn in sorted(os.listdir(pseudo_img_dir)):
        src_img = pseudo_img_dir / fn
        src_mask = pseudo_mask_dir / fn
        dst_img = train_img_dir / fn
        dst_mask = train_mask_dir / fn
        
        if dst_img.exists():
            dst_img.unlink()
        if dst_mask.exists():
            dst_mask.unlink()
        
        try:
            os.symlink(src_img, dst_img)
            os.symlink(src_mask, dst_mask)
        except OSError:
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_mask, dst_mask)

        pseudo_merged += 1
    
    print(f"  [Stage C] Merged {pseudo_merged} pseudo labels from {test} into training set")
    
    return c_train, c_val


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["a","b","c"])
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", type=str)
    p.add_argument("--checkpoint", type=str)
    p.add_argument("--test", type=str, default=None)
    args = p.parse_args()
    
    if not TRAIN_IMG.exists():
        print(f"ERROR: {TRAIN_IMG} not found")
        sys.exit(1)
    
    if args.stage == "a":
        stage_a(args.val_ratio, args.seed)
    elif args.stage == "b":
        stage_b(args.config, args.checkpoint)
    elif args.stage == "c":
        stage_c(args.test)
