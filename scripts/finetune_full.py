import os
import sys
import shutil
import argparse

from pathlib import Path
from datetime import datetime

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


ROOT = Path.cwd()
MODEL_INFO = {
    "SF5": {
        "cfg": ROOT / "SegFormer-B5" / "configs" / "segformer_b5_uav.py",
        "wd":  ROOT / "SegFormer-B5" / "work_dirs" / "segformer_b5_full",
        "best": ROOT / "SegFormer-B5" / "work_dirs" / "segformer_b5",
    },
    "M2F": {
        "cfg": ROOT / "Mask2Former" / "configs" / "mask2former_swin_l_uav.py",
        "wd":  ROOT / "Mask2Former" / "work_dirs" / "mask2former_full",
        "best": ROOT / "Mask2Former" / "work_dirs" / "mask2former",
    }
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["SF5","M2F"])
    p.add_argument("--epochs", type=int, default=16)
    args = p.parse_args()
    info = MODEL_INFO[args.model]

    best_ckpts = sorted(info["best"].glob("best_mIoU_epoch_*.pth"))
    if not best_ckpts:
        print("ERROR: no best checkpoint found in %s" % info["best"])
        sys.exit(1)
    best_ckpt = best_ckpts[-1]
    print("Best checkpoint: %s" % best_ckpt.name)

    if args.model == "SF5":
        sys.path.insert(0, str(ROOT / "SegFormer-B5" / "scripts"))
        import uav_dataset
    elif args.model == "M2F":
        sys.path.insert(0, str(ROOT / "Mask2Former" / "scripts"))
        import uav_dataset
    else:
        print("ERROR: --model choices=['SF5','M2F']")
        sys.exit(1)

    register_all_modules()

    cfg = Config.fromfile(str(info["cfg"]))
    cfg.work_dir = str(info["wd"])

    full_root = str(ROOT / "dataset" / "train")
    cfg.train_dataloader.dataset.data_root = full_root
    cfg.train_dataloader.dataset.data_prefix = dict(img_path="images", seg_map_path="masks")
    cfg.val_dataloader.dataset.data_root = full_root
    cfg.val_dataloader.dataset.data_prefix = dict(img_path="images", seg_map_path="masks")
    cfg.train_cfg.max_epochs = args.epochs
    cfg.train_cfg.val_interval = args.epochs + 1  # skip val
    cfg.log_level = "INFO"
    cfg.load_from = str(best_ckpt)

    if info["wd"].exists():
        shutil.rmtree(info["wd"])
    info["wd"].mkdir(parents=True, exist_ok=True)

    print("Model: %s" % args.model)
    print("Data:  100%% full (%d images)" % 6996)
    print("Epochs: %d" % args.epochs)
    print("Work:   %s" % info["wd"])

    runner = Runner.from_cfg(cfg)
    runner.train()

if __name__ == "__main__":
    main()
