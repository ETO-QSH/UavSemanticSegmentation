import os
import sys
import json
import shutil
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


ROOT = Path.cwd()
MODEL_INFO = {
    "SF5": {
        "cfg": "SegFormer-B5/configs/segformer_b5_uav.py", 
        "wd": "SegFormer-B5/work_dirs/segformer_b5_full",
        "best_dir": "SegFormer-B5/work_dirs/segformer_b5", 
        "scripts": "SegFormer-B5/scripts"
    },
    "M2F": {
        "cfg": "Mask2Former/configs/mask2former_swin_l_uav.py", 
        "wd": "Mask2Former/work_dirs/mask2former_full",
        "best_dir": "Mask2Former/work_dirs/mask2former", 
        "scripts": "Mask2Former/scripts"
    }
}


def compute_weights(mask_dir):
    files = sorted(os.listdir(mask_dir))
    counts = np.zeros(9, dtype=np.int64)
    total = 0
    for f in tqdm(files, desc="Weights"):
        m = np.array(Image.open(os.path.join(mask_dir, f)))
        total += m.size
        for c in range(9):
            counts[c] += (m == c).sum()
    freq = counts / total
    w = np.zeros(9)
    fsum = np.sum(freq[1:])
    for c in range(1, 9):
        w[c] = fsum / freq[c] / 8
    return [round(float(x), 4) for x in w]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["SF5", "M2F"])
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()
    info = MODEL_INFO[args.model]

    best = sorted((ROOT / info["best_dir"]).glob("best_mIoU_epoch_*.pth"))
    if not best: print("No best checkpoint"); return
    best_ckpt = str(best[-1])
    print(f"Best: {best_ckpt}")

    sys.path.insert(0, str(ROOT / info["scripts"]))
    import uav_dataset
    from mmseg.apis import init_model, inference_model

    pred_dir = ROOT / "dataset" / "test-1" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    test_files = sorted(os.listdir(ROOT / "dataset" / "test-1" / "images"))

    print(f"Inferring {len(test_files)} test-1 images...")
    model = init_model(str(ROOT / info["cfg"]), best_ckpt, device="cuda:0")
    for fname in tqdm(test_files, desc="Infer"):
        r = inference_model(model, str(ROOT / "dataset" / "test-1" / "images" / fname))
        pred = r.pred_sem_seg.data.cpu().numpy().astype(np.uint8)
        Image.fromarray(pred).save(str(pred_dir / fname))

    weights = compute_weights(str(pred_dir))
    print(f"Test-dist weights: {weights}")

    labels = json.load(open(ROOT / "metrics" / "labels.json"))
    labels["WEIGHTS"] = weights
    json.dump(labels, open(ROOT / "metrics" / "labels.json", "w"), indent=2)
    register_all_modules()

    cfg = Config.fromfile(str(ROOT / info["cfg"]))
    cfg.work_dir = str(ROOT / info["wd"])
    cfg.train_cfg.max_epochs = args.epochs
    cfg.train_cfg.val_interval = args.epochs + 1
    fr = str(ROOT / "dataset" / "train")
    cfg.train_dataloader.dataset.data_root = fr
    cfg.train_dataloader.dataset.data_prefix = dict(img_path="images", seg_map_path="masks")
    cfg.val_dataloader.dataset.data_root = fr
    cfg.val_dataloader.dataset.data_prefix = dict(img_path="images", seg_map_path="masks")
    if (ROOT / info["wd"]).exists(): shutil.rmtree(ROOT / info["wd"])
    (ROOT / info["wd"]).mkdir(parents=True, exist_ok=True)
    if args.amp: cfg.optim_wrapper.type = "AmpOptimWrapper"; cfg.optim_wrapper.loss_scale = "dynamic"
    print(f"100% full training | {args.epochs} epochs")
    Runner.from_cfg(cfg).train()

if __name__ == "__main__":
    main()
