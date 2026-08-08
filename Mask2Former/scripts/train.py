import argparse
import uav_dataset

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="../configs/mask2former_swin_l_uav.py")
    p.add_argument("--work-dir", type=str, default="../work_dirs/mask2former")
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()
    register_all_modules()
    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir
    if args.amp: cfg.optim_wrapper.type = "AmpOptimWrapper"; cfg.optim_wrapper.loss_scale = "dynamic"
    print("M2F training")
    Runner.from_cfg(cfg).train()

if __name__ == "__main__":
    import mmcv
    mmcv.__version__ = '2.0.0'
    main()
