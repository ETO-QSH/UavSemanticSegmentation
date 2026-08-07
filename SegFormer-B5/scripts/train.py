"""
SegFormer-B5 训练脚本
用法:
    python scripts/train.py                          # 默认配置训练
    python scripts/train.py --config configs/segformer_b5_uav.py --work-dir work_dirs/exp1
"""
import os
import sys
import argparse
from pathlib import Path

# 将项目目录加入 Python 路径
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

# 注册自定义数据集
import uav_dataset  # noqa: F401

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def main():
    parser = argparse.ArgumentParser(description="SegFormer-B5 训练")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_DIR / "configs" / "segformer_b5_uav.py"),
        help="配置文件路径",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=str(PROJECT_DIR / "work_dirs" / "segformer_b5"),
        help="工作目录",
    )
    parser.add_argument("--resume", action="store_true", help="从断点续训")
    parser.add_argument("--amp", action="store_true", help="启用混合精度训练")
    args = parser.parse_args()

    # 注册 mmseg 所有模块
    register_all_modules()

    # 加载配置
    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    # 混合精度
    if args.amp:
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.loss_scale = 'dynamic'

    # 断点续训
    if args.resume:
        cfg.resume = True

    print(f"=" * 60)
    print(f"  SegFormer-B5 训练配置")
    print(f"=" * 60)
    print(f"  配置文件: {args.config}")
    print(f"  工作目录: {args.work_dir}")
    print(f"  Batch size: {cfg.train_dataloader.batch_size}")
    print(f"  Max epochs: {cfg.train_cfg.max_epochs}")
    print(f"  Learning rate: {cfg.optim_wrapper.optimizer.lr}")
    print(f"  AMP: {args.amp}")
    print(f"  Resume: {args.resume}")

    # 开始训练
    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()
