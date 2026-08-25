import argparse

from mmengine.config import Config
from mmengine.runner import Runner
from mmseg.utils import register_all_modules


def main():
    parser = argparse.ArgumentParser(description="Domain Classification 快训")
    parser.add_argument("--config", type=str, default="domain/domain_b5.py")
    parser.add_argument("--work-dir", type=str, default="domain/work_dirs/domain_b5")
    parser.add_argument("--load-from", type=str, default=None, help="加载预训练权重（backbone）")
    parser.add_argument("--max-epochs", type=int, default=10, help="最大训练轮数")
    parser.add_argument("--resume", action="store_true", help="从断点续训")
    parser.add_argument("--amp", action="store_true", help="启用混合精度训练")
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir

    if args.load_from:
        cfg.load_from = args.load_from
    if args.max_epochs:
        cfg.train_cfg.max_epochs = args.max_epochs
    if args.resume:
        cfg.resume = True
    if args.amp:
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"

    print("=" * 60)
    print("  Domain Classification 快训")
    print("=" * 60)
    print(f"  配置文件: {args.config}")
    print(f"  工作目录: {args.work_dir}")
    print(f"  Batch size: {cfg.train_dataloader.batch_size}")
    print(f"  Max epochs: {cfg.train_cfg.max_epochs}")
    print(f"  Learning rate: {cfg.optim_wrapper.optimizer.lr}")
    print(f"  AMP: {args.amp}")
    print(f"  Resume: {args.resume}")
    print("=" * 60)

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    import mmcv
    mmcv.__version__ = '2.0.0'
    main()
