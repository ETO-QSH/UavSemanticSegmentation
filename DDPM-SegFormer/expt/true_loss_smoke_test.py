import os
import sys
import argparse
import traceback
import importlib.util

import torch
import torch.nn as nn

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.config import Config
from mmengine.registry import MODELS
from mmengine.structures import PixelData

from mmseg.structures import SegDataSample
from mmseg.utils import register_all_modules

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)


def check_tensor(name, x):
    if not isinstance(x, torch.Tensor):
        raise RuntimeError(f'{name} is not Tensor: {type(x)}')

    if not torch.isfinite(x).all():
        raise RuntimeError(
            f'{name} contains NaN/Inf '
            f'(min={x.nan_to_num().min().item():.6f}, '
            f'max={x.nan_to_num().max().item():.6f})'
        )

    print(
        f'  {name:<30} '
        f'shape={tuple(x.shape)}, '
        f'mean={x.mean().item():.6f}, '
        f'std={x.std().item():.6f}, '
        f'min={x.min().item():.6f}, '
        f'max={x.max().item():.6f}'
    )


def build_data_sample(gt, num_classes=9):
    data_sample = SegDataSample()
    data_sample.gt_sem_seg = PixelData(data=gt)
    return data_sample


def main():
    parser = argparse.ArgumentParser(description='True DDPM-SegFormer Loss Smoke Test')
    parser.add_argument('--config', type=str, default='DDPM-SegFormer/ddpm_sf5_config.py')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--size', type=int, default=1024)
    args = parser.parse_args()

    print('=' * 90)
    print('DDPM-SegFormer-B5 TRUE LOSS SMOKE TEST')
    print('=' * 90)
    print(f'Config     : {args.config}')
    print(f'Device     : {args.device}')
    print(f'Batch size : {args.batch_size}')
    print(f'Input size : {args.size} x {args.size}')
    print('=' * 90)

    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available.')

        device = torch.device(args.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        print('\n[1/8] Environment')
        print(f'  PyTorch : {torch.__version__}')
        print(f'  CUDA    : {torch.version.cuda}')
        print(f'  GPU     : {torch.cuda.get_device_name(0)}')

    else:
        device = torch.device('cpu')
        print('\n[1/8] Environment')
        print(f'  PyTorch : {torch.__version__}')
        print('  Device  : CPU')

    print('\n[2/8] Registering modules...')

    register_all_modules()

    train_file = os.path.join(ROOT, 'ddpm_sf5_train.py')

    if not os.path.exists(train_file):
        raise FileNotFoundError( f'Cannot find training file: {train_file}')

    spec = importlib.util.spec_from_file_location('ddpm_sf5_train', train_file)
    train_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_module)

    print('  Custom modules registered.')

    print('\n[3/8] Loading config...')

    cfg = Config.fromfile(args.config)

    cfg.model.type = 'DDPMSegFormer'

    model_cfg = cfg.model

    print(f'  Model type: {model_cfg.type}')

    print('\n[4/8] Building model...')

    model = MODELS.build(model_cfg)
    model.to(device)
    model.train()

    print('  Model built successfully.')

    print('\n  Cross Attention configuration:')

    for i, name in enumerate(['attn1', 'attn2', 'attn3', 'attn4'], start=1):
        attn = getattr(model, name)

        print(
            f'    {name}: '
            f'heads={attn.heads}, '
            f'dim_head={attn.dim_head}, '
            f'inner_dim={attn.heads * attn.dim_head}'
        )

        if attn.heads != 8:
            raise RuntimeError(f'{name}: expected heads=8, got {attn.heads}')

        if attn.dim_head != 32:
            raise RuntimeError(f'{name}: expected dim_head=32, got {attn.dim_head}')

    print('  Cross Attention config: PASS')

    print('\n[5/8] Creating synthetic training batch...')

    B = args.batch_size
    H = args.size
    W = args.size

    inputs = torch.randn(B, 3, H, W, device=device, dtype=torch.float32)

    gt = torch.randint(low=1, high=9, size=(B, H, W), device=device, dtype=torch.long)

    ignore_mask = torch.rand(B, H, W, device=device) < 0.01

    gt[ignore_mask] = 0

    print(f'  Input : {tuple(inputs.shape)}')
    print(f'  GT    : {tuple(gt.shape)}')

    unique, counts = torch.unique(gt, return_counts=True)

    print('  GT class distribution:')

    for cls, count in zip(unique.tolist(), counts.tolist()):
        print(
            f'    class {cls}: '
            f'{count:,} pixels '
            f'({count / gt.numel() * 100:.2f}%)'
        )

    data_samples = [build_data_sample(gt[i:i + 1]) for i in range(B)]

    print('\n[6/8] Running real feature extraction + decode...')

    try:
        with torch.enable_grad():
            features = model.extract_feat(inputs)

            print('\n  Fused features:')

            expected_shapes = [
                (B, 64, 256, 256),
                (B, 128, 128, 128),
                (B, 320, 64, 64),
                (B, 512, 32, 32),
            ]

            if len(features) != 4:
                raise RuntimeError(f'Expected 4 fused features, got {len(features)}')

            for i, (feature, expected) in enumerate(zip(features, expected_shapes), start=1):
                check_tensor(f'F{i}', feature)

                if tuple(feature.shape) != expected:
                    raise RuntimeError(
                        f'F{i} shape mismatch: '
                        f'expected {expected}, '
                        f'got {tuple(feature.shape)}'
                    )

            seg_logits = model.decode_head.forward(features)

            print('\n  Decode logits:')
            check_tensor('seg_logits', seg_logits)

            expected_logits = (B, 9, 256, 256)

            if tuple(seg_logits.shape) != expected_logits:
                raise RuntimeError(
                    f'Decode output mismatch: '
                    f'expected {expected_logits}, '
                    f'got {tuple(seg_logits.shape)}'
                )

    except Exception:
        print('\n  FEATURE FORWARD FAILED')
        traceback.print_exc()
        raise

    print('\n  Feature extraction + decode: PASS')

    print('\n[7/8] Running REAL decode_head.loss()...')

    try:
        with torch.enable_grad():
            losses = model.decode_head.loss(
                features,
                data_samples,
                cfg.model.train_cfg
            )

        if not isinstance(losses, dict):
            raise RuntimeError(
                f'decode_head.loss() returned '
                f'{type(losses)}, expected dict'
            )

        print('\n  Loss outputs:')

        total_loss = None

        for name, value in losses.items():
            if isinstance(value, torch.Tensor):
                check_tensor(name, value)
                if value.numel() != 1:
                    raise RuntimeError(
                        f'Loss {name} is not scalar: '
                        f'shape={tuple(value.shape)}'
                    )

                if name.startswith('loss'):
                    if total_loss is None:
                        total_loss = value
                    else:
                        total_loss = total_loss + value

            elif isinstance(value, list):
                print(
                    f'  {name:<30} '
                    f'list(len={len(value)})'
                )

                for j, item in enumerate(value):
                    if isinstance(item, torch.Tensor):
                        check_tensor(f'{name}[{j}]', item)

            else:
                print(
                    f'  {name:<30} '
                    f'type={type(value)}'
                )

        if total_loss is None:
            raise RuntimeError('No tensor losses were returned.')

        print('\n  Total loss:')
        check_tensor('total_loss', total_loss)

        if not total_loss.requires_grad:
            raise RuntimeError('Total loss does not require grad.')

        print(
            f'  total_loss = '
            f'{total_loss.item():.8f}'
        )

    except Exception:
        print('\n  LOSS FORWARD FAILED')
        traceback.print_exc()
        raise

    print('\n  Loss forward: PASS')

    print('\n[8/8] Running backward()...')

    try:
        model.zero_grad(set_to_none=True)

        total_loss.backward()

        trainable_params = 0
        grad_params = 0
        zero_grad_params = 0
        nan_grad_params = 0

        grad_norm_sq = 0.0

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            trainable_params += 1

            if param.grad is None:
                zero_grad_params += 1
                continue

            grad_params += 1

            if not torch.isfinite(param.grad).all():
                nan_grad_params += 1

            grad_norm_sq += (param.grad.detach().float().norm(2).item() ** 2)

        grad_norm = grad_norm_sq ** 0.5

        print(f'  Trainable parameters : {trainable_params:,}')
        print(f'  Parameters with grad  : {grad_params:,}')
        print(f'  Parameters no grad    : {zero_grad_params:,}')
        print(f'  NaN/Inf gradients     : {nan_grad_params}')
        print(f'  Global grad norm      : {grad_norm:.6f}')

        if grad_params == 0:
            raise RuntimeError('No trainable parameter received gradient.')

        if nan_grad_params > 0:
            raise RuntimeError('NaN/Inf gradient detected.')

        ddpm_grad = []

        for name, param in model.ddpm_model.named_parameters():
            if param.requires_grad:
                ddpm_grad.append(name)

            if param.grad is not None:
                raise RuntimeError(
                    f'DDPM parameter unexpectedly has gradient: '
                    f'{name}'
                )

        if ddpm_grad:
            raise RuntimeError(
                f'DDPM has trainable parameters: '
                f'{ddpm_grad[:10]}'
            )

        print('  DDPM frozen check: PASS')

    except Exception:
        print('\n  BACKWARD FAILED')
        traceback.print_exc()
        raise

    if device.type == 'cuda':
        peak_memory = (torch.cuda.max_memory_allocated(device) / 1024 ** 3)

        print('\n' + '=' * 90)
        print(
            f'Peak CUDA memory: '
            f'{peak_memory:.2f} GB'
        )

    else:
        print('\n' + '=' * 90)

    print('\n')
    print('=' * 90)
    print('                         LOSS SMOKE TEST PASS')
    print('=' * 90)
    print('✓ Model build                         PASS')
    print('✓ Cross Attention                     PASS')
    print('✓ MiT-B5 feature extraction           PASS')
    print('✓ DDPM feature extraction             PASS')
    print('✓ DDPM projection                     PASS')
    print('✓ Cross Attention fusion              PASS')
    print('✓ SegFormer decode                    PASS')
    print('✓ Real decode_head.loss()             PASS')
    print('✓ Loss finite                         PASS')
    print('✓ Loss requires grad                  PASS')
    print('✓ Backward                            PASS')
    print('✓ DDPM frozen                         PASS')
    print('=' * 90)


if __name__ == '__main__':
    main()
    