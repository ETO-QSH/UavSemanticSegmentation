#!/usr/bin/env python3
import os
import sys
import torch

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.config import Config
from mmengine.runner import Runner

from mmseg.utils import register_all_modules


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'DDPM-SegFormer'))

TRAIN_SCRIPT = os.path.join(ROOT, 'DDPM-SegFormer', 'ddpm_sf5_train.py')
CONFIG = os.path.join(ROOT, 'DDPM-SegFormer', 'ddpm_sf5_config.py')


def main():
    print('=' * 90)
    print('DDPM-SegFormer Forward Smoke Test')
    print('=' * 90)
    print(f'ROOT   : {ROOT}')
    print(f'CONFIG : {CONFIG}')
    print(f'CUDA   : {torch.cuda.is_available()}')

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available.')

    device = torch.device('cuda')

    print('\n[1/7] Import training module...')

    train_dir = os.path.dirname(TRAIN_SCRIPT)
    train_file = os.path.basename(TRAIN_SCRIPT)

    module_name = os.path.splitext(train_file)[0]

    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)

    __import__(module_name)

    print(f'Imported: {module_name}')

    print('\n[2/7] Register modules...')

    register_all_modules()

    print('\n[3/7] Load config...')

    cfg = Config.fromfile(CONFIG)
    cfg.work_dir = os.path.join(ROOT, 'DDPM-SegFormer/work_dirs/smoke_test')

    cfg.model.type = 'DDPMSegFormer'

    print('Model type:', cfg.model.type)

    print('\n[4/7] Build model...')

    cfg.train_cfg.max_epochs = 1
    cfg.val_interval = 999999

    if hasattr(cfg, 'default_hooks') and 'checkpoint' in cfg.default_hooks:
        cfg.default_hooks.checkpoint.interval = 999999

    runner = Runner.from_cfg(cfg)

    model = runner.model.to(device)
    model.eval()

    print('Model built successfully.')

    print('\n[5/7] Check Cross Attention...')

    print(f'attn1: heads={model.attn1.heads}, dim_head={model.attn1.dim_head}')
    print(f'attn2: heads={model.attn2.heads}, dim_head={model.attn2.dim_head}')
    print(f'attn3: heads={model.attn3.heads}, dim_head={model.attn3.dim_head}')
    print(f'attn4: heads={model.attn4.heads}, dim_head={model.attn4.dim_head}')

    assert model.attn1.heads == 8
    assert model.attn2.heads == 8
    assert model.attn3.heads == 8
    assert model.attn4.heads == 8

    assert model.attn1.dim_head == 32
    assert model.attn2.dim_head == 32
    assert model.attn3.dim_head == 32
    assert model.attn4.dim_head == 32

    print('Cross Attention config: OK')

    print('\n[6/7] Running forward...')
    print('Input: [1, 3, 1024, 1024]')
    print('-' * 90)

    inputs = torch.randn(1, 3, 1024, 1024, device=device)

    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        transformer_features = model.backbone(inputs)

        print('\nMiT-B5 features:')

        for i, x in enumerate(transformer_features):
            print(
                f'  T{i + 1}: '
                f'shape={tuple(x.shape)}, '
                f'dtype={x.dtype}'
            )

        ddpm_features_list = []

        for t in model.ddpm_timestep:
            timestep = torch.full((inputs.shape[0],), t, device=device, dtype=torch.long)
            features = model.ddpm_model(inputs, timestep=timestep)
            ddpm_features_list.append(features)

        ddpm_features = {
            key: torch.stack(
                [f[key] for f in ddpm_features_list],
                dim=0
            ).mean(dim=0)
            for key in ddpm_features_list[0]
        }

        print('\nDDPM features:')

        for key, x in ddpm_features.items():
            print(
                f'  {key}: '
                f'shape={tuple(x.shape)}, '
                f'dtype={x.dtype}'
            )

        projected = model.projection(ddpm_features)

        print('\nProjected DDPM features:')

        for key, x in projected.items():
            print(
                f'  {key}: '
                f'shape={tuple(x.shape)}, '
                f'dtype={x.dtype}'
            )

        t1, t2, t3, t4 = transformer_features

        d12 = projected['D12']
        d3 = projected['D3']
        d4 = projected['D4']
        d5 = projected['D5']

        print('\nCross Attention:')

        m1 = model.attn1(t1, d12)
        print(f'  M1: shape={tuple(m1.shape)}')

        m2 = model.attn2(t2, d3)
        print(f'  M2: shape={tuple(m2.shape)}')

        m3 = model.attn3(t3, d4)
        print(f'  M3: shape={tuple(m3.shape)}')

        m4 = model.attn4(t4, d5)
        print(f'  M4: shape={tuple(m4.shape)}')

        f1 = model.fusion_norm1(t1 + m1)
        f2 = model.fusion_norm2(t2 + m2)
        f3 = model.fusion_norm3(t3 + m3)
        f4 = model.fusion_norm4(t4 + m4)

        features = (f1, f2, f3, f4)

        print('\nFused features:')

        for i, x in enumerate(features):
            print(
                f'  F{i + 1}: '
                f'shape={tuple(x.shape)}'
            )

        output = model.decode_head.forward(features)

        print('\nDecode output:')

        if isinstance(output, torch.Tensor):
            print(
                f'  shape={tuple(output.shape)}, '
                f'dtype={output.dtype}'
            )
        elif isinstance(output, (tuple, list)):
            for i, x in enumerate(output):
                if isinstance(x, torch.Tensor):
                    print(
                        f'  output[{i}]: '
                        f'shape={tuple(x.shape)}, '
                        f'dtype={x.dtype}'
                    )
                else:
                    print(f'  output[{i}]: {type(x)}')
        else:
            print('  type:', type(output))

    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 3

    print('\n[7/7] Final checks...')
    print('=' * 90)

    assert len(transformer_features) == 4
    assert len(projected) == 4

    assert m1.shape == t1.shape
    assert m2.shape == t2.shape
    assert m3.shape == t3.shape
    assert m4.shape == t4.shape

    assert f1.shape == t1.shape
    assert f2.shape == t2.shape
    assert f3.shape == t3.shape
    assert f4.shape == t4.shape

    if isinstance(output, torch.Tensor):
        assert output.shape[0] == 1
        assert output.shape[1] == 9

    print('✓ MiT-B5 forward                    PASS')
    print('✓ DDPM feature extraction           PASS')
    print('✓ DDPM projection                   PASS')
    print('✓ Cross Attention stage 1           PASS')
    print('✓ Cross Attention stage 2           PASS')
    print('✓ Cross Attention stage 3           PASS')
    print('✓ Cross Attention stage 4           PASS')
    print('✓ Feature fusion                    PASS')
    print('✓ SegFormer decode head             PASS')
    print('-' * 90)
    print(f'Peak CUDA memory: {peak_memory:.2f} GB')
    print('=' * 90)
    print('              FORWARD SMOKE TEST PASS')
    print('=' * 90)


if __name__ == '__main__':
    main()
    