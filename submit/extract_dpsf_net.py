import re
import torch
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path


DOMAIN_DIR = Path('submit/work_dirs/domain_resnet18')
DDPM_DIR = Path('submit/work_dirs/ddpm_pretrained')


def find_best_checkpoint(directory):
    candidates = []

    for path in directory.glob('*.pth'):
        if re.match(r'^best.*\.pth$', path.name):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"未找到 best checkpoint: {directory}")

    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    print(f"[Find] {directory}")
    for path in candidates:
        print(f"  {path.name}")

    return candidates[0]


def extract_resnet18_domain(checkpoint):
    if 'state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'state_dict'")

    state_dict = checkpoint['state_dict']
    domain_state_dict = {}

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith('backbone.'):
            domain_state_dict['domain.' + name[len('backbone.'):]] = param.cpu()

    if not domain_state_dict:
        raise RuntimeError("未找到 ResNet18 backbone 参数")

    print(f"[ResNet18] Extracted {len(domain_state_dict)} keys")

    return domain_state_dict


def extract_ddpm_unet(checkpoint):
    if 'ema_state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'ema_state_dict'")

    ema_state_dict = checkpoint['ema_state_dict']
    unet_state_dict = {}

    for name, param in ema_state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith('unet.'):
            unet_state_dict[name] = param.cpu()

    if not unet_state_dict:
        raise RuntimeError("未找到 DDPM U-Net 参数")

    print(f"[DDPM U-Net] Extracted {len(unet_state_dict)} keys")

    return unet_state_dict


def main():
    print('=' * 80)
    print('DPSF-Net Core Parameter Extraction')
    print('=' * 80)

    domain_path = find_best_checkpoint(DOMAIN_DIR)
    ddpm_path = find_best_checkpoint(DDPM_DIR)

    print(f"\n[Load] Domain checkpoint: {domain_path}")
    domain_checkpoint = torch.load(domain_path, map_location='cpu', weights_only=False)

    print(f"[Load] DDPM checkpoint:   {ddpm_path}")
    ddpm_checkpoint = torch.load(ddpm_path, map_location='cpu', weights_only=False)

    print('\n[Extract]')
    domain_state_dict = extract_resnet18_domain(domain_checkpoint)
    ddpm_state_dict = extract_ddpm_unet(ddpm_checkpoint)

    print('\n[Summary]')
    print(f"Domain ResNet18: {len(domain_state_dict)} keys")
    print(f"DDPM U-Net:      {len(ddpm_state_dict)} keys")

    print('\n[Validation]')

    domain_params = sum(v.numel() for v in domain_state_dict.values())
    ddpm_params = sum(v.numel() for v in ddpm_state_dict.values())

    print(f"Domain ResNet18 parameters: {domain_params:,} ({domain_params / 1e6:.2f} M)")
    print(f"DDPM U-Net parameters:      {ddpm_params:,} ({ddpm_params / 1e6:.2f} M)")

    assert len(domain_state_dict) > 0
    assert len(ddpm_state_dict) > 0

    assert all(k.startswith('domain.') for k in domain_state_dict)
    assert all(k.startswith('unet.') for k in ddpm_state_dict)

    print('[OK] Core parameters extracted successfully.')

    return domain_state_dict, ddpm_state_dict


if __name__ == '__main__':
    main()
