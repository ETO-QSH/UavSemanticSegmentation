import re
import torch
import numpy as np

from pathlib import Path


DOMAIN_DIR = Path('submit/work_dirs/domain_resnet18')
DDPM_DIR = Path('submit/work_dirs/ddpm_pretrained')
LOVEDA_DIR = Path('submit/work_dirs/ddpm_sf5_loveda')
UVDD_DIR = Path('submit/work_dirs/segformer_uvdd')
OUTPUT_PATH = Path('submit/output/DPSFNet.pth')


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
    if 'ema_state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'ema_state_dict'")

    state_dict = checkpoint['ema_state_dict']
    domain_state_dict = {}

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith(('backbone.', 'decode_head.')):
            domain_state_dict['domain.' + name] = param.cpu()

    if not domain_state_dict:
        raise RuntimeError("未找到 ResNet18 Domain 参数")

    print(f"[Domain] Extracted {len(domain_state_dict)} keys")

    return domain_state_dict


def extract_ddpm_sf5(checkpoint):
    if 'ema_state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'ema_state_dict'")

    state_dict = checkpoint['ema_state_dict']
    loveda_state_dict = {}

    KEEP_PREFIXES = (
        'ddpm_model.',
        'backbone.',
        'ddpm_timestep_fusion.',
        'prior_fusion.',
        'prior_head.',
        'prior_injection.',
        'attn1.',
        'attn2.',
        'attn3.',
        'attn4.',
        'fusion_norm1.',
        'fusion_norm2.',
        'fusion_norm3.',
        'fusion_norm4.',
        'decode_head.',
    )

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith(KEEP_PREFIXES):
            loveda_state_dict['loveda.' + name] = param.cpu()

    if not loveda_state_dict:
        raise RuntimeError("未找到 DDPM-SegFormer 参数")

    print(f"[LoveDA] Extracted {len(loveda_state_dict)} keys")

    return loveda_state_dict


def extract_sf5_uvdd_lite(checkpoint):
    if 'ema_state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'ema_state_dict'")

    state_dict = checkpoint['ema_state_dict']
    uvdd_state_dict = {}

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith(('backbone.', 'decode_head.')):
            uvdd_state_dict['uvdd.' + name] = param.cpu()

    if not uvdd_state_dict:
        raise RuntimeError("未找到 SegFormer-B5 UVDD 参数")

    print(f"[UVDD] Extracted {len(uvdd_state_dict)} keys")

    return uvdd_state_dict


def extract_upernet_swin_uvdd(checkpoint):
    if 'ema_state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'ema_state_dict'")

    state_dict = checkpoint['ema_state_dict']
    uvdd_state_dict = {}

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith(('backbone.', 'decode_head.')):
            uvdd_state_dict['uvdd.' + name] = param.cpu()

    if not uvdd_state_dict:
        raise RuntimeError("未找到 UPerNet-Swin 参数")

    print(f"[UVDD] Extracted {len(uvdd_state_dict)} keys")

    return uvdd_state_dict


def main():
    print('=' * 80)
    print('DPSF-Net Core Parameter Extraction')
    print('=' * 80)

    domain_path = find_best_checkpoint(DOMAIN_DIR)
    loveda_path = find_best_checkpoint(LOVEDA_DIR)
    uvdd_path = find_best_checkpoint(UVDD_DIR)

    print(f"\n[Load] Domain checkpoint:  {domain_path}")
    domain_checkpoint = torch.load(domain_path, map_location='cpu', weights_only=False)

    print(f"[Load] LoveDA checkpoint:  {loveda_path}")
    loveda_checkpoint = torch.load(loveda_path, map_location='cpu', weights_only=False)

    print(f"[Load] UVDD checkpoint:    {uvdd_path}")
    uvdd_checkpoint = torch.load(uvdd_path, map_location='cpu', weights_only=False)

    print('\n[Extract]')

    domain_state_dict = extract_resnet18_domain(domain_checkpoint)
    loveda_state_dict = extract_ddpm_sf5(loveda_checkpoint)
    uvdd_state_dict = extract_upernet_swin_uvdd(uvdd_checkpoint)

    print('\n[Summary]')
    print(f"Domain:  {len(domain_state_dict)} keys")
    print(f"LoveDA:  {len(loveda_state_dict)} keys")
    print(f"UVDD:    {len(uvdd_state_dict)} keys")

    print('\n[Validation]')

    domain_params = sum(v.numel() for v in domain_state_dict.values())
    loveda_params = sum(v.numel() for v in loveda_state_dict.values())
    uvdd_params = sum(v.numel() for v in uvdd_state_dict.values())

    print(f"Domain parameters: {domain_params:,} ({domain_params / 1e6:.2f} M)")
    print(f"LoveDA parameters: {loveda_params:,} ({loveda_params / 1e6:.2f} M)")
    print(f"UVDD parameters:   {uvdd_params:,} ({uvdd_params / 1e6:.2f} M)")
    print(f"Total parameters:  {domain_params + loveda_params + uvdd_params:,} ({(domain_params + loveda_params + uvdd_params) / 1e6:.2f} M)")

    assert len(domain_state_dict) > 0
    assert len(loveda_state_dict) > 0
    assert len(uvdd_state_dict) > 0

    assert all(k.startswith('domain.') for k in domain_state_dict)
    assert all(k.startswith('loveda.') for k in loveda_state_dict)
    assert all(k.startswith('uvdd.') for k in uvdd_state_dict)

    merged_state_dict = {}

    for name, param in domain_state_dict.items():
        if name in merged_state_dict:
            raise RuntimeError(f"Duplicate parameter key: {name}")
        merged_state_dict[name] = param

    for name, param in loveda_state_dict.items():
        if name in merged_state_dict:
            raise RuntimeError(f"Duplicate parameter key: {name}")
        merged_state_dict[name] = param

    for name, param in uvdd_state_dict.items():
        if name in merged_state_dict:
            raise RuntimeError(f"Duplicate parameter key: {name}")
        merged_state_dict[name] = param

    print('\n[Merge]')
    print(f"Merged keys: {len(merged_state_dict)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged_state_dict, OUTPUT_PATH)

    print(f"[Save] {OUTPUT_PATH}")

    print('\n[Prefix Check]')
    domain_keys = [k for k in merged_state_dict if k.startswith('domain.')]
    loveda_keys = [k for k in merged_state_dict if k.startswith('loveda.')]
    uvdd_keys = [k for k in merged_state_dict if k.startswith('uvdd.')]

    print(f"domain.* : {len(domain_keys)}")
    print(f"loveda.* : {len(loveda_keys)}")
    print(f"uvdd.*   : {len(uvdd_keys)}")

    print('\n[OK] DPSF-Net unified state_dict created successfully.')

    return merged_state_dict


if __name__ == '__main__':
    main()
    