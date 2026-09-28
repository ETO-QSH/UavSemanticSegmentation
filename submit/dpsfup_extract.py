import re
import torch
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path


DOMAIN_DIR = Path('submit/work_dirs/domain_resnet18')
DDPM_DIR = Path('submit/work_dirs/ddpm_pretrained')
LOVEDA_DIR = Path('submit/work_dirs/ddpm_sf5_loveda')
UVDD_DIR = Path('submit/work_dirs/upernet_swin_uvdd')
OUTPUT_PATH = Path('submit/output/DPSFUPNET.pth')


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

        if name.startswith('backbone.') or name.startswith('decode_head.'):
            domain_state_dict['domain.' + name] = param.cpu()

    if not domain_state_dict:
        raise RuntimeError("未找到 ResNet18 Domain 参数")

    print(f"[Domain] Extracted {len(domain_state_dict)} keys")

    return domain_state_dict


def extract_ddpm_sf5(checkpoint):
    if 'state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'state_dict'")

    state_dict = checkpoint['state_dict']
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


def extract_upernet_swin_uvdd(checkpoint):
    if 'state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'state_dict'")

    state_dict = checkpoint['state_dict']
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


class XGBRerankFast(nn.Module):
    def __init__(self, pth_path, chunk_size=65536):
        super().__init__()

        data = torch.load(pth_path, map_location='cpu', weights_only=False)

        self.num_features = int(data['num_features'])
        self.num_classes = int(data['num_classes'])
        self.num_trees = int(data['num_trees'])
        self.trees_per_class = int(data['trees_per_class'])
        self.max_depth = int(data['max_depth'])
        self.chunk_size = chunk_size

        num_trees_flat = self.num_classes * self.trees_per_class

        for depth in range(self.max_depth):
            self.register_buffer(f'split_feature_{depth}', data['split_feature'][depth].reshape(num_trees_flat, -1).long())
            self.register_buffer(f'split_threshold_{depth}', data['split_threshold'][depth].reshape(num_trees_flat, -1).float())
            self.register_buffer(f'split_default_{depth}', data['split_default'][depth].reshape(num_trees_flat, -1).long())

        self.register_buffer('leaf_table', data['leaf_table'].reshape(num_trees_flat, -1).float())
        self.register_buffer('base_score', data['base_score'].float())

    @torch.no_grad()
    def _predict_chunk(self, X):
        num_samples = X.shape[0]
        num_trees_flat = self.num_classes * self.trees_per_class

        path = torch.zeros((num_samples, num_trees_flat), dtype=torch.long, device=X.device)

        invalid = torch.isnan(X) | torch.isinf(X)

        for depth in range(self.max_depth):
            split_feature = getattr(self, f'split_feature_{depth}')
            split_threshold = getattr(self, f'split_threshold_{depth}')
            split_default = getattr(self, f'split_default_{depth}')

            feature = torch.gather(split_feature.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)
            threshold = torch.gather(split_threshold.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)
            default_right = torch.gather(split_default.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)

            safe_feature = feature.clamp_min(0)

            values = torch.gather(X, 1, safe_feature)
            missing = torch.gather(invalid, 1, safe_feature)

            go_right = torch.where(missing, default_right.bool(), values >= threshold)

            active = feature >= 0

            go_right = torch.where(active, go_right, torch.zeros_like(go_right))

            path = path * 2 + go_right.long()

        leaf_values = torch.gather(self.leaf_table.unsqueeze(0).expand(num_samples, -1, -1), 2, path.unsqueeze(-1)).squeeze(-1)

        logits = leaf_values.view(num_samples, self.num_classes, self.trees_per_class).sum(dim=2) + self.base_score

        return logits

    @torch.no_grad()
    def forward(self, x):
        original_shape = x.shape

        x = x.reshape(-1, self.num_features)

        outputs = []

        for start in range(0, x.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, x.shape[0])

            logits = self._predict_chunk(x[start:end])

            outputs.append(torch.argmax(logits, dim=-1))

        return torch.cat(outputs, dim=0).reshape(*original_shape[:-1])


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
    