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


def extract_ddpm_sf5(checkpoint):
    if 'state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'state_dict'")

    state_dict = checkpoint['state_dict']
    ddpm_sf5_state_dict = {}

    KEEP_PREFIXES = (
        'ddpm_model.',
        'backbone.',
        'ddpm_timestep_fusion.',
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
            ddpm_sf5_state_dict[name] = param.cpu()

    if not ddpm_sf5_state_dict:
        raise RuntimeError("未找到 DDPM-SegFormer 参数")

    print(f"[DDPM-SegFormer] Extracted {len(ddpm_sf5_state_dict)} keys")

    return ddpm_sf5_state_dict


def extract_upernet_swin_uvdd(checkpoint):
    if 'state_dict' not in checkpoint:
        raise KeyError("Checkpoint 中不存在 'state_dict'")

    state_dict = checkpoint['state_dict']
    upernet_swin_state_dict = {}

    for name, param in state_dict.items():
        if not torch.is_tensor(param):
            continue

        name = name.removeprefix('module.')

        if name.startswith(('backbone.', 'decode_head.')):
            upernet_swin_state_dict[name] = param.cpu()

    if not upernet_swin_state_dict:
        raise RuntimeError("未找到 UPerNet-Swin 参数")

    print(f"[UPerNet-Swin] Extracted {len(upernet_swin_state_dict)} keys")

    return upernet_swin_state_dict


class XGBRerank(nn.Module):
    def __init__(self, pth_path, chunk_size=65536):
        super().__init__()

        data = torch.load(pth_path, map_location='cpu', weights_only=False)

        self.num_features = int(data['num_features'])
        self.num_classes = int(data['num_classes'])
        self.num_trees = int(data['num_trees'])
        self.trees_per_class = int(data['trees_per_class'])
        self.max_depth = int(data['max_depth'])
        self.chunk_size = chunk_size

        for depth in range(self.max_depth):
            self.register_buffer(f'split_feature_{depth}', data['split_feature'][depth].long())
            self.register_buffer(f'split_threshold_{depth}', data['split_threshold'][depth].float())
            self.register_buffer(f'split_default_{depth}', data['split_default'][depth].long())

        self.register_buffer('leaf_table', data['leaf_table'].float())
        self.register_buffer('base_score', data['base_score'].float())

    @torch.no_grad()
    def _predict_chunk(self, X):
        num_samples = X.shape[0]

        path = torch.zeros((num_samples, self.num_classes, self.trees_per_class), dtype=torch.long, device=X.device)

        X_expand = X.unsqueeze(1).unsqueeze(1).expand(-1, self.num_classes, self.trees_per_class, -1)

        for depth in range(self.max_depth):
            split_feature = getattr(self, f'split_feature_{depth}')
            split_threshold = getattr(self, f'split_threshold_{depth}')
            split_default = getattr(self, f'split_default_{depth}')

            split_feature = split_feature.unsqueeze(0).expand(num_samples, -1, -1, -1)
            split_threshold = split_threshold.unsqueeze(0).expand(num_samples, -1, -1, -1)
            split_default = split_default.unsqueeze(0).expand(num_samples, -1, -1, -1)

            feature = torch.gather(split_feature, 3, path.unsqueeze(-1)).squeeze(-1)
            threshold = torch.gather(split_threshold, 3, path.unsqueeze(-1)).squeeze(-1)
            default_right = torch.gather(split_default, 3, path.unsqueeze(-1)).squeeze(-1)

            safe_feature = feature.clamp_min(0)

            values = torch.gather(X_expand, 3, safe_feature.unsqueeze(-1)).squeeze(-1)

            missing = torch.isnan(values) | torch.isinf(values)

            go_right = torch.where(missing, default_right.bool(), values >= threshold)

            active = feature >= 0

            go_right = torch.where(active, go_right, torch.zeros_like(go_right))

            path = path * 2 + go_right.long()

        leaf_table = self.leaf_table.unsqueeze(0).expand(num_samples, -1, -1, -1)

        leaf_values = torch.gather(leaf_table, 3, path.unsqueeze(-1)).squeeze(-1)

        logits = self.base_score.unsqueeze(0).expand(num_samples, -1).clone()

        logits = logits + leaf_values.sum(dim=2)

        return logits

    @torch.no_grad()
    def forward(self, x):
        original_shape = x.shape

        x = x.reshape(-1, self.num_features)

        outputs = []

        for start in range(0, x.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, x.shape[0])

            logits = self._predict_chunk(x[start:end])

            outputs.append(torch.softmax(logits, dim=-1))

        return torch.cat(outputs, dim=0).reshape(*original_shape[:-1], self.num_classes)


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

        path = torch.zeros((num_samples, self.num_classes * self.trees_per_class), dtype=torch.long, device=X.device)

        invalid = torch.isnan(X) | torch.isinf(X)

        for depth in range(self.max_depth):
            split_feature = getattr(self, f'split_feature_{depth}')
            split_threshold = getattr(self, f'split_threshold_{depth}')
            split_default = getattr(self, f'split_default_{depth}')

            feature = split_feature[path]
            threshold = split_threshold[path]
            default_right = split_default[path]

            safe_feature = feature.clamp_min(0)

            values = torch.gather(X, 1, safe_feature)
            missing = torch.gather(invalid, 1, safe_feature)

            go_right = torch.where(missing, default_right.bool(), values >= threshold)

            active = feature >= 0

            go_right = torch.where(active, go_right, torch.zeros_like(go_right))

            path = path * 2 + go_right.long()

        leaf_values = self.leaf_table[path]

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
