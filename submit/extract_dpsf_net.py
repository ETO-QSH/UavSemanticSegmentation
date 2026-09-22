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


class XGBRerankTorch(nn.Module):
    def __init__(self, tree_cache_path):
        super().__init__()

        data = np.load(tree_cache_path, allow_pickle=False)

        self.num_features = int(data['num_features'][0])
        self.num_classes = int(data['num_classes'][0])
        self.num_nodes = int(data['feature'].shape[0])
        self.num_trees = int(data['tree_classes'].shape[0])

        self.register_buffer('feature', torch.from_numpy(data['feature'].astype(np.int16, copy=False)))
        self.register_buffer('threshold', torch.from_numpy(data['threshold'].astype(np.float32, copy=False)))
        self.register_buffer('left', torch.from_numpy(data['left'].astype(np.int32, copy=False)))
        self.register_buffer('right', torch.from_numpy(data['right'].astype(np.int32, copy=False)))
        self.register_buffer('default', torch.from_numpy(data['default'].astype(np.int32, copy=False)))
        self.register_buffer('leaf', torch.from_numpy(data['leaf'].astype(np.float32, copy=False)))
        self.register_buffer('tree_offsets', torch.from_numpy(data['tree_offsets'].astype(np.int64, copy=False)))
        self.register_buffer('tree_classes', torch.from_numpy(data['tree_classes'].astype(np.int16, copy=False)))
        self.register_buffer('base_score', torch.from_numpy(data['base_score'].astype(np.float32, copy=False)))

        data.close()

    def _predict_tree(self, X):
        batch_size, num_samples, _ = X.shape
        X = X.reshape(-1, self.num_features)

        predictions = self.base_score.unsqueeze(0).expand(X.shape[0], -1).clone()

        for tree_id in range(self.num_trees):
            tree_class = int(self.tree_classes[tree_id].item())

            if tree_class < 0 or tree_class >= self.num_classes:
                continue

            node = torch.zeros(X.shape[0], dtype=torch.int32, device=X.device)
            begin = int(self.tree_offsets[tree_id].item())

            while True:
                global_node = begin + node.long()
                split_feature = self.feature[global_node]

                leaf_mask = split_feature < 0

                if leaf_mask.any():
                    predictions[leaf_mask, tree_class] += self.leaf[global_node[leaf_mask]]

                if leaf_mask.all():
                    break

                active = ~leaf_mask
                active_idx = torch.nonzero(active, as_tuple=False).squeeze(1)

                active_node = global_node[active_idx]
                active_feature = split_feature[active_idx].long()
                values = X[active_idx, active_feature]

                next_node = torch.empty_like(node[active_idx])

                missing = torch.isnan(values) | torch.isinf(values)

                if missing.any():
                    next_node[missing] = self.default[active_node[missing]]

                valid = ~missing

                if valid.any():
                    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
                    valid_nodes = active_node[valid_idx]
                    valid_values = values[valid_idx]

                    go_left = valid_values < self.threshold[valid_nodes]

                    next_node[valid_idx] = torch.where(
                        go_left,
                        self.left[valid_nodes],
                        self.right[valid_nodes]
                    )

                node[active_idx] = next_node

        return predictions.reshape(batch_size, num_samples, self.num_classes)

    def forward(self, x):
        if x.shape[-1] != self.num_features:
            raise RuntimeError(f'Invalid XGB input features: expected {self.num_features}, got {x.shape[-1]}')

        logits = self._predict_tree(x)
        return torch.softmax(logits, dim=-1)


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
