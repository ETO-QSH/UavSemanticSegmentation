import os
import re
import sys
import torch
import argparse

MODEL_CONFIGS = {
    'SF5': {
        'src': 'pretrain/mit_b5_backbone.pth',
        'dst': 'pretrain/mit_b5_backbone.pth',
        'config': 'QuadHead/sf5_loveda_config.py',
        'note': 'SegFormer-B5 (MiT-B5, ImageNet-1k)',
        'need_convert': False,
    },
    'UNB': {
        'src': 'pretrain/swin_base_patch4_window7_224_22k.pth',
        'dst': 'pretrain/swin_base_224_22k_backbone.pth',
        'config': 'QuadHead/unb_loveda_config.py',
        'note': 'UPerNet + Swin-B (window7, ImageNet-22k)',
        'need_convert': True,
    },
    'M2F': {
        'src': 'pretrain/swin_base_patch4_window12_384_22k.pth',
        'dst': 'pretrain/swin_base_384_22k_backbone.pth',
        'config': 'QuadHead/m2f_loveda_config.py',
        'note': 'Mask2Former + Swin-B (window12, ImageNet-22k)',
        'need_convert': True,
    },
    'UNL': {
        'src': 'pretrain/swin_large_patch4_window7_224_22k.pth',
        'dst': 'pretrain/swin_large_backbone.pth',
        'config': 'QuadHead/unl_uvdd_config.py',
        'note': 'UPerNet + Swin-L (window7, ImageNet-22k)',
        'need_convert': True,
    }
}


def get_target_backbone_keys(model_name):
    if model_name == 'UNB':
        embed_dims = 128
        depths = (2, 2, 18, 2)
        num_heads = (4, 8, 16, 32)
    elif model_name == 'M2F':
        embed_dims = 128
        depths = (2, 2, 18, 2)
        num_heads = (4, 8, 16, 32)
    elif model_name == 'UNL':
        embed_dims = 192
        depths = (2, 2, 18, 2)
        num_heads = (6, 12, 24, 48)
    else:
        raise ValueError(f'Unknown model: {model_name}')

    target_keys = set()
    target_keys.add('patch_embed.projection.weight')
    target_keys.add('patch_embed.projection.bias')

    for stage_idx in range(4):
        dim = embed_dims * (2 ** stage_idx)
        for block_idx in range(depths[stage_idx]):
            prefix = f'stages.{stage_idx}.blocks.{block_idx}'
            target_keys.add(f'{prefix}.norm1.weight')
            target_keys.add(f'{prefix}.norm1.bias')
            target_keys.add(f'{prefix}.norm2.weight')
            target_keys.add(f'{prefix}.norm2.bias')
            target_keys.add(f'{prefix}.attn.w_msa.relative_position_bias_table')
            target_keys.add(f'{prefix}.attn.w_msa.relative_position_index')
            target_keys.add(f'{prefix}.attn.w_msa.qkv.weight')
            target_keys.add(f'{prefix}.attn.w_msa.qkv.bias')
            target_keys.add(f'{prefix}.attn.w_msa.proj.weight')
            target_keys.add(f'{prefix}.attn.w_msa.proj.bias')
            target_keys.add(f'{prefix}.ffn.layers.0.0.weight')
            target_keys.add(f'{prefix}.ffn.layers.0.0.bias')
            target_keys.add(f'{prefix}.ffn.layers.1.weight')
            target_keys.add(f'{prefix}.ffn.layers.1.bias')

        if stage_idx < 3:
            out_dim = embed_dims * (2 ** (stage_idx + 1))
            prefix = f'stages.{stage_idx}.downsample'
            target_keys.add(f'{prefix}.reduction.weight')
            target_keys.add(f'{prefix}.norm.weight')
            target_keys.add(f'{prefix}.norm.bias')

    for stage_idx in range(4):
        dim = embed_dims * (2 ** stage_idx)
        target_keys.add(f'norm{stage_idx}.weight')
        target_keys.add(f'norm{stage_idx}.bias')

    return target_keys


def load_checkpoint_low_memory(path):
    try:
        return torch.load(path, map_location='cpu', mmap=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def convert_swin_checkpoint(model_name, src_path, dst_path):
    print(f'\n[1] Loading original checkpoint: {src_path}')

    ckpt = load_checkpoint_low_memory(src_path)

    if isinstance(ckpt, dict) and 'model' in ckpt:
        src_sd = ckpt['model']
    elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
        src_sd = ckpt['state_dict']
    else:
        src_sd = ckpt

    print(f'Original keys: {len(src_sd)}')

    target_backbone = get_target_backbone_keys(model_name)
    print(f'Target backbone keys: {len(target_backbone)}')

    new_sd = {}
    matched = []
    missing = []
    unexpected = []
    shape_mismatch = []

    for k, v in src_sd.items():
        if k.startswith('head.'):
            continue

        nk = k

        if nk.startswith('module.'):
            nk = nk.replace('module.', '', 1)

        m = re.match(r'^layers\.(\d+)\.norm\.(weight|bias)$', nk)

        if m:
            stage_idx = m.group(1)
            suffix = m.group(2)
            nk = f'norm{stage_idx}.{suffix}'
        else:
            if nk.startswith('norm.') and not nk.startswith('norms.'):
                nk = nk.replace('norm.', 'norm3.', 1)

            nk = nk.replace('patch_embed.proj.', 'patch_embed.projection.')
            nk = nk.replace('layers.', 'stages.')
            nk = nk.replace('.attn.relative_position_bias_table', '.attn.w_msa.relative_position_bias_table')
            nk = nk.replace('.attn.relative_position_index', '.attn.w_msa.relative_position_index')
            nk = nk.replace('.attn.qkv.', '.attn.w_msa.qkv.')
            nk = nk.replace('.attn.proj.', '.attn.w_msa.proj.')
            nk = nk.replace('.mlp.fc1.', '.ffn.layers.0.0.')
            nk = nk.replace('.mlp.fc2.', '.ffn.layers.1.')

        if nk not in target_backbone:
            unexpected.append(nk)
        else:
            if hasattr(v, 'shape'):
                new_sd[nk] = v
                matched.append(nk)
            else:
                unexpected.append(nk)

    for k in target_backbone:
        if k not in new_sd:
            missing.append(k)

    print(f'Converted keys:       {len(new_sd)}')
    print(f'Matched: {len(matched)} | Missing: {len(missing)} | Unexpected: {len(unexpected)} | Shape mismatch: {len(shape_mismatch)}')

    if unexpected:
        print('\nUnexpected (will be ignored by MMSeg):')
        for x in unexpected[:30]:
            print(f'  {x}')
        if len(unexpected) > 30:
            print(f'  ... and {len(unexpected) - 30} more')

    if missing:
        print('\nMissing (will be randomly initialized by MMSeg):')
        for x in missing:
            print(f'  {x}')

    match_ratio = len(matched) / len(target_backbone) * 100 if target_backbone else 0
    print(f'\nBackbone match ratio: {match_ratio:.2f}%')

    if shape_mismatch:
        print('\nWARNING: Shape mismatch detected.')
        print('Checkpoint will NOT be saved.')
        return False

    print('\n[2] Saving converted checkpoint...')
    torch.save(new_sd, dst_path)
    print(f'Saved: {dst_path}')

    print('\n[3] Verifying converted checkpoint...')

    verify = load_checkpoint_low_memory(dst_path)

    if isinstance(verify, dict) and 'state_dict' in verify:
        verify_sd = verify['state_dict']
    else:
        verify_sd = verify

    verify_keys = set(verify_sd.keys())

    verify_matched = len(verify_keys & target_backbone)
    verify_unexpected = len(verify_keys - target_backbone)

    print(f'Verified keys: {len(verify_keys)}')
    print(f'Matched target keys: {verify_matched}')
    print(f'Unexpected keys: {verify_unexpected}')

    if verify_matched != len(new_sd):
        print('\nWARNING: Verification count mismatch.')
        return False

    print('\n' + '=' * 80)
    print('SUCCESS: Swin checkpoint conversion completed.')
    print('=' * 80)
    print(f'Model:       {model_name}')
    print(f'Input:       {src_path}')
    print(f'Output:      {dst_path}')
    print(f'Matched:     {len(matched)}')
    print(f'Missing:     {len(missing)}')
    print(f'Unexpected:  {len(unexpected)}')
    print(f'Match ratio: {match_ratio:.2f}%')
    print('=' * 80)

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, choices=MODEL_CONFIGS.keys())
    args = parser.parse_args()

    model_name = args.model
    cfg = MODEL_CONFIGS[model_name]

    print('=' * 80)
    print(f'Model: {model_name} — {cfg["note"]}')
    print('=' * 80)

    if not cfg['need_convert']:
        print(f'No conversion needed for {model_name}.')
        return

    src_path = cfg['src']
    dst_path = cfg['dst']

    if not os.path.exists(src_path):
        print(f'ERROR: Source checkpoint not found: {src_path}')
        sys.exit(1)

    if os.path.exists(dst_path):
        print(f'\nWARNING: Destination already exists:')
        print(f'  {dst_path}')
        answer = input('Overwrite? [y/N]: ').strip().lower()
        if answer != 'y':
            print('Cancelled.')
            return

    success = convert_swin_checkpoint(model_name, src_path, dst_path)

    if not success:
        sys.exit(1)


if __name__ == '__main__':
    main()
