import os
import re
import sys
import torch
import argparse

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine import Config
from mmengine.runner import load_checkpoint

from mmseg.models import build_segmentor
from mmseg.utils import register_all_modules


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
    }
}


def convert_swin_checkpoint(src_path, dst_path, config_path):
    print(f'[1] Loading original checkpoint: {src_path}')
    ckpt = torch.load(src_path, map_location='cpu')
    assert isinstance(ckpt, dict) and 'model' in ckpt, 'Unexpected checkpoint format'
    src_sd = ckpt['model']
    print(f'Original keys: {len(src_sd)}')

    new_sd = {}
    for k, v in src_sd.items():
        if k.startswith('head.'):
            continue

        nk = k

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

        new_sd[nk] = v

    print(f"[2] Building target MMSeg model from: {config_path}")
    cfg = Config.fromfile(config_path)
    model = build_segmentor(cfg.model)

    target_backbone = {k: v for k, v in model.backbone.state_dict().items()}
    matched = []
    missing = []
    unexpected = []
    shape_mismatch = []

    for k, v in new_sd.items():
        if k not in target_backbone:
            unexpected.append(k)
        elif target_backbone[k].shape != v.shape:
            shape_mismatch.append((k, tuple(v.shape), tuple(target_backbone[k].shape)))
        else:
            matched.append(k)

    for k in target_backbone:
        if k not in new_sd:
            missing.append(k)

    print(f"Target backbone keys: {len(target_backbone)}")
    print(f"Converted keys:       {len(new_sd)}")
    print(f"Matched: {len(matched)} | Missing: {len(missing)} | Unexpected: {len(unexpected)} | Shape mismatch: {len(shape_mismatch)}")

    if shape_mismatch:
        print("\nShape mismatch:")
        for x in shape_mismatch[:20]:
            print(" ", x)
    if unexpected:
        print("\nUnexpected (will be ignored by MMSeg):")
        for x in unexpected[:20]:
            print(" ", x)
    if missing:
        print("\nMissing (will be randomly initialized by MMSeg):")
        for x in missing[:20]:
            print(" ", x)

    match_ratio = len(matched) / len(target_backbone) * 100
    print(f"\nBackbone match ratio: {match_ratio:.2f}%")

    os.makedirs(os.path.dirname(dst_path) or '.', exist_ok=True)
    torch.save(new_sd, dst_path)
    print(f"\n[3] Saved converted checkpoint: {dst_path}")

    print("\n[4] Verifying by loading into backbone...")
    result = load_checkpoint(model.backbone, dst_path, map_location='cpu', strict=False)
    load_missing = result.get('missing_keys', [])
    load_unexpected = result.get('unexpected_keys', [])
    print(f"MMSeg load missing: {len(load_missing)} | unexpected: {len(load_unexpected)}")

    if match_ratio >= 98 and len(shape_mismatch) == 0:
        print("\nSUCCESS: Conversion PASSED.")
        print(f"  -> Please set init_cfg checkpoint='{dst_path}' in your config.")
        return True
    else:
        print("\nWARNING: Conversion may have issues. Please review the logs above.")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Convert pretrained backbone weights for MMSeg models (Swin Transformer key remapping).'
    )
    parser.add_argument(
        '--model', type=str, required=True, choices=['SF5', 'UNB', 'M2F'],
        help='Model type: SF5=SegFormer-B5, UNB=UPerNet+Swin-B, M2F=Mask2Former+Swin-B'
    )
    args = parser.parse_args()

    register_all_modules()

    try:
        if args.model == 'SF5':
            import QuadHead.sf5_loveda_train
        elif args.model == 'UNB':
            import QuadHead.unb_loveda_train
        elif args.model == 'M2F':
            import QuadHead.m2f_loveda_train
    except ImportError as e:
        print(f"[ERROR] {e}")

    info = MODEL_CONFIGS[args.model]
    print(f"Model: {args.model} — {info['note']}\n")

    if not info['need_convert']:
        print(f"[INFO] No conversion needed for {args.model}.")
        print(f"  Weight path: {info['src']}")
        print(f"  Config path: {info['config']}")
        print("\nEnsure your config's init_cfg points to the existing weight.")
        return

    if not os.path.exists(info['src']):
        print(f"[ERROR] Source checkpoint not found: {info['src']}")
        print("Please download the corresponding pretrained weight first.")
        sys.exit(1)

    if not os.path.exists(info['config']):
        print(f"[WARNING] Config not found: {info['config']}")
        print("Will attempt to build model anyway; please verify the path.")

    success = convert_swin_checkpoint(info['src'], info['dst'], info['config'])
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
