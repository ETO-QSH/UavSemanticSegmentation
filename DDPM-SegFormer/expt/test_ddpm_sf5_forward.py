import gc
import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.unet import UNet

from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
from mmseg.utils import register_all_modules
from mmseg.models.backbones import MixVisionTransformer


JSON_PATH = 'DDPM-SegFormer/metrics/domain_labels.json'
DDPM_CHECKPOINT = 'pretrain/ddpm_pretrained.pth'
SF5_CHECKPOINT = 'pretrain/mit_b5_backbone.pth'

IMAGE_SIZE = 1024
NUM_CLASSES = 9
IGNORE_INDEX = 0


PALETTE = {
    "ignore": [0, 0, 0],
    "background": [128, 128, 128],
    "building": [0, 0, 255],
    "road": [128, 0, 128],
    "water": [0, 255, 255],
    "barren": [128, 128, 0],
    "vegetation": [0, 128, 0],
    "agricultural": [255, 255, 0],
    "vehicle": [255, 0, 0],
}

CLASS_NAMES = list(PALETTE.keys())


@DATASETS.register_module()
class UAVDatasetWithDomain(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, json_path=None, split='train', domain_filter=None, **kwargs):
        self.reduce_zero_label = kwargs.get('reduce_zero_label', False)
        self.domain_filter = domain_filter
        self.json_path = json_path
        self.split = split
        super().__init__(img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        data_list = []

        for s in data.get('samples', []):
            if s.get('split') != self.split:
                continue
            if self.domain_filter is not None and s.get('domain') != self.domain_filter:
                continue

            data_list.append(dict(
                img_path=s['img_path'],
                seg_map_path=s.get('mask_path', ''),
                domain=s['domain'],
                domain_name=s['domain_name'],
            ))

        print(f"[UAVDatasetWithDomain] split='{self.split}' domain='{self.domain_filter}' | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = self.reduce_zero_label
        return self.pipeline(data_info)


class DDPMFeatureExtractor:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.features = {}
        self.handles = []

        self.target_layers = {
            'downs.1': 'D1',
            'downs.3': 'D2',
            'downs.7': 'D3',
            'downs.9': 'D4',
            'downs.11': 'D5',
        }

        self._register_hooks()

    def _register_hooks(self):
        modules = dict(self.model.named_modules())

        for module_name, feature_name in self.target_layers.items():
            if module_name not in modules:
                raise RuntimeError(f'Cannot find DDPM layer: {module_name}')

            handle = modules[module_name].register_forward_hook(self._make_hook(feature_name))
            self.handles.append(handle)

    def _make_hook(self, feature_name):
        def hook(module, inputs, output):
            if isinstance(output, torch.Tensor):
                self.features[feature_name] = output
            elif isinstance(output, (tuple, list)):
                for item in output:
                    if isinstance(item, torch.Tensor):
                        self.features[feature_name] = item
                        break
        return hook

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def forward(self, image, timestep):
        self.features.clear()

        image = image.to(self.device, non_blocking=True).half()
        timestep = timestep.to(self.device)

        with torch.autocast(device_type='cuda', dtype=torch.float16):
            self.model(image, timestep)

        features = {}

        for name in ['D1', 'D2', 'D3', 'D4', 'D5']:
            if name not in self.features:
                raise RuntimeError(f'DDPM feature {name} was not captured.')

            features[name] = self.features[name]

        return features


def load_ddpm_checkpoint(model, checkpoint_path):
    print('=' * 100)
    print('1. LOAD DDPM CHECKPOINT')
    print('=' * 100)
    print(f'Checkpoint: {checkpoint_path}')

    ckpt = torch.load(checkpoint_path, map_location='cpu')

    if not isinstance(ckpt, dict):
        raise TypeError(f'Unexpected checkpoint type: {type(ckpt)}')

    if 'params' in ckpt:
        state_dict = ckpt['params']
    elif 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    unet_state = {}

    for key, value in state_dict.items():
        if key.startswith('denoise_fn.'):
            unet_state[key[len('denoise_fn.'):]] = value

    if not unet_state:
        raise RuntimeError('No denoise_fn.* weights found in DDPM checkpoint.')

    print(f'Total checkpoint keys: {len(state_dict)}')
    print(f'UNet checkpoint keys: {len(unet_state)}')

    result = model.load_state_dict(unet_state, strict=True)

    print(f'strict=True: {result}')
    print('DDPM weight loading: PASS')

    return model


def load_sf5_backbone(checkpoint_path, device):
    print('\n' + '=' * 100)
    print('2. LOAD SEGFORMER-B5 BACKBONE')
    print('=' * 100)
    print(f'Checkpoint: {checkpoint_path}')

    backbone = MixVisionTransformer(
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.15,
        with_cp=True,
    )

    ckpt = torch.load(checkpoint_path, map_location='cpu')

    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    cleaned_state = {}

    for key, value in state_dict.items():
        if key.startswith('backbone.'):
            key = key[len('backbone.'):]
        if key.startswith('module.'):
            key = key[len('module.'):]
        cleaned_state[key] = value

    result = backbone.load_state_dict(cleaned_state, strict=True)

    print(f'Backbone keys: {len(cleaned_state)}')
    print(f'strict=True: {result}')
    print('SegFormer-B5 backbone loading: PASS')

    backbone.eval()
    backbone.to(device)
    backbone.half()

    return backbone


def load_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

    image = np.asarray(image).astype(np.float32)
    image = image / 255.0

    image = image.transpose(2, 0, 1)
    image = torch.from_numpy(image).unsqueeze(0)

    return image


def normalize_image(image):
    mean = torch.tensor(
        [123.675, 116.28, 103.53],
        dtype=torch.float32
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [58.395, 57.12, 57.375],
        dtype=torch.float32
    ).view(1, 3, 1, 1)

    image = image * 255.0
    image = (image - mean) / std

    return image


class DDPMProjection(nn.Module):
    def __init__(self):
        super().__init__()

        self.d12 = nn.Sequential(
            nn.Conv2d(128 + 256, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.d3 = nn.Sequential(
            nn.Conv2d(512, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.d4 = nn.Sequential(
            nn.Conv2d(1024, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(320),
            nn.ReLU(inplace=True)
        )

        self.d5 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

    def forward(self, features):
        d1 = features['D1']
        d2 = features['D2']
        d3 = features['D3']
        d4 = features['D4']
        d5 = features['D5']

        d2 = torch.nn.functional.interpolate(
            d2,
            size=d1.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        d12 = torch.cat([d1, d2], dim=1)
        d12 = self.d12(d12)

        d3 = self.d3(d3)
        d4 = self.d4(d4)
        d5 = self.d5(d5)

        return {'D12': d12, 'D3': d3, 'D4': d4, 'D5': d5}


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=64, window_size=8):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.window_size = window_size
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim, bias=False)

    def forward(self, query, context):
        b, c, h, w = query.shape
        _, _, hc, wc = context.shape

        if (h, w) != (hc, wc):
            raise RuntimeError(f'CrossAttention spatial mismatch: {query.shape} vs {context.shape}')

        ws = min(self.window_size, h, w)

        if h % ws != 0 or w % ws != 0:
            raise RuntimeError(f'Feature size {(h, w)} is not divisible by window_size={ws}')

        q = query.permute(0, 2, 3, 1)
        k = context.permute(0, 2, 3, 1)
        v = context.permute(0, 2, 3, 1)

        q = q.view(b, h // ws, ws, w // ws, ws, c)
        k = k.view(b, h // ws, ws, w // ws, ws, c)
        v = v.view(b, h // ws, ws, w // ws, ws, c)

        q = q.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)
        k = k.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)
        v = v.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)

        q = self.to_q(q)
        k = self.to_k(k)
        v = self.to_v(v)

        q = q.view(-1, ws * ws, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(-1, ws * ws, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(-1, ws * ws, self.heads, self.dim_head).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)

        out = out.transpose(1, 2).contiguous()
        out = out.view(-1, ws * ws, self.heads * self.dim_head)
        out = self.to_out(out)

        out = out.view(b, h // ws, w // ws, ws, ws, c)
        out = out.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)
        out = out.permute(0, 3, 1, 2).contiguous()

        return out


class MultiScaleFusion(nn.Module):
    def __init__(self):
        super().__init__()

        self.projection = DDPMProjection()

        self.attn1 = CrossAttention(
            query_dim=64,
            context_dim=64,
            heads=4,
            dim_head=32
        )

        self.attn2 = CrossAttention(
            query_dim=128,
            context_dim=128,
            heads=4,
            dim_head=32
        )

        self.attn3 = CrossAttention(
            query_dim=320,
            context_dim=320,
            heads=5,
            dim_head=32
        )

        self.attn4 = CrossAttention(
            query_dim=512,
            context_dim=512,
            heads=8,
            dim_head=32
        )

    def forward(self, transformer_features, ddpm_features):
        projected = self.projection(ddpm_features)

        t1 = transformer_features[0]
        t2 = transformer_features[1]
        t3 = transformer_features[2]
        t4 = transformer_features[3]

        d12 = projected['D12']
        d3 = projected['D3']
        d4 = projected['D4']
        d5 = projected['D5']

        if t1.shape[-2:] != d12.shape[-2:]:
            raise RuntimeError(f'T1/D12 mismatch: {t1.shape} vs {d12.shape}')

        if t2.shape[-2:] != d3.shape[-2:]:
            raise RuntimeError(f'T2/D3 mismatch: {t2.shape} vs {d3.shape}')

        if t3.shape[-2:] != d4.shape[-2:]:
            raise RuntimeError(f'T3/D4 mismatch: {t3.shape} vs {d4.shape}')

        if t4.shape[-2:] != d5.shape[-2:]:
            raise RuntimeError(f'T4/D5 mismatch: {t4.shape} vs {d5.shape}')

        m1 = self.attn1(t1, d12)
        m2 = self.attn2(t2, d3)
        m3 = self.attn3(t3, d4)
        m4 = self.attn4(t4, d5)

        return {'M1': m1, 'M2': m2, 'M3': m3, 'M4': m4}


def print_features(title, features):
    print('\n' + '-' * 100)
    print(title)
    print('-' * 100)

    for name, feature in features.items():
        print(f'{name:<10} shape={tuple(feature.shape)} dtype={feature.dtype}')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='DDPM + SegFormer-B5 forward verification')
    parser.add_argument('--ddpm-checkpoint', type=str, default=DDPM_CHECKPOINT)
    parser.add_argument('--sf5-checkpoint', type=str, default=SF5_CHECKPOINT)
    parser.add_argument('--json', type=str, default=JSON_PATH)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--timestep', type=int, default=0)
    parser.add_argument('--domain', type=int, default=1)
    args = parser.parse_args()

    register_all_modules()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required.')

    device = torch.device('cuda')

    print('\n' + '=' * 100)
    print('DDPM-SegFormer FORWARD VERIFICATION')
    print('=' * 100)
    print(f'JSON         : {args.json}')
    print(f'DDPM         : {args.ddpm_checkpoint}')
    print(f'SF5          : {args.sf5_checkpoint}')
    print(f'Split        : {args.split}')
    print(f'Domain       : {args.domain}')
    print(f'Sample index : {args.sample_index}')
    print(f'Timestep     : {args.timestep}')
    print(f'Image size   : {IMAGE_SIZE}')

    dataset = UAVDatasetWithDomain(
        json_path=args.json,
        split=args.split,
        domain_filter=args.domain,
        data_root='.',
        data_prefix=dict(
            img_path='.',
            seg_map_path='.'
        ),
        pipeline=[]
    )

    if len(dataset) == 0:
        raise RuntimeError(f'No samples found for split={args.split}, domain={args.domain}')

    if args.sample_index >= len(dataset):
        raise IndexError(f'sample-index={args.sample_index}, dataset size={len(dataset)}')

    data_info = dataset.get_data_info(args.sample_index)
    image_path = data_info['img_path']

    print('\n' + '=' * 100)
    print('3. LOAD IMAGE')
    print('=' * 100)
    print(f'Image: {image_path}')

    image = load_image(image_path)

    print(f'Input: {tuple(image.shape)}')

    ddpm = UNet(
        in_channel=3,
        out_channel=3,
        inner_channel=128,
        channel_mults=[1, 2, 4, 8, 8],
        attn_res=[16],
        res_blocks=2,
        dropout=0.2,
        image_size=256,
    )

    ddpm = load_ddpm_checkpoint(ddpm, args.ddpm_checkpoint)

    ddpm.eval()
    ddpm.to(device)
    ddpm.half()

    sf5 = load_sf5_backbone(args.sf5_checkpoint, device)

    print('\n' + '=' * 100)
    print('4. EXTRACT DDPM D1~D5')
    print('=' * 100)

    ddpm_extractor = DDPMFeatureExtractor(model=ddpm, device=device)

    image_ddpm = image.to(device).half()
    timestep = torch.tensor([args.timestep], dtype=torch.long, device=device)
    ddpm_features = ddpm_extractor.forward(image_ddpm, timestep)

    print_features('DDPM FEATURES', ddpm_features)

    print('\n' + '=' * 100)
    print('5. EXTRACT SEGFORMER T1~T4')
    print('=' * 100)

    image_sf5 = normalize_image(image).to(device).half()
    transformer_features = sf5(image_sf5)

    transformer_dict = {
        'T1': transformer_features[0],
        'T2': transformer_features[1],
        'T3': transformer_features[2],
        'T4': transformer_features[3],
    }

    print_features('SEGFORMER FEATURES', transformer_dict)

    print('\n' + '=' * 100)
    print('6. DDPM PROJECTION')
    print('=' * 100)

    fusion = MultiScaleFusion()
    fusion.eval()
    fusion.to(device)
    fusion.half()

    projected = fusion.projection(ddpm_features)

    for name, feature in projected.items():
        print(f'{name:<8} shape={tuple(feature.shape)} dtype={feature.dtype}')

    print_features('PROJECTED DDPM FEATURES', projected)

    print('\n' + '=' * 100)
    print('7. CROSS-ATTENTION')
    print('=' * 100)
    print('T1 <- D12')
    print('T2 <- D3')
    print('T3 <- D4')
    print('T4 <- D5')

    fused_features = fusion(transformer_features, ddpm_features)
    print_features('FUSED FEATURES', fused_features)

    print('\n' + '=' * 100)
    print('8. FINAL SHAPE CHECK')
    print('=' * 100)

    expected = {
        'D1': (1, 128, 1024, 1024),
        'D2': (1, 256, 512, 512),
        'D3': (1, 512, 256, 256),
        'D4': (1, 1024, 128, 128),
        'D5': (1, 1024, 64, 64),
        'T1': (1, 64, 256, 256),
        'T2': (1, 128, 128, 128),
        'T3': (1, 320, 64, 64),
        'T4': (1, 512, 32, 32),
        'D12': (1, 64, 256, 256),
        'M1': (1, 64, 256, 256),
        'M2': (1, 128, 128, 128),
        'M3': (1, 320, 64, 64),
        'M4': (1, 512, 32, 32),
    }

    actual = {
        'D1': ddpm_features['D1'].shape,
        'D2': ddpm_features['D2'].shape,
        'D3': ddpm_features['D3'].shape,
        'D4': ddpm_features['D4'].shape,
        'D5': ddpm_features['D5'].shape,
        'T1': transformer_dict['T1'].shape,
        'T2': transformer_dict['T2'].shape,
        'T3': transformer_dict['T3'].shape,
        'T4': transformer_dict['T4'].shape,
        'D12': projected['D12'].shape,
        'M1': fused_features['M1'].shape,
        'M2': fused_features['M2'].shape,
        'M3': fused_features['M3'].shape,
        'M4': fused_features['M4'].shape,
    }

    all_pass = True

    for name, shape in expected.items():
        if tuple(actual[name]) != shape:
            print(f'FAIL  {name:<5} expected={shape} actual={tuple(actual[name])}')
            all_pass = False
        else:
            print(f'PASS  {name:<5} {shape}')

    print('\n' + '=' * 100)

    if not all_pass:
        raise RuntimeError('DDPM-SegFormer shape verification FAILED.')

    print('DDPM-SegFormer forward verification: PASS')
    print('=' * 100)

    ddpm_extractor.remove_hooks()

    del ddpm_extractor
    del fusion
    del sf5
    del ddpm
    del ddpm_features
    del transformer_features
    del projected
    del fused_features
    del image_ddpm
    del image_sf5
    del timestep

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
