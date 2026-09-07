import os
import sys
import math
import random
import argparse
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet, ResnetBlocWithAttn

from mmengine.config import Config
from mmseg.models import build_backbone


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_image(image_path, device):
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
    return image_tensor


def normalize_segformer_input(image_tensor):
    mean = torch.tensor([123.675, 116.28, 103.53], device=image_tensor.device, dtype=image_tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device=image_tensor.device, dtype=image_tensor.dtype).view(1, 3, 1, 1)
    image_255 = image_tensor * 255.0
    return (image_255 - mean) / std


def prepare_ddpm_patch_input(patch):
    return patch * 2.0 - 1.0


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def extract_tensor(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.to(t.device).gather(0, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def q_sample(x_start, t, noise, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
    sqrt_alpha = extract_tensor(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alpha = extract_tensor(sqrt_one_minus_alphas_cumprod, t, x_start.shape)
    return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise


class DDPMDecoderExtractor(nn.Module):
    def __init__(self, in_channel=6, out_channel=3, inner_channel=128, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.2, image_size=256):
        super().__init__()
        self.unet = UNet(in_channel=in_channel, out_channel=out_channel, inner_channel=inner_channel, norm_groups=32, channel_mults=channel_mults, attn_res=attn_res, res_blocks=res_blocks, dropout=dropout, image_size=image_size)
        self.image_size = image_size

    def forward(self, model_input, timestep, return_all=False):
        x = self.unet.init_conv(model_input)
        t = self.unet.noise_level_mlp(timestep) if self.unet.noise_level_mlp is not None else None
        feats = [x]
        for layer in self.unet.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
            feats.append(x)
        for layer in self.unet.mid:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t)
            else:
                x = layer(x)
        decoder_features = []
        for layer in self.unet.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                skip = feats.pop()
                x = layer(torch.cat((x, skip), dim=1), t)
                decoder_features.append(x)
            else:
                x = layer(x)
        decoder_features = list(reversed(decoder_features))
        if return_all:
            return decoder_features
        return self.select_decoder_scales(decoder_features)

    def select_decoder_scales(self, decoder_features):
        selected = []
        for index in [2, 5, 8, 11]:
            selected.append(decoder_features[index])
        return selected


class LocalCrossAttention(nn.Module):
    def __init__(self, query_dim, key_dim, embed_dim=128, num_heads=8):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f'embed_dim={embed_dim} must be divisible by num_heads={num_heads}')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Conv2d(query_dim, embed_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(embed_dim, query_dim, kernel_size=1, bias=False)

    def forward_local(self, query, key_value, spatial_scale=4, window_size=16, chunk_rows=8):
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)
        b, d, h, w = q.shape
        kh = h * spatial_scale
        kw = w * spatial_scale
        if k.shape[-2:] != (kh, kw) or v.shape[-2:] != (kh, kw):
            raise ValueError(f'Expected key/value spatial size {(kh, kw)}, got K={tuple(k.shape[-2:])}, V={tuple(v.shape[-2:])}')
        if window_size % 2 != 0:
            raise ValueError(f'window_size={window_size} must be even')
        pad = window_size // 2 - 2
        k = F.pad(k, (pad, pad, pad, pad))
        v = F.pad(v, (pad, pad, pad, pad))
        fused_output = torch.empty_like(q)
        attention_chunks = []
        for row_start in range(0, h, chunk_rows):
            row_end = min(row_start + chunk_rows, h)
            rows = row_end - row_start
            q_chunk = q[:, :, row_start:row_end, :]
            k_start = row_start * spatial_scale
            k_end = row_end * spatial_scale + window_size - spatial_scale
            k_chunk = k[:, :, k_start:k_end, :]
            v_chunk = v[:, :, k_start:k_end, :]
            k_windows = F.unfold(k_chunk, kernel_size=window_size, stride=spatial_scale)
            v_windows = F.unfold(v_chunk, kernel_size=window_size, stride=spatial_scale)
            n = rows * w
            k_windows = k_windows.view(b, self.num_heads, self.head_dim, window_size * window_size, n)
            v_windows = v_windows.view(b, self.num_heads, self.head_dim, window_size * window_size, n)
            q_chunk = q_chunk.permute(0, 2, 3, 1).contiguous().view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
            k_windows = k_windows.permute(0, 1, 4, 3, 2).contiguous()
            v_windows = v_windows.permute(0, 1, 4, 3, 2).contiguous()
            attention = torch.matmul(q_chunk.unsqueeze(-2), k_windows.transpose(-1, -2)).squeeze(-2) / math.sqrt(self.head_dim)
            attention = torch.softmax(attention, dim=-1)
            fused_chunk = torch.matmul(attention.unsqueeze(-2), v_windows).squeeze(-2)
            fused_chunk = fused_chunk.permute(0, 2, 1, 3).contiguous().view(b, rows, w, d).permute(0, 3, 1, 2).contiguous()
            fused_output[:, :, row_start:row_end, :] = self.out_proj(fused_chunk)
            attention_chunks.append(attention.permute(0, 2, 1, 3).contiguous().cpu().half())
            del q_chunk, k_chunk, v_chunk, k_windows, v_windows, attention, fused_chunk
        fused_output = query + fused_output
        attention = torch.cat(attention_chunks, dim=1)
        return fused_output, attention


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        if 'model' in checkpoint and isinstance(checkpoint['model'], dict):
            return checkpoint['model']
        if 'ema_state_dict' in checkpoint:
            return checkpoint['ema_state_dict']
    return checkpoint


def clean_ddpm_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith('module.'):
            new_key = new_key[7:]
        if new_key.startswith('denoise_fn.'):
            new_key = new_key[11:]
        if new_key.startswith('model.'):
            new_key = new_key[6:]
        cleaned[new_key] = value
    return cleaned


def load_ddpm(checkpoint_path, device, image_size):
    print('=' * 100)
    print('LOADING DDPM')
    print('=' * 100)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = extract_state_dict(checkpoint)
    state_dict = clean_ddpm_state_dict(state_dict)
    model = DDPMDecoderExtractor(in_channel=6, out_channel=3, inner_channel=128, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.2, image_size=image_size)
    model_state = model.unet.state_dict()
    if 'init_conv.weight' in state_dict and state_dict['init_conv.weight'].shape != model_state['init_conv.weight'].shape and state_dict['init_conv.weight'].shape == (128, 3, 3, 3) and model_state['init_conv.weight'].shape == (128, 6, 3, 3):
        pretrained_weight = state_dict['init_conv.weight']
        state_dict['init_conv.weight'] = torch.cat([pretrained_weight, pretrained_weight], dim=1) / math.sqrt(2.0)
        print('Converted DDPM init_conv.weight from 3 input channels to 6 input channels.')
    matched = {}
    unexpected = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            matched[key] = value
        else:
            unexpected.append(key)
    missing = [key for key in model_state.keys() if key not in matched]
    model.unet.load_state_dict(matched, strict=False)
    model.to(device)
    model.eval()
    print(f'DDPM checkpoint: {checkpoint_path}')
    print(f'DDPM image_size: {image_size}x{image_size}')
    print(f'Total checkpoint keys: {len(state_dict)}')
    print(f'Matched: {len(matched)}')
    print(f'Missing: {len(missing)}')
    print(f'Unexpected/mismatched: {len(unexpected)}')
    if len(missing) > 0:
        print('First missing keys:')
        for key in missing[:20]:
            print(f'  {key}')
    if len(unexpected) > 0:
        print('First unexpected keys:')
        for key in unexpected[:20]:
            print(f'  {key}')
    print('=' * 100)
    return model


def load_segformer_backbone(config_path, checkpoint_path, device):
    print('=' * 100)
    print('LOADING SEGFORMER BACKBONE')
    print('=' * 100)
    cfg = Config.fromfile(config_path)
    backbone_cfg = cfg.model.backbone
    backbone = build_backbone(backbone_cfg)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = extract_state_dict(checkpoint)
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith('backbone.'):
            cleaned[key[9:]] = value
    if len(cleaned) == 0:
        cleaned = state_dict
    model_state = backbone.state_dict()
    matched = {}
    unexpected = []
    for key, value in cleaned.items():
        if key in model_state and model_state[key].shape == value.shape:
            matched[key] = value
        else:
            unexpected.append(key)
    missing = [key for key in model_state.keys() if key not in matched]
    backbone.load_state_dict(matched, strict=False)
    backbone.to(device)
    backbone.eval()
    print(f'SegFormer config: {config_path}')
    print(f'SegFormer checkpoint: {checkpoint_path}')
    print(f'Total checkpoint keys: {len(cleaned)}')
    print(f'Matched: {len(matched)}')
    print(f'Missing: {len(missing)}')
    print(f'Unexpected/mismatched: {len(unexpected)}')
    if len(missing) > 0:
        print('First missing keys:')
        for key in missing[:20]:
            print(f'  {key}')
    print('=' * 100)
    return backbone


@torch.no_grad()
def extract_transformer_features(backbone, image_tensor):
    x = normalize_segformer_input(image_tensor)
    features = backbone(x)
    features = list(features)
    print('=' * 100)
    print('TRANSFORMER FEATURES')
    print('=' * 100)
    for index, feature in enumerate(features):
        print(f'T{index + 1}: {tuple(feature.shape)}')
    print('=' * 100)
    return features


def build_diffusion_schedule(device):
    betas = cosine_beta_schedule(2000)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(device)
    return sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod


@torch.no_grad()
def run_single_ddpm_input(ddpm_model, ddpm_input, timestep, seed, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
    generator = torch.Generator(device=ddpm_input.device)
    generator.manual_seed(seed + timestep)
    noise = torch.randn(ddpm_input.shape, generator=generator, device=ddpm_input.device, dtype=ddpm_input.dtype)
    t = torch.full((ddpm_input.shape[0],), timestep, device=ddpm_input.device, dtype=torch.long)
    noisy_image = q_sample(ddpm_input, t, noise, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
    model_input = torch.cat([ddpm_input, noisy_image], dim=1)
    features = ddpm_model(model_input, t, return_all=True)
    return features


def compute_sliding_positions(size, patch_size, stride):
    if patch_size > size:
        raise ValueError(f'patch_size={patch_size} cannot be larger than image size={size}')
    if stride <= 0:
        raise ValueError(f'stride must be positive, got {stride}')
    positions = list(range(0, size - patch_size + 1, stride))
    if len(positions) == 0 or positions[-1] != size - patch_size:
        positions.append(size - patch_size)
    return positions


def build_gaussian_blend_weight(patch_size, device):
    coordinate = torch.arange(patch_size, device=device, dtype=torch.float32)
    center = (patch_size - 1) / 2.0
    sigma = patch_size / 4.0
    one_dimensional = torch.exp(-0.5 * ((coordinate - center) / sigma) ** 2)
    weight = one_dimensional[:, None] * one_dimensional[None, :]
    weight = weight / weight.max()
    weight = weight.clamp_min(1e-3)
    return weight


def initialize_stitch_buffers(feature, height, width, patch_size, scale_factor, weight):
    feature_height = height // scale_factor
    feature_width = width // scale_factor
    patch_height = patch_size // scale_factor
    patch_width = patch_size // scale_factor
    feature_weight = F.interpolate(weight.unsqueeze(0).unsqueeze(0), size=(patch_height, patch_width), mode='bilinear', align_corners=False)[0, 0]
    accumulator = torch.zeros((feature.shape[0], feature.shape[1], feature_height, feature_width), dtype=torch.float32)
    weight_accumulator = torch.zeros((1, 1, feature_height, feature_width), dtype=torch.float32)
    return accumulator, weight_accumulator, feature_weight


def add_feature_to_stitch_buffer(accumulator, weight_accumulator, feature, feature_weight, y0, x0, scale_factor, patch_size):
    y0_feature = y0 // scale_factor
    x0_feature = x0 // scale_factor
    patch_height = patch_size // scale_factor
    patch_width = patch_size // scale_factor
    feature_float = feature.float()
    accumulator[:, :, y0_feature:y0_feature + patch_height, x0_feature:x0_feature + patch_width] += feature_float * feature_weight.unsqueeze(0).unsqueeze(0)
    weight_accumulator[:, :, y0_feature:y0_feature + patch_height, x0_feature:x0_feature + patch_width] += feature_weight.unsqueeze(0).unsqueeze(0)


def finalize_stitch_buffer(accumulator, weight_accumulator, device):
    stitched = accumulator / weight_accumulator.clamp_min(1e-8)
    return stitched.to(device)


@torch.no_grad()
def extract_highres_tiled_ddpm_features(ddpm_model, image_tensor, timesteps, seed, patch_size=512, stride=256):
    height, width = image_tensor.shape[-2:]
    if height != 1024 or width != 1024:
        raise ValueError(f'High-resolution tiled DDPM requires 1024x1024 input, got {height}x{width}')
    if patch_size not in [256, 512, 1024]:
        raise ValueError(f'Supported DDPM patch sizes are 256, 512, and 1024, got {patch_size}')
    if patch_size % 8 != 0:
        raise ValueError(f'DDPM patch_size must be divisible by 8, got {patch_size}')
    y_positions = compute_sliding_positions(height, patch_size, stride)
    x_positions = compute_sliding_positions(width, patch_size, stride)
    grid_rows = len(y_positions)
    grid_cols = len(x_positions)
    total_patches = grid_rows * grid_cols
    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = build_diffusion_schedule(image_tensor.device)
    selected_indices = [2, 5, 8, 11]
    blend_weight = build_gaussian_blend_weight(patch_size, image_tensor.device)
    stitched_timestep_features = {}
    print('=' * 100)
    print('DDPM SLIDING-WINDOW CONFIGURATION')
    print('=' * 100)
    print(f'Input image: {height}x{width}')
    print(f'DDPM patch size: {patch_size}x{patch_size}')
    print(f'DDPM stride: {stride}')
    print(f'Sliding grid: {grid_rows}x{grid_cols}')
    print(f'Patches per timestep: {total_patches}')
    print(f'Patch Y positions: {y_positions}')
    print(f'Patch X positions: {x_positions}')
    print('Overlap fusion: 2D Gaussian weighted overlap-add')
    print('=' * 100)
    for timestep in timesteps:
        accumulators = [None, None, None, None]
        weight_accumulators = [None, None, None, None]
        feature_weights = [None, None, None, None]
        patch_counter = 0
        for row, y0 in enumerate(y_positions):
            for col, x0 in enumerate(x_positions):
                patch_counter += 1
                y1 = y0 + patch_size
                x1 = x0 + patch_size
                patch = image_tensor[:, :, y0:y1, x0:x1]
                if patch.shape[-2:] != (patch_size, patch_size):
                    raise ValueError(f'Invalid patch shape at row={row}, col={col}: {tuple(patch.shape)}')
                ddpm_input = prepare_ddpm_patch_input(patch)
                patch_seed = seed + row * grid_cols + col
                features = run_single_ddpm_input(ddpm_model, ddpm_input, timestep, patch_seed, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
                for scale_index, block_index in enumerate(selected_indices):
                    feature = features[block_index].detach().cpu()
                    scale_factor = 2 ** scale_index
                    if accumulators[scale_index] is None:
                        accumulators[scale_index], weight_accumulators[scale_index], feature_weights[scale_index] = initialize_stitch_buffers(feature, height, width, patch_size, scale_factor, blend_weight.cpu())
                    add_feature_to_stitch_buffer(accumulators[scale_index], weight_accumulators[scale_index], feature, feature_weights[scale_index], y0, x0, scale_factor, patch_size)
                del features
                del patch
                del ddpm_input
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f'  t={timestep}: patch {patch_counter}/{total_patches} | row={row} col={col} | y={y0}:{y1} x={x0}:{x1}')
        stitched_scales = []
        for scale_index in range(4):
            stitched = finalize_stitch_buffer(accumulators[scale_index], weight_accumulators[scale_index], image_tensor.device)
            stitched_scales.append(stitched)
        stitched_timestep_features[timestep] = stitched_scales
        print('=' * 100)
        print(f'HIGH-RESOLUTION TILED DDPM TIMESTEP {timestep}')
        print('=' * 100)
        for scale_index, feature in enumerate(stitched_scales):
            print(f'D{scale_index + 1}: {tuple(feature.shape)}')
        print('=' * 100)
    ddpm_features = []
    for scale_index in range(4):
        scale_features = [stitched_timestep_features[timestep][scale_index] for timestep in timesteps]
        ddpm_features.append(torch.cat(scale_features, dim=1))
    print('=' * 100)
    print('HIGH-RESOLUTION TILED DDPM FEATURES')
    print('=' * 100)
    print('Selected decoder blocks: [2, 5, 8, 11]')
    print(f'DDPM sliding strategy: {patch_size}x{patch_size}, stride={stride}, grid={grid_rows}x{grid_cols}')
    print('Overlap fusion: 2D Gaussian weighted overlap-add')
    for index, feature in enumerate(ddpm_features):
        print(f'D{index + 1}: {tuple(feature.shape)}')
    print('D5: discarded from fusion')
    print('=' * 100)
    return ddpm_features, stitched_timestep_features


def feature_rms(feature):
    return torch.sqrt(torch.mean(feature.float() * feature.float(), dim=1))


def normalize_feature(feature):
    magnitude = feature_rms(feature)
    low = torch.quantile(magnitude.flatten(), 0.01)
    high = torch.quantile(magnitude.flatten(), 0.99)
    normalized = (magnitude - low) / (high - low + 1e-8)
    return normalized.clamp(0, 1)


def shared_normalize_features(features):
    magnitudes = [feature_rms(feature) for feature in features]
    all_values = torch.cat([m.flatten() for m in magnitudes], dim=0)
    low = torch.quantile(all_values, 0.01)
    high = torch.quantile(all_values, 0.99)
    normalized = [(m - low) / (high - low + 1e-8) for m in magnitudes]
    return [x.clamp(0, 1) for x in normalized]


def feature_statistics(feature):
    rms = feature_rms(feature)
    flat = rms.flatten()
    q01 = torch.quantile(flat, 0.01).item()
    q50 = torch.quantile(flat, 0.50).item()
    q99 = torch.quantile(flat, 0.99).item()
    mean = flat.mean().item()
    std = flat.std().item()
    maximum = flat.max().item()
    return {'mean': mean, 'std': std, 'q01': q01, 'q50': q50, 'q99': q99, 'max': maximum}


def save_statistics(transformer_features, ddpm_features, timestep_features, ca_results, timesteps, output_path, ddpm_patch_size, ddpm_stride, ddpm_grid):
    lines = []
    lines.append('HIGH-RESOLUTION DDPM-SEGFORMER FEATURE STATISTICS')
    lines.append('=' * 100)
    lines.append(f'DDPM input strategy: 1024x1024 -> {ddpm_grid} sliding grid -> {ddpm_patch_size}x{ddpm_patch_size} patches -> stride={ddpm_stride} -> Gaussian weighted overlap-add')
    lines.append('DDPM selected decoder indices: [2, 5, 8, 11]')
    lines.append('D5 is discarded.')
    lines.append('Local CA: Transformer query -> high-resolution DDPM key/value, key_scale=4')
    lines.append('')
    lines.append('TRANSFORMER FEATURES')
    for index, feature in enumerate(transformer_features):
        stats = feature_statistics(feature)
        lines.append(f'T{index + 1}: shape={tuple(feature.shape)}, mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    lines.append('')
    lines.append('DDPM CONCATENATED FEATURES')
    for index, feature in enumerate(ddpm_features):
        stats = feature_statistics(feature)
        lines.append(f'D{index + 1}: shape={tuple(feature.shape)}, mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    lines.append('')
    lines.append('DDPM PER-TIMESTEP FEATURES')
    for timestep in timesteps:
        lines.append(f't={timestep}')
        for scale_index in range(4):
            feature = timestep_features[timestep][scale_index]
            stats = feature_statistics(feature)
            lines.append(f'D{scale_index + 1}: shape={tuple(feature.shape)}, mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    lines.append('')
    lines.append('LOCAL CROSS ATTENTION')
    for scale_index, result in enumerate(ca_results):
        fused_feature = result['fused']
        attention = result['attention']
        stats = feature_statistics(fused_feature)
        attention_mean = attention.float().mean().item()
        attention_std = attention.float().std().item()
        attention_max = attention.float().max().item()
        lines.append(f'T{scale_index + 1} <- D{scale_index + 1}: fused_shape={tuple(fused_feature.shape)}, attention_shape={tuple(attention.shape)}, fused_mean={stats["mean"]:.8f}, fused_std={stats["std"]:.8f}, attention_mean={attention_mean:.8f}, attention_std={attention_std:.8f}, attention_max={attention_max:.8f}')
    Path(output_path).write_text('\n'.join(lines), encoding='utf-8')


def save_feature_comparison_with_input(image_tensor, transformer_features, ddpm_features, ca_results, output_path):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    for scale_index in range(4):
        transformer_feature = transformer_features[scale_index]
        ddpm_feature = ddpm_features[scale_index]
        fused_feature = ca_results[scale_index]['fused']
        attention = ca_results[scale_index]['attention']
        transformer_image = normalize_feature(transformer_feature)[0].detach().float().cpu().numpy()
        ddpm_image = normalize_feature(ddpm_feature)[0].detach().float().cpu().numpy()
        fused_image = normalize_feature(fused_feature)[0].detach().float().cpu().numpy()
        shared = shared_normalize_features([transformer_feature, ddpm_feature, fused_feature])
        transformer_shared = shared[0][0].detach().float().cpu().numpy()
        ddpm_shared = shared[1][0].detach().float().cpu().numpy()
        fused_shared = shared[2][0].detach().float().cpu().numpy()
        attention_image = attention[0].mean(dim=-1).detach().float().cpu().numpy()
        low = np.quantile(attention_image, 0.01)
        high = np.quantile(attention_image, 0.99)
        attention_image = np.clip((attention_image - low) / (high - low + 1e-8), 0, 1)
        axes[scale_index, 0].imshow(original)
        axes[scale_index, 0].set_title(f'Input | T{scale_index + 1}')
        axes[scale_index, 0].axis('off')
        axes[scale_index, 1].imshow(transformer_image, cmap='gray')
        axes[scale_index, 1].set_title(f'T{scale_index + 1} | {tuple(transformer_feature.shape[-2:])}')
        axes[scale_index, 1].axis('off')
        axes[scale_index, 2].imshow(ddpm_image, cmap='gray')
        axes[scale_index, 2].set_title(f'D{scale_index + 1} | {tuple(ddpm_feature.shape[-2:])}')
        axes[scale_index, 2].axis('off')
        axes[scale_index, 3].imshow(attention_image, cmap='gray')
        axes[scale_index, 3].set_title(f'T{scale_index + 1} <- D{scale_index + 1} | CA {tuple(attention.shape)}')
        axes[scale_index, 3].axis('off')
        axes[scale_index, 4].imshow(fused_image, cmap='gray')
        axes[scale_index, 4].set_title(f'Fused T{scale_index + 1} | {tuple(fused_feature.shape)}')
        axes[scale_index, 4].axis('off')
    fig.suptitle('High-resolution DDPM-SegFormer Local Cross Attention', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_shared_feature_comparison(image_tensor, transformer_features, ddpm_features, ca_results, output_path):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    for scale_index in range(4):
        transformer_feature = transformer_features[scale_index]
        ddpm_feature = ddpm_features[scale_index]
        fused_feature = ca_results[scale_index]['fused']
        attention = ca_results[scale_index]['attention']
        shared = shared_normalize_features([transformer_feature, ddpm_feature, fused_feature])
        transformer_image = shared[0][0].detach().float().cpu().numpy()
        ddpm_image = shared[1][0].detach().float().cpu().numpy()
        fused_image = shared[2][0].detach().float().cpu().numpy()
        attention_image = attention[0].mean(dim=-1).detach().float().cpu().numpy()
        low = np.quantile(attention_image, 0.01)
        high = np.quantile(attention_image, 0.99)
        attention_image = np.clip((attention_image - low) / (high - low + 1e-8), 0, 1)
        axes[scale_index, 0].imshow(original)
        axes[scale_index, 0].set_title(f'Input | Scale {scale_index + 1}')
        axes[scale_index, 0].axis('off')
        axes[scale_index, 1].imshow(transformer_image, cmap='gray')
        axes[scale_index, 1].set_title(f'T{scale_index + 1} Shared RMS')
        axes[scale_index, 1].axis('off')
        axes[scale_index, 2].imshow(ddpm_image, cmap='gray')
        axes[scale_index, 2].set_title(f'D{scale_index + 1} Shared RMS')
        axes[scale_index, 2].axis('off')
        axes[scale_index, 3].imshow(attention_image, cmap='gray')
        axes[scale_index, 3].set_title(f'CA Attention | {tuple(attention.shape)}')
        axes[scale_index, 3].axis('off')
        axes[scale_index, 4].imshow(fused_image, cmap='gray')
        axes[scale_index, 4].set_title(f'Fused Shared RMS')
        axes[scale_index, 4].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_ca_layer_visualizations(image_tensor, transformer_features, ddpm_features, ca_results, output_dir):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    for scale_index in range(4):
        transformer_feature = transformer_features[scale_index]
        ddpm_feature = ddpm_features[scale_index]
        fused_feature = ca_results[scale_index]['fused']
        attention = ca_results[scale_index]['attention']
        transformer_image = normalize_feature(transformer_feature)[0].detach().float().cpu().numpy()
        ddpm_image = normalize_feature(ddpm_feature)[0].detach().float().cpu().numpy()
        fused_image = normalize_feature(fused_feature)[0].detach().float().cpu().numpy()
        attention_image = attention[0].mean(dim=-1).detach().float().cpu().numpy()
        low = np.quantile(attention_image, 0.01)
        high = np.quantile(attention_image, 0.99)
        attention_image = np.clip((attention_image - low) / (high - low + 1e-8), 0, 1)
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        axes[0].imshow(original)
        axes[0].set_title('Input 1024x1024')
        axes[0].axis('off')
        axes[1].imshow(transformer_image, cmap='gray')
        axes[1].set_title(f'T{scale_index + 1} {tuple(transformer_feature.shape)}')
        axes[1].axis('off')
        axes[2].imshow(ddpm_image, cmap='gray')
        axes[2].set_title(f'D{scale_index + 1} {tuple(ddpm_feature.shape)}')
        axes[2].axis('off')
        axes[3].imshow(attention_image, cmap='gray')
        axes[3].set_title(f'Local CA {tuple(attention.shape)}')
        axes[3].axis('off')
        axes[4].imshow(fused_image, cmap='gray')
        axes[4].set_title(f'Fused T{scale_index + 1}')
        axes[4].axis('off')
        fig.suptitle(f'High-resolution Local CA: T{scale_index + 1} <- D{scale_index + 1}', fontsize=15)
        plt.tight_layout()
        output_path = os.path.join(output_dir, f'local_ca_T{scale_index + 1}.png')
        plt.savefig(output_path, dpi=180, bbox_inches='tight')
        plt.close(fig)


def save_ddpm_selected_blocks_visualization(timestep_features, timesteps, output_path):
    selected_indices = [2, 5, 8, 11]
    fig, axes = plt.subplots(4, len(timesteps), figsize=(5 * len(timesteps), 20))
    if len(timesteps) == 1:
        axes = axes[:, None]
    for scale_index, block_index in enumerate(selected_indices):
        for timestep_index, timestep in enumerate(timesteps):
            feature = timestep_features[timestep][scale_index]
            image = normalize_feature(feature)[0].detach().float().cpu().numpy()
            axes[scale_index, timestep_index].imshow(image, cmap='gray')
            axes[scale_index, timestep_index].set_title(f'D{scale_index + 1} | t={timestep} | {tuple(feature.shape[-2:])}')
            axes[scale_index, timestep_index].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_ddpm_timestep_concat_visualization(ddpm_features, timestep_features, timesteps, output_path):
    fig, axes = plt.subplots(4, len(timesteps) + 1, figsize=(5 * (len(timesteps) + 1), 20))
    if len(timesteps) == 1:
        axes = axes[:, None]
    for scale_index in range(4):
        for timestep_index, timestep in enumerate(timesteps):
            feature = timestep_features[timestep][scale_index]
            image = normalize_feature(feature)[0].detach().float().cpu().numpy()
            axes[scale_index, timestep_index].imshow(image, cmap='gray')
            axes[scale_index, timestep_index].set_title(f'D{scale_index + 1} | t={timestep}')
            axes[scale_index, timestep_index].axis('off')
        fused_image = normalize_feature(ddpm_features[scale_index])[0].detach().float().cpu().numpy()
        axes[scale_index, len(timesteps)].imshow(fused_image, cmap='gray')
        axes[scale_index, len(timesteps)].set_title(f'D{scale_index + 1} | concat')
        axes[scale_index, len(timesteps)].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def get_ddpm_mode_config(mode):
    configs = {
        '512_3x3': {'patch_size': 512, 'stride': 256, 'grid': '3x3'},
        '256_5x5': {'patch_size': 256, 'stride': 192, 'grid': '5x5'},
        '1024_1x1': {'patch_size': 1024, 'stride': 1024, 'grid': '1x1'}
    }
    return configs[mode]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='dataset/examples/images/0000.png')
    parser.add_argument('--ddpm-mode', type=str, choices=['512_3x3', '256_5x5', '1024_1x1'], default='512_3x3')
    parser.add_argument('--ddpm-checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_loveda_adapt_512/best.pth')
    parser.add_argument('--segformer-config', type=str, default='DDPM-SegFormer/ddpm_sf5_config.py')
    parser.add_argument('--segformer-checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_sf5_loveda/best_loveda_mIoU_epoch_10.pth')
    parser.add_argument('--output-dir', type=str, default='DDPM-SegFormer/expt/compare_ddpm_segformer')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timesteps', type=int, nargs='+', default=[50, 100, 400])
    parser.add_argument('--num-head', type=int, default=8)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ddpm_mode = get_ddpm_mode_config(args.ddpm_mode)
    ddpm_patch_size = ddpm_mode['patch_size']
    ddpm_stride = ddpm_mode['stride']
    ddpm_grid = ddpm_mode['grid']
    print('=' * 100)
    print('HIGH-RESOLUTION DDPM-SEGFORMER WITH MULTI-SCALE LOCAL CROSS ATTENTION')
    print('=' * 100)
    print(f'Device: {device}')
    print(f'Image: {args.image}')
    print(f'DDPM mode: {args.ddpm_mode}')
    print(f'DDPM checkpoint: {args.ddpm_checkpoint}')
    print(f'DDPM patch size: {ddpm_patch_size}x{ddpm_patch_size}')
    print(f'DDPM stride: {ddpm_stride}')
    print(f'DDPM grid: {ddpm_grid}')
    print(f'SegFormer config: {args.segformer_config}')
    print(f'SegFormer checkpoint: {args.segformer_checkpoint}')
    print(f'Timesteps: {args.timesteps}')
    print('DDPM selected decoder blocks: [2, 5, 8, 11]')
    print(f'DDPM overlap fusion: 2D Gaussian weighted overlap-add')
    print('Local CA: T1<-D1, T2<-D2, T3<-D3, T4<-D4')
    print('Local CA key_scale: 4 for all four levels')
    print('=' * 100)

    image_tensor = load_image(args.image, device)
    if image_tensor.shape[-2:] != (1024, 1024):
        raise ValueError(f'This experiment requires a 1024x1024 input image, got {tuple(image_tensor.shape[-2:])}')

    ddpm_model = load_ddpm(args.ddpm_checkpoint, device, image_size=ddpm_patch_size)
    backbone = load_segformer_backbone(args.segformer_config, args.segformer_checkpoint, device)

    transformer_features = extract_transformer_features(backbone, image_tensor)
    high_ddpm_features, high_timestep_features = extract_highres_tiled_ddpm_features(ddpm_model, image_tensor, args.timesteps, args.seed, patch_size=ddpm_patch_size, stride=ddpm_stride)

    print('=' * 100)
    print('RUNNING MULTI-SCALE HIGH-RESOLUTION LOCAL CROSS ATTENTION')
    print('=' * 100)

    spatial_scale = 4
    ca_window_size = 16
    ca_results = []
    for scale_index in range(4):
        query = transformer_features[scale_index]
        key_value = high_ddpm_features[scale_index]
        print(f'T{scale_index + 1}: {tuple(query.shape)}')
        print(f'D{scale_index + 1}: {tuple(key_value.shape)}')
        expected_size = (query.shape[-2] * spatial_scale, query.shape[-1] * spatial_scale)
        if key_value.shape[-2:] != expected_size:
            raise ValueError(f'T{scale_index + 1}/D{scale_index + 1} spatial mismatch: expected {expected_size}, got {tuple(key_value.shape[-2:])}')
        ca = LocalCrossAttention(query_dim=query.shape[1], key_dim=key_value.shape[1], embed_dim=query.shape[1], num_heads=args.num_head).to(device)
        fused, attention = ca.forward_local(query, key_value, spatial_scale=spatial_scale, window_size=ca_window_size)
        ca_results.append({'fused': fused, 'attention': attention})
        print(f'Fused T{scale_index + 1}: {tuple(fused.shape)}')
        print(f'Attention T{scale_index + 1}: {tuple(attention.shape)}')
        del ca
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print('=' * 100)
    print('WARNING: LocalCrossAttention projection weights are randomly initialized for this diagnostic.')
    print('The CA visualizations therefore show spatial interaction behavior, not trained segmentation performance.')
    print('=' * 100)

    comparison_path = os.path.join(args.output_dir, 'feature_comparison_with_input.png')
    shared_comparison_path = os.path.join(args.output_dir, 'feature_comparison_shared_rms.png')
    selected_path = os.path.join(args.output_dir, 'highres_ddpm_selected_blocks.png')
    timestep_path = os.path.join(args.output_dir, 'highres_ddpm_timestep_comparison.png')
    stats_path = os.path.join(args.output_dir, 'highres_feature_statistics.txt')

    save_feature_comparison_with_input(image_tensor, transformer_features, high_ddpm_features, ca_results, comparison_path)
    save_shared_feature_comparison(image_tensor, transformer_features, high_ddpm_features, ca_results, shared_comparison_path)
    save_ddpm_selected_blocks_visualization(high_timestep_features, args.timesteps, selected_path)
    save_ddpm_timestep_concat_visualization(high_ddpm_features, high_timestep_features, args.timesteps, timestep_path)
    save_statistics(transformer_features, high_ddpm_features, high_timestep_features, ca_results, args.timesteps, stats_path, ddpm_patch_size, ddpm_stride, ddpm_grid)
    save_ca_layer_visualizations(image_tensor, transformer_features, high_ddpm_features, ca_results, args.output_dir)

    print('\n' + '=' * 100)
    print('OUTPUT')
    print('=' * 100)
    print(f'Multi-scale feature comparison: {comparison_path}')
    print(f'Shared RMS comparison: {shared_comparison_path}')
    print(f'High-res selected DDPM blocks: {selected_path}')
    print(f'High-res timestep comparison: {timestep_path}')
    print(f'Feature statistics: {stats_path}')
    print(f'Local CA T1: {os.path.join(args.output_dir, "local_ca_T1.png")}')
    print(f'Local CA T2: {os.path.join(args.output_dir, "local_ca_T2.png")}')
    print(f'Local CA T3: {os.path.join(args.output_dir, "local_ca_T3.png")}')
    print(f'Local CA T4: {os.path.join(args.output_dir, "local_ca_T4.png")}')
    print('=' * 100)
    print('FINISHED')
    print('=' * 100)


if __name__ == '__main__':
    main()
