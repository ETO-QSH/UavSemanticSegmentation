import os
import sys
import math
import random
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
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


def prepare_ddpm_input(image_tensor):
    image = F.interpolate(image_tensor, size=(256, 256), mode='bilinear', align_corners=False)
    return image * 2.0 - 1.0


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
    def __init__(self, query_dim, key_dim, embed_dim=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.q_proj = nn.Conv2d(query_dim, embed_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(key_dim, embed_dim, kernel_size=1, bias=False)
        self.out_proj = nn.Conv2d(embed_dim, query_dim, kernel_size=1, bias=False)

    def forward_local(self, query, key_value, key_scale=1):
        q = self.q_proj(query)
        k = self.k_proj(key_value)
        v = self.v_proj(key_value)
        b, d, h, w = q.shape
        if h % key_scale != 0 or w % key_scale != 0:
            raise ValueError(f'Query size {h}x{w} must be divisible by key_scale={key_scale}')
        kh = h * key_scale
        kw = w * key_scale
        if k.shape[-2:] != (kh, kw):
            raise ValueError(f'Expected key/value spatial size {(kh, kw)}, got {tuple(k.shape[-2:])}')
        k = k.view(b, d, h, key_scale, w, key_scale).permute(0, 2, 4, 1, 3, 5).contiguous()
        v = v.view(b, d, h, key_scale, w, key_scale).permute(0, 2, 4, 1, 3, 5).contiguous()
        k = k.view(b, h, w, d, key_scale * key_scale)
        v = v.view(b, h, w, d, key_scale * key_scale)
        q = q.permute(0, 2, 3, 1).unsqueeze(-1)
        attention = (q * k).sum(dim=3) / math.sqrt(d)
        attention = torch.softmax(attention, dim=-1)
        fused = (attention.unsqueeze(3) * v).sum(dim=-1)
        fused = fused.permute(0, 3, 1, 2).contiguous()
        return query + self.out_proj(fused), attention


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


def load_ddpm(checkpoint_path, device):
    print('=' * 100)
    print('LOADING DDPM')
    print('=' * 100)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = extract_state_dict(checkpoint)
    state_dict = clean_ddpm_state_dict(state_dict)
    model = DDPMDecoderExtractor(in_channel=6, out_channel=3, inner_channel=128, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.2, image_size=256)
    model_state = model.unet.state_dict()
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


@torch.no_grad()
def extract_ddpm_features(ddpm_model, image_tensor, timesteps, seed):
    ddpm_input = prepare_ddpm_input(image_tensor)
    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = build_diffusion_schedule(ddpm_input.device)
    timestep_features = {}
    timestep_scale_features = {}
    selected_indices = [2, 5, 8, 11]
    diagnostic_indices = [0, 3, 6, 9, 12]
    for timestep in timesteps:
        features = run_single_ddpm_input(ddpm_model, ddpm_input, timestep, seed, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
        timestep_features[timestep] = features
        timestep_scale_features[timestep] = [features[index] for index in selected_indices] + [features[12]]
        print('=' * 100)
        print(f'DDPM LOW-RESOLUTION TIMESTEP {timestep}')
        print('=' * 100)
        for index, feature in enumerate(features):
            print(f'Block {index:02d}: {tuple(feature.shape)}')
        print(f'Selected fusion blocks: {selected_indices}')
        print(f'Diagnostic D5 block: {diagnostic_indices[-1]}')
        print('=' * 100)
    ddpm_features = []
    for scale_index in range(4):
        scale_features = [timestep_scale_features[timestep][scale_index] for timestep in timesteps]
        ddpm_feature = torch.cat(scale_features, dim=1)
        ddpm_features.append(ddpm_feature)
    print('=' * 100)
    print('LOW-RESOLUTION DDPM FEATURES')
    print('=' * 100)
    print('Selected decoder indices: [2, 5, 8, 11]')
    for index, feature in enumerate(ddpm_features):
        print(f'D{index + 1}: {tuple(feature.shape)}')
    print('D5: discarded from fusion')
    print('=' * 100)
    return ddpm_features, timestep_features, timestep_scale_features, ddpm_input


@torch.no_grad()
def extract_highres_tiled_ddpm_features(ddpm_model, image_tensor, timesteps, seed, patch_size=256):
    height, width = image_tensor.shape[-2:]
    if height != 1024 or width != 1024:
        raise ValueError(f'High-resolution tiled DDPM requires 1024x1024 input, got {height}x{width}')
    sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = build_diffusion_schedule(image_tensor.device)
    selected_indices = [2, 5, 8, 11]
    timestep_features = {}
    stitched_timestep_features = {}
    for timestep in timesteps:
        patch_scale_features = [[] for _ in range(4)]
        for row in range(4):
            for col in range(4):
                y0 = row * patch_size
                y1 = y0 + patch_size
                x0 = col * patch_size
                x1 = x0 + patch_size
                patch = image_tensor[:, :, y0:y1, x0:x1]
                ddpm_input = prepare_ddpm_patch_input(patch)
                features = run_single_ddpm_input(ddpm_model, ddpm_input, timestep, seed + row * 4 + col, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
                for scale_index, block_index in enumerate(selected_indices):
                    patch_scale_features[scale_index].append(features[block_index].detach().cpu())
                del features
                del patch
                del ddpm_input
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        stitched_scales = []
        for scale_index in range(4):
            patch_features = patch_scale_features[scale_index]
            patch_h, patch_w = patch_features[0].shape[-2:]
            rows = []
            for row in range(4):
                row_features = torch.cat(patch_features[row * 4:(row + 1) * 4], dim=-1)
                rows.append(row_features)
            stitched = torch.cat(rows, dim=-2).to(image_tensor.device)
            stitched_scales.append(stitched)
        stitched_timestep_features[timestep] = stitched_scales
        timestep_features[timestep] = stitched_scales
        print('=' * 100)
        print(f'DDPM HIGH-RESOLUTION TILED TIMESTEP {timestep}')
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
    for index, feature in enumerate(ddpm_features):
        print(f'D{index + 1}: {tuple(feature.shape)}')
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


def save_statistics(transformer_features, ddpm_features, timestep_features, timesteps, output_path):
    lines = []
    lines.append('DDPM-SegFormer FEATURE STATISTICS')
    lines.append('=' * 100)
    lines.append('DDPM selected decoder indices: [2, 5, 8, 11]')
    lines.append('D5 is discarded.')
    lines.append('')
    lines.append('TRANSFORMER')
    for index, feature in enumerate(transformer_features):
        stats = feature_statistics(feature)
        lines.append(f'T{index + 1}: mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    lines.append('')
    lines.append('DDPM SELECTED FEATURES')
    for timestep in timesteps:
        lines.append(f't={timestep}')
        selected_indices = [2, 5, 8, 11]
        for scale_index, block_index in enumerate(selected_indices):
            feature = timestep_features[timestep][block_index]
            stats = feature_statistics(feature)
            lines.append(f'D{scale_index + 1} Block{block_index:02d}: mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    lines.append('')
    lines.append('DDPM CONCATENATED')
    for index, feature in enumerate(ddpm_features):
        stats = feature_statistics(feature)
        lines.append(f'D{index + 1}: mean={stats["mean"]:.8f}, std={stats["std"]:.8f}, q01={stats["q01"]:.8f}, q50={stats["q50"]:.8f}, q99={stats["q99"]:.8f}, max={stats["max"]:.8f}')
    Path(output_path).write_text('\n'.join(lines), encoding='utf-8')


def save_feature_comparison_with_input(image_tensor, transformer_features, ddpm_features, output_path):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for scale_index in range(4):
        transformer_image = normalize_feature(transformer_features[scale_index])[0].detach().float().cpu().numpy()
        ddpm_image = normalize_feature(ddpm_features[scale_index])[0].detach().float().cpu().numpy()
        shared = shared_normalize_features([transformer_features[scale_index], ddpm_features[scale_index]])
        transformer_shared = shared[0][0].detach().float().cpu().numpy()
        ddpm_shared = shared[1][0].detach().float().cpu().numpy()
        axes[scale_index, 0].imshow(original)
        axes[scale_index, 0].set_title(f'Input | T{scale_index + 1}')
        axes[scale_index, 0].axis('off')
        axes[scale_index, 1].imshow(transformer_image, cmap='gray')
        axes[scale_index, 1].set_title(f'T{scale_index + 1} | {tuple(transformer_features[scale_index].shape)}')
        axes[scale_index, 1].axis('off')
        axes[scale_index, 2].imshow(ddpm_image, cmap='gray')
        axes[scale_index, 2].set_title(f'D{scale_index + 1} | Block {[2, 5, 8, 11][scale_index]}')
        axes[scale_index, 2].axis('off')
        axes[scale_index, 3].imshow(ddpm_shared, cmap='gray')
        axes[scale_index, 3].set_title(f'D{scale_index + 1} shared RMS')
        axes[scale_index, 3].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_ddpm_selected_blocks_visualization(timestep_features, timesteps, output_path):
    selected_indices = [2, 5, 8, 11]
    fig, axes = plt.subplots(4, len(timesteps), figsize=(5 * len(timesteps), 20))
    if len(timesteps) == 1:
        axes = axes[:, None]
    for scale_index, block_index in enumerate(selected_indices):
        for timestep_index, timestep in enumerate(timesteps):
            feature = timestep_features[timestep][block_index]
            image = normalize_feature(feature)[0].detach().float().cpu().numpy()
            axes[scale_index, timestep_index].imshow(image, cmap='gray')
            axes[scale_index, timestep_index].set_title(f'D{scale_index + 1} | Block {block_index} | t={timestep}')
            axes[scale_index, timestep_index].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_ddpm_all_blocks_visualization(timestep_features, timesteps, output_path):
    fig, axes = plt.subplots(15, len(timesteps), figsize=(5 * len(timesteps), 42))
    if len(timesteps) == 1:
        axes = axes[:, None]
    for timestep_index, timestep in enumerate(timesteps):
        for block_index in range(15):
            feature = timestep_features[timestep][block_index]
            image = normalize_feature(feature)[0].detach().float().cpu().numpy()
            axes[block_index, timestep_index].imshow(image, cmap='gray')
            axes[block_index, timestep_index].set_title(f't={timestep} | Block {block_index} | {tuple(feature.shape[-2:])}')
            axes[block_index, timestep_index].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def save_ddpm_timestep_concat_visualization(ddpm_features, timestep_features, timesteps, output_path):
    selected_indices = [2, 5, 8, 11]
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    for scale_index, block_index in enumerate(selected_indices):
        for timestep_index, timestep in enumerate(timesteps):
            feature = timestep_features[timestep][block_index]
            image = normalize_feature(feature)[0].detach().float().cpu().numpy()
            axes[scale_index, timestep_index].imshow(image, cmap='gray')
            axes[scale_index, timestep_index].set_title(f'D{scale_index + 1} | t={timestep}')
            axes[scale_index, timestep_index].axis('off')
        fused_image = normalize_feature(ddpm_features[scale_index])[0].detach().float().cpu().numpy()
        axes[scale_index, 3].imshow(fused_image, cmap='gray')
        axes[scale_index, 3].set_title(f'D{scale_index + 1} | concat')
        axes[scale_index, 3].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_ca_visualization(image_tensor, transformer_feature, ddpm_feature, fused_feature, attention_map, title, output_path):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    transformer_image = normalize_feature(transformer_feature)[0].detach().float().cpu().numpy()
    ddpm_image = normalize_feature(ddpm_feature)[0].detach().float().cpu().numpy()
    fused_image = normalize_feature(fused_feature)[0].detach().float().cpu().numpy()

    if attention_map.dim() == 4:
        attention_image = attention_map[0]
    elif attention_map.dim() == 3:
        attention_image = attention_map[0]
    else:
        attention_image = attention_map

    attention_image = attention_image.detach().float().cpu().numpy()

    if attention_image.ndim == 3:
        attention_image = attention_image.mean(axis=-1)

    attention_image = np.squeeze(attention_image)

    low = np.quantile(attention_image, 0.01)
    high = np.quantile(attention_image, 0.99)
    attention_image = np.clip((attention_image - low) / (high - low + 1e-8), 0, 1)

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    axes[0].imshow(original)
    axes[0].set_title('Input 1024x1024')
    axes[0].axis('off')

    axes[1].imshow(transformer_image, cmap='gray')
    axes[1].set_title(f'T1 {tuple(transformer_feature.shape)}')
    axes[1].axis('off')

    axes[2].imshow(ddpm_image, cmap='gray')
    axes[2].set_title(f'DDPM {tuple(ddpm_feature.shape)}')
    axes[2].axis('off')

    axes[3].imshow(attention_image, cmap='gray')
    axes[3].set_title(f'Local CA Attention {tuple(attention_map.shape)}')
    axes[3].axis('off')

    axes[4].imshow(fused_image, cmap='gray')
    axes[4].set_title(f'Fused Feature {tuple(fused_feature.shape)}')
    axes[4].axis('off')

    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def save_ca_comparison(image_tensor, transformer_feature, low_ddpm, low_fused, low_attention, high_ddpm, high_fused, high_attention, output_path):
    original = image_tensor[0].permute(1, 2, 0).detach().float().cpu().numpy().clip(0, 1)
    transformer_image = normalize_feature(transformer_feature)[0].detach().float().cpu().numpy()
    low_ddpm_image = normalize_feature(low_ddpm)[0].detach().float().cpu().numpy()
    high_ddpm_image = normalize_feature(high_ddpm)[0].detach().float().cpu().numpy()
    low_fused_image = normalize_feature(low_fused)[0].detach().float().cpu().numpy()
    high_fused_image = normalize_feature(high_fused)[0].detach().float().cpu().numpy()

    low_attention_image = low_attention[0].mean(dim=-1).detach().float().cpu().numpy()
    high_attention_image = high_attention[0].mean(dim=-1).detach().float().cpu().numpy()

    low_attention_image = np.squeeze(low_attention_image)
    high_attention_image = np.squeeze(high_attention_image)

    low_a = np.quantile(low_attention_image, 0.01)
    low_b = np.quantile(low_attention_image, 0.99)
    high_a = np.quantile(high_attention_image, 0.01)
    high_b = np.quantile(high_attention_image, 0.99)

    low_attention_image = np.clip((low_attention_image - low_a) / (low_b - low_a + 1e-8), 0, 1)
    high_attention_image = np.clip((high_attention_image - high_a) / (high_b - high_a + 1e-8), 0, 1)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Input')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(transformer_image, cmap='gray')
    axes[0, 1].set_title(f'SegFormer T1 {tuple(transformer_feature.shape[-2:])}')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(low_ddpm_image, cmap='gray')
    axes[0, 2].set_title(f'Low-res DDPM D1 {tuple(low_ddpm.shape[-2:])}')
    axes[0, 2].axis('off')

    axes[0, 3].imshow(low_attention_image, cmap='gray')
    axes[0, 3].set_title(f'Low-res Local CA {tuple(low_attention.shape)}')
    axes[0, 3].axis('off')

    axes[1, 0].imshow(original)
    axes[1, 0].set_title('Input')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(high_ddpm_image, cmap='gray')
    axes[1, 1].set_title(f'High-res DDPM D1 {tuple(high_ddpm.shape[-2:])}')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(high_attention_image, cmap='gray')
    axes[1, 2].set_title(f'High-res Local CA {tuple(high_attention.shape)}')
    axes[1, 2].axis('off')

    axes[1, 3].imshow(high_fused_image, cmap='gray')
    axes[1, 3].set_title('High-res Fused Feature')
    axes[1, 3].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='dataset/examples/images/0000.png')
    parser.add_argument('--ddpm-checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_loveda_adapt/best.pth')
    parser.add_argument('--segformer-config', type=str, default='DDPM-SegFormer/ddpm_sf5_config.py')
    parser.add_argument('--segformer-checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_sf5_loveda/best_loveda_mIoU_epoch_10.pth')
    parser.add_argument('--output-dir', type=str, default='DDPM-SegFormer/expt/compare_ddpm_segformer')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--timesteps', type=int, nargs='+', default=[50, 100, 400])
    parser.add_argument('--ca-dim', type=int, default=128)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 100)
    print('DDPM-SegFormer LOW-RESOLUTION VS HIGH-RESOLUTION LOCAL CA')
    print('=' * 100)
    print(f'Device: {device}')
    print(f'Image: {args.image}')
    print(f'DDPM checkpoint: {args.ddpm_checkpoint}')
    print(f'SegFormer config: {args.segformer_config}')
    print(f'SegFormer checkpoint: {args.segformer_checkpoint}')
    print(f'Timesteps: {args.timesteps}')
    print('DDPM selected decoder blocks: [2, 5, 8, 11]')
    print('Low-resolution DDPM: 1024 -> 256')
    print('High-resolution DDPM: 1024 -> 16 x 256 patches -> stitch')
    print('High-resolution local CA: T1 256x256 queries 4x4 DDPM D1 windows')
    print('=' * 100)
    image_tensor = load_image(args.image, device)
    ddpm_model = load_ddpm(args.ddpm_checkpoint, device)
    backbone = load_segformer_backbone(args.segformer_config, args.segformer_checkpoint, device)
    transformer_features = extract_transformer_features(backbone, image_tensor)
    low_ddpm_features, low_timestep_features, low_timestep_scale_features, low_ddpm_input = extract_ddpm_features(ddpm_model, image_tensor, args.timesteps, args.seed)
    high_ddpm_features, high_timestep_features = extract_highres_tiled_ddpm_features(ddpm_model, image_tensor, args.timesteps, args.seed, patch_size=256)
    print('=' * 100)
    print('RUNNING LOCAL CROSS ATTENTION')
    print('=' * 100)
    t1 = transformer_features[0]
    low_d1 = low_ddpm_features[0]
    high_d1 = high_ddpm_features[0]
    print(f'T1: {tuple(t1.shape)}')
    print(f'Low-resolution D1: {tuple(low_d1.shape)}')
    print(f'High-resolution D1: {tuple(high_d1.shape)}')
    low_ca = LocalCrossAttention(query_dim=t1.shape[1], key_dim=low_d1.shape[1], embed_dim=args.ca_dim).to(device)
    high_ca = LocalCrossAttention(query_dim=t1.shape[1], key_dim=high_d1.shape[1], embed_dim=args.ca_dim).to(device)
    low_fused, low_attention = low_ca.forward_local(t1, low_d1, key_scale=1)
    high_fused, high_attention = high_ca.forward_local(t1, high_d1, key_scale=4)
    print(f'Low-resolution fused feature: {tuple(low_fused.shape)}')
    print(f'Low-resolution attention: {tuple(low_attention.shape)}')
    print(f'High-resolution fused feature: {tuple(high_fused.shape)}')
    print(f'High-resolution local attention: {tuple(high_attention.shape)}')
    print('=' * 100)
    print('WARNING: LocalCrossAttention projection weights are randomly initialized for this diagnostic.')
    print('Therefore the CA visualizations compare spatial behavior only and do not represent trained segmentation performance.')
    print('=' * 100)
    comparison_path = os.path.join(args.output_dir, 'feature_comparison_with_input.png')
    selected_path = os.path.join(args.output_dir, 'ddpm_selected_blocks.png')
    all_blocks_path = os.path.join(args.output_dir, 'ddpm_all_15_blocks.png')
    timestep_path = os.path.join(args.output_dir, 'ddpm_timestep_comparison.png')
    stats_path = os.path.join(args.output_dir, 'feature_statistics.txt')
    low_ca_path = os.path.join(args.output_dir, 'lowres_local_ca.png')
    high_ca_path = os.path.join(args.output_dir, 'highres_local_ca.png')
    ca_comparison_path = os.path.join(args.output_dir, 'local_ca_comparison.png')
    save_feature_comparison_with_input(image_tensor, transformer_features, low_ddpm_features, comparison_path)
    save_ddpm_selected_blocks_visualization(low_timestep_features, args.timesteps, selected_path)
    save_ddpm_all_blocks_visualization(low_timestep_features, args.timesteps, all_blocks_path)
    save_ddpm_timestep_concat_visualization(low_ddpm_features, low_timestep_features, args.timesteps, timestep_path)
    save_statistics(transformer_features, low_ddpm_features, low_timestep_features, args.timesteps, stats_path)
    save_ca_visualization(image_tensor, t1, low_d1, low_fused, low_attention, 'Low-resolution Local CA', low_ca_path)
    save_ca_visualization(image_tensor, t1, high_d1, high_fused, high_attention, 'High-resolution Local CA', high_ca_path)
    save_ca_comparison(image_tensor, t1, low_d1, low_fused, low_attention, high_d1, high_fused, high_attention, ca_comparison_path)
    print('\n' + '=' * 100)
    print('OUTPUT')
    print('=' * 100)
    print(f'Feature comparison: {comparison_path}')
    print(f'Selected DDPM blocks: {selected_path}')
    print(f'All 15 DDPM blocks: {all_blocks_path}')
    print(f'Timestep comparison: {timestep_path}')
    print(f'Statistics: {stats_path}')
    print(f'Low-resolution Local CA: {low_ca_path}')
    print(f'High-resolution Local CA: {high_ca_path}')
    print(f'CA comparison: {ca_comparison_path}')
    print('=' * 100)
    print('FINISHED')
    print('=' * 100)


if __name__ == '__main__':
    main()