import os
import sys
import math
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet

from mmengine.config import Config
from mmseg.models import build_backbone

config_path = "DDPM-SegFormer/ddpm_sf5_config.py"
image_path = "dataset/examples/images/0000.png"


def load_image(path, size, mean=None, std=None, device="cuda"):
    image = Image.open(path).convert("RGB")
    image = image.resize((size, size), Image.BILINEAR)
    image = torch.from_numpy(np.asarray(image).copy()).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    if mean is not None and std is not None:
        mean = torch.tensor(mean, dtype=image.dtype).view(1, 3, 1, 1)
        std = torch.tensor(std, dtype=image.dtype).view(1, 3, 1, 1)
        image = (image - mean) / std
    return image.to(device)


def load_ddpm_image(path, size, device):
    image = Image.open(path).convert("RGB")
    image = image.resize((size, size), Image.BILINEAR)
    image = torch.from_numpy(np.asarray(image).copy()).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    image = image * 2.0 - 1.0
    return image.to(device)


def cosine_betas(n_timestep, device):
    steps = n_timestep + 1
    x = torch.linspace(0, n_timestep, steps, dtype=torch.float64, device=device)
    alphas_cumprod = torch.cos(((x / n_timestep) + 0.008) / 1.008 * math.pi / 2.0) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999).float()


def q_sample(x_start, t, noise, betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[t]).view(-1, 1, 1, 1)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod[t]).view(-1, 1, 1, 1)
    return sqrt_alphas_cumprod * x_start + sqrt_one_minus_alphas_cumprod * noise


def unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "ema" in checkpoint and isinstance(checkpoint["ema"], dict):
        print("[Checkpoint] Using EMA weights from checkpoint['ema']")
        return checkpoint["ema"]
    if isinstance(checkpoint, dict) and "ema_state_dict" in checkpoint and isinstance(checkpoint["ema_state_dict"], dict):
        print("[Checkpoint] Using EMA weights from checkpoint['ema_state_dict']")
        return checkpoint["ema_state_dict"]
    if isinstance(checkpoint, dict) and "model" in checkpoint and isinstance(checkpoint["model"], dict):
        print("[Checkpoint] Using weights from checkpoint['model']")
        return checkpoint["model"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        print("[Checkpoint] Using weights from checkpoint['state_dict']")
        return checkpoint["state_dict"]
    print("[Checkpoint] Using checkpoint directly")
    return checkpoint


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ["module.", "ddpm_model.model.", "ddpm_model.", "model."]:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned


def load_ddpm(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = clean_state_dict(unwrap_state_dict(checkpoint))
    expected = set(model.state_dict().keys())
    filtered = {key: value for key, value in state_dict.items() if key in expected}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"[Checkpoint] Matched keys: {len(filtered)} / {len(expected)}")
    print(f"[Checkpoint] Missing keys: {len(missing)}")
    print(f"[Checkpoint] Unexpected keys after filtering: {len(unexpected)}")
    if missing:
        print("[Checkpoint] Missing sample:", missing[:20])
    return model


def print_module_structure(model):
    print("\n" + "=" * 110)
    print("DDPM DOWN MODULE STRUCTURE")
    print("=" * 110)
    for i, layer in enumerate(model.downs):
        print(f"downs[{i:02d}] {layer.__class__.__name__}")
    print("\n" + "=" * 110)
    print("DDPM MID MODULE STRUCTURE")
    print("=" * 110)
    for i, layer in enumerate(model.mid):
        print(f"mid[{i}] {layer.__class__.__name__}")
    print("\n" + "=" * 110)
    print("DDPM UP MODULE STRUCTURE")
    print("=" * 110)
    for i, layer in enumerate(model.ups):
        print(f"ups[{i:02d}] {layer.__class__.__name__}")


def feature_stats(name, feature):
    return f"{name:<18} shape={str(tuple(feature.shape)):<28} min={feature.min().item(): .6f} max={feature.max().item(): .6f} mean={feature.mean().item(): .6f} std={feature.std().item(): .6f}"


def normalize_feature(feature):
    feature = feature.detach().float()[0].mean(dim=0)
    low = torch.quantile(feature.flatten(), 0.01)
    high = torch.quantile(feature.flatten(), 0.99)
    feature = (feature - low) / (high - low + 1e-8)
    return feature.clamp(0, 1).cpu().numpy()


def save_feature(feature, path, title):
    array = normalize_feature(feature)
    plt.figure(figsize=(6, 6))
    plt.imshow(array, cmap="gray")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_channels(feature, path, title, count=16):
    feature = feature.detach().float()[0]
    count = min(count, feature.shape[0])
    cols = 4
    rows = math.ceil(count / cols)
    plt.figure(figsize=(12, 3 * rows))
    for i in range(count):
        current = feature[i]
        low = torch.quantile(current.flatten(), 0.01)
        high = torch.quantile(current.flatten(), 0.99)
        current = ((current - low) / (high - low + 1e-8)).clamp(0, 1)
        plt.subplot(rows, cols, i + 1)
        plt.imshow(current.cpu().numpy(), cmap="gray")
        plt.axis("off")
        plt.title(f"ch{i}")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def capture_mid_features(model):
    captured = {}
    handles = []
    for i, layer in enumerate(model.mid):
        handles.append(layer.register_forward_hook(lambda module, inputs, output, idx=i: captured.__setitem__(idx, output.detach())))
    return captured, handles


def extract_ddpm_features(model, image, timestep, betas, capture_mid):
    noise = torch.randn_like(image)
    noisy_image = q_sample(image, timestep, noise, betas)
    model_input = torch.cat([image, noisy_image], dim=1)
    capture_mid.clear()
    with torch.inference_mode():
        encoder_features, decoder_features = model(model_input, timestep, feat_need=True)
    return encoder_features, capture_mid, decoder_features, noisy_image


def inspect_segformer(cfg, image_path, output_dir, device):
    print("\n" + "=" * 110)
    print("SEGFORMER-B5 REAL BACKBONE FEATURES")
    print("=" * 110)
    backbone = build_backbone(cfg.model.backbone).to(device).eval()
    preprocessor = cfg.model.data_preprocessor
    mean = preprocessor.mean if hasattr(preprocessor, "mean") else [123.675, 116.28, 103.53]
    std = preprocessor.std if hasattr(preprocessor, "std") else [58.395, 57.12, 57.375]
    mean = [x / 255.0 for x in mean]
    std = [x / 255.0 for x in std]
    image = load_image(image_path, 1024, mean, std, device)
    print(f"Input: {tuple(image.shape)}")
    try:
        with torch.inference_mode():
            features = backbone(image)
    except RuntimeError as exc:
        print("[SegFormer] 1024x1024 forward failed:", exc)
        print("[SegFormer] Falling back to CPU for scale verification.")
        backbone = backbone.cpu()
        image = image.cpu()
        with torch.inference_mode():
            features = backbone(image)
    seg_dir = output_dir / "segformer"
    seg_dir.mkdir(parents=True, exist_ok=True)
    for i, feature in enumerate(features):
        print(feature_stats(f"T{i + 1}", feature))
        save_feature(feature, seg_dir / f"T{i + 1}_mean.png", f"T{i + 1} {tuple(feature.shape)}")
        save_channels(feature, seg_dir / f"T{i + 1}_channels.png", f"T{i + 1} channels {tuple(feature.shape)}", 16)
    print("[SegFormer] Expected MiT-B5 scales for 1024x1024: T1=256x256, T2=128x128, T3=64x64, T4=32x32")
    del backbone, image, features
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=config_path)
    parser.add_argument("--image", default=image_path)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default="DDPM-SegFormer/expt/inspect_ddpm_features_output")
    parser.add_argument("--ddpm-size", type=int, default=256)
    parser.add_argument("--n-timestep", type=int, default=2000)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[50, 100, 400])
    parser.add_argument("--channel-preview", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config.fromfile(args.config)
    ddpm_cfg = cfg.model.ddpm
    checkpoint_path = args.checkpoint if args.checkpoint is not None else ddpm_cfg.checkpoint
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 110)
    print("DDPM-SegFormer COMPLETE FEATURE INSPECTION")
    print("=" * 110)
    print(f"mmcv version: {mmcv.__version__}")
    print(f"Config: {args.config}")
    print(f"Image: {args.image}")
    print(f"DDPM checkpoint: {checkpoint_path}")
    print(f"DDPM input size: {args.ddpm_size}x{args.ddpm_size}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Device: {device}")

    model = UNet(in_channel=ddpm_cfg.in_channel, out_channel=ddpm_cfg.out_channel, inner_channel=ddpm_cfg.inner_channel, norm_groups=32, channel_mults=tuple(ddpm_cfg.channel_mults), attn_res=tuple(ddpm_cfg.attn_res), res_blocks=ddpm_cfg.res_blocks, dropout=ddpm_cfg.dropout, with_noise_level_emb=True, image_size=ddpm_cfg.image_size).to(device).eval()
    load_ddpm(model, checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    print_module_structure(model)

    ddpm_image = load_ddpm_image(args.image, args.ddpm_size, device)
    betas = cosine_betas(args.n_timestep, device)
    mid_capture, hooks = capture_mid_features(model)

    print("\n" + "=" * 110)
    print("DDPM FEATURE EXTRACTION")
    print("=" * 110)

    for timestep_value in args.timesteps:
        timestep_dir = output_dir / f"t{timestep_value}"
        encoder_dir = timestep_dir / "encoder"
        mid_dir = timestep_dir / "mid"
        decoder_dir = timestep_dir / "decoder"
        encoder_dir.mkdir(parents=True, exist_ok=True)
        mid_dir.mkdir(parents=True, exist_ok=True)
        decoder_dir.mkdir(parents=True, exist_ok=True)
        timestep = torch.tensor([timestep_value], dtype=torch.long, device=device)
        encoder_features, mid_features, decoder_features, noisy_image = extract_ddpm_features(model, ddpm_image, timestep, betas, mid_capture)
        print("\n" + "#" * 110)
        print(f"TIMESTEP = {timestep_value}")
        print("#" * 110)
        print(f"x0:       {tuple(ddpm_image.shape)}")
        print(f"x_t:      {tuple(noisy_image.shape)}")
        print("\n[Encoder features]")
        for i, feature in enumerate(encoder_features):
            print(feature_stats(f"E{i:02d}", feature))
            save_feature(feature, encoder_dir / f"E{i:02d}_mean.png", f"t={timestep_value} E{i:02d} {tuple(feature.shape)}")
        print("\n[Mid features]")
        for i in range(len(model.mid)):
            feature = mid_features[i]
            print(feature_stats(f"M{i}", feature))
            save_feature(feature, mid_dir / f"M{i}_mean.png", f"t={timestep_value} M{i} {tuple(feature.shape)}")
            save_channels(feature, mid_dir / f"M{i}_channels.png", f"t={timestep_value} M{i} channels {tuple(feature.shape)}", args.channel_preview)
        print("\n[Decoder features returned by Reverse(fd)]")
        for i, feature in enumerate(decoder_features):
            print(feature_stats(f"D{i:02d}", feature))
            save_feature(feature, decoder_dir / f"D{i:02d}_mean.png", f"t={timestep_value} D{i:02d} {tuple(feature.shape)}")
        print("\n[Decoder stage grouping]")
        for stage in range(5):
            start = stage * (model.__dict__.get("res_blocks", 2) + 1)
            end = start + 3
            if end <= len(decoder_features):
                print(f"Stage {stage + 1}: D{start:02d}-D{end - 1:02d} -> resolution {tuple(decoder_features[start].shape[2:])}")
        print("\n[Potential paper-scale candidates: last ResBlock of each decoder stage]")
        candidate_indices = [2, 5, 8, 11, 14]
        for stage, index in enumerate(candidate_indices, 1):
            feature = decoder_features[index]
            print(feature_stats(f"D{stage}", feature))
            save_feature(feature, timestep_dir / f"paper_D{stage}_mean.png", f"t={timestep_value} paper D{stage} {tuple(feature.shape)}")
            save_channels(feature, timestep_dir / f"paper_D{stage}_channels.png", f"t={timestep_value} paper D{stage} channels {tuple(feature.shape)}", args.channel_preview)

    for handle in hooks:
        handle.remove()

    print("\n" + "=" * 110)
    print("SEGFORMER SCALE CHECK")
    print("=" * 110)
    inspect_segformer(cfg, args.image, output_dir, device)

    print("\n" + "=" * 110)
    print("EXPECTED CROSS-DOMAIN SCALE REFERENCE")
    print("=" * 110)
    print("SegFormer T1 = 256x256, C=64")
    print("SegFormer T2 = 128x128, C=128")
    print("SegFormer T3 = 64x64,   C=320")
    print("SegFormer T4 = 32x32,   C=512")
    print("DDPM decoder candidate D1 = 256x256")
    print("DDPM decoder candidate D2 = 128x128")
    print("DDPM decoder candidate D3 = 64x64")
    print("DDPM decoder candidate D4 = 32x32")
    print("DDPM decoder candidate D5 = 16x16")
    print("\nOutput directory:", output_dir.resolve())


if __name__ == "__main__":
    main()
