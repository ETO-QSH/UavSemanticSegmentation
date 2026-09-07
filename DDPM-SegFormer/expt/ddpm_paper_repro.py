import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import matplotlib.pyplot as plt
from ddpm.utils.unet import UNet


def load_image(path, image_size):
    image = Image.open(path).convert("RGB")
    image = image.resize((image_size, image_size), Image.BILINEAR)
    image = TF.to_tensor(image).unsqueeze(0) * 2.0 - 1.0
    return image


def load_ddpm_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "ema" in checkpoint:
        state_dict = checkpoint["ema"]
        print("[Checkpoint] Using checkpoint['ema']")
    elif "ema_state_dict" in checkpoint:
        state_dict = checkpoint["ema_state_dict"]
        print("[Checkpoint] Using checkpoint['ema_state_dict']")
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        print("[Checkpoint] Using checkpoint['state_dict']")
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
        print("[Checkpoint] Using checkpoint['model']")
    else:
        state_dict = checkpoint
        print("[Checkpoint] Using checkpoint directly")
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[7:]
        if k.startswith("model."):
            k = k[6:]
        cleaned[k] = v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[Checkpoint] Missing keys: {len(missing)}")
    print(f"[Checkpoint] Unexpected keys: {len(unexpected)}")
    if len(missing) > 0:
        print("[Checkpoint] Missing:", missing[:20])
    if len(unexpected) > 0:
        print("[Checkpoint] Unexpected:", unexpected[:20])
    return model


def make_cosine_schedule(n_timestep, device):
    steps = n_timestep + 1
    x = torch.linspace(0, n_timestep, steps, dtype=torch.float64, device=device)
    alphas_cumprod = torch.cos(((x / n_timestep) + 0.008) / 1.008 * torch.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    betas = torch.clip(betas, 0.0001, 0.9999)
    return betas.float()


def q_sample(x_start, t, noise, betas):
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    sqrt_alpha = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus_alpha = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise


def extract_decoder_features(model, image, timestep, betas):
    noise = torch.randn_like(image)
    noisy_image = q_sample(image, timestep, noise, betas)
    model_input = torch.cat([image, noisy_image], dim=1)
    with torch.no_grad():
        encoder_features, decoder_features = model(model_input, timestep, feat_need=True)
    return decoder_features


def print_feature_info(name, features):
    print(f"\n{'=' * 90}")
    print(name)
    print(f"{'=' * 90}")
    for i, feature in enumerate(features):
        print(f"{i}: shape={tuple(feature.shape)}, min={feature.min().item():.6f}, max={feature.max().item():.6f}, mean={feature.mean().item():.6f}, std={feature.std().item():.6f}")


def normalize_feature(feature):
    feature = feature.detach().float()
    feature = feature[0]
    feature = feature.mean(dim=0)
    feature = feature - feature.min()
    feature = feature / (feature.max() + 1e-8)
    return feature.cpu().numpy()


def save_feature(feature, path, title):
    array = normalize_feature(feature)
    plt.figure(figsize=(6, 6))
    plt.imshow(array, cmap="gray")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_channel_grid(feature, path, title, num_channels=16):
    feature = feature[0].detach().float()
    num_channels = min(num_channels, feature.shape[0])
    cols = 4
    rows = (num_channels + cols - 1) // cols
    plt.figure(figsize=(12, 3 * rows))
    for i in range(num_channels):
        array = feature[i]
        array = array - array.min()
        array = array / (array.max() + 1e-8)
        plt.subplot(rows, cols, i + 1)
        plt.imshow(array.cpu().numpy(), cmap="gray")
        plt.axis("off")
        plt.title(f"ch{i}")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


class PaperDDPMFeatureFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.d12 = nn.Sequential(nn.Conv2d(256, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.d3 = nn.Sequential(nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.d4 = nn.Sequential(nn.Conv2d(512, 320, 1), nn.BatchNorm2d(320), nn.ReLU(inplace=True), nn.Conv2d(320, 320, 3, padding=1), nn.BatchNorm2d(320), nn.ReLU(inplace=True))
        self.d5 = nn.Sequential(nn.Conv2d(512, 512, 1), nn.BatchNorm2d(512), nn.ReLU(inplace=True), nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True))

    def forward(self, decoder_features):
        d1, d2, d3, d4, d5 = decoder_features
        d1 = F.avg_pool2d(d1, kernel_size=2, stride=2)
        d12 = torch.cat([d1, d2], dim=1)
        d12 = self.d12(d12)
        d3 = self.d3(d3)
        d4 = self.d4(d4)
        d5 = self.d5(d5)
        return [d12, d3, d4, d5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="expt/ddpm_paper_repro_output")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--timesteps", type=int, nargs="+", default=[50, 100, 400])
    parser.add_argument("--n-timestep", type=int, default=2000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("DDPM-SegFormer PAPER DDPM FEATURE REPRODUCTION")
    print("=" * 100)
    print(f"Image:      {args.image}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output:     {output_dir}")
    print(f"Timesteps:  {args.timesteps}")
    print(f"Device:     {device}")

    model = UNet(in_channel=6, out_channel=3, inner_channel=128, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.2, with_noise_level_emb=True, image_size=args.image_size).to(device)
    model = load_ddpm_checkpoint(model, args.checkpoint, device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    image = load_image(args.image, args.image_size).to(device)
    betas = make_cosine_schedule(args.n_timestep, device)

    print("\n" + "=" * 100)
    print("UNET STRUCTURE")
    print("=" * 100)
    print(model)

    print("\n" + "=" * 100)
    print("EXPECTED PAPER DECODER FEATURE SCALES")
    print("=" * 100)
    print("D1: 256x256")
    print("D2: 128x128")
    print("D3: 64x64")
    print("D4: 32x32")
    print("D5: 16x16")
    print("After D1 pooling:")
    print("D1: 128x128")
    print("D2: 128x128")
    print("D3: 64x64")
    print("D4: 32x32")
    print("D5: 16x16")

    timestep_features = {}

    for timestep_value in args.timesteps:
        print("\n" + "#" * 100)
        print(f"TIMESTEP = {timestep_value}")
        print("#" * 100)

        timestep = torch.tensor([timestep_value], dtype=torch.long, device=device)
        decoder_features = extract_decoder_features(model, image, timestep, betas)

        print_feature_info(f"Decoder features returned by UNet at t={timestep_value}", decoder_features)

        if len(decoder_features) != 15:
            raise RuntimeError(f"Expected 15 decoder ResNet features, but got {len(decoder_features)}")

        d1 = decoder_features[2]
        d2 = decoder_features[5]
        d3 = decoder_features[8]
        d4 = decoder_features[11]
        d5 = decoder_features[14]

        selected = [d1, d2, d3, d4, d5]
        timestep_features[timestep_value] = selected

        print_feature_info(f"SELECTED PAPER D1-D5 at t={timestep_value}", selected)

        timestep_dir = output_dir / f"t{timestep_value}"
        timestep_dir.mkdir(parents=True, exist_ok=True)

        for i, feature in enumerate(selected, 1):
            save_feature(feature, timestep_dir / f"D{i}_mean.png", f"t={timestep_value} D{i} mean")
            save_channel_grid(feature, timestep_dir / f"D{i}_channels.png", f"t={timestep_value} D{i} channels", num_channels=16)

    print("\n" + "=" * 100)
    print("MULTI-TIMESTEP CHANNEL CONCATENATION")
    print("=" * 100)

    fused_features = []

    for i in range(5):
        features = [timestep_features[t][i] for t in args.timesteps]
        fused = torch.cat(features, dim=1)
        fused_features.append(fused)
        print(f"F{i + 1}: {[tuple(x.shape) for x in features]} -> concat -> {tuple(fused.shape)}")
        save_feature(fused, output_dir / f"F{i + 1}_concat_mean.png", f"F{i + 1} concat mean")
        save_channel_grid(fused, output_dir / f"F{i + 1}_concat_channels.png", f"F{i + 1} concat channels", num_channels=16)

    print("\n" + "=" * 100)
    print("PAPER D_i CONV PROCESSING")
    print("=" * 100)

    d1, d2, d3, d4, d5 = fused_features

    d1_pooled = F.avg_pool2d(d1, kernel_size=2, stride=2)
    print(f"D1 pooling: {tuple(d1.shape)} -> {tuple(d1_pooled.shape)}")
    print(f"D2: {tuple(d2.shape)}")

    d12_raw = torch.cat([d1_pooled, d2], dim=1)
    print(f"D1+D2 concat: {tuple(d1_pooled.shape)} + {tuple(d2.shape)} -> {tuple(d12_raw.shape)}")

    paper_fusion = PaperDDPMFeatureFusion().to(device).eval()

    with torch.no_grad():
        d12, d3_out, d4_out, d5_out = paper_fusion(fused_features)

    processed = [d12, d3_out, d4_out, d5_out]

    print_feature_info("Paper processed DDPM features D1,2 / D3 / D4 / D5", processed)

    for i, feature in enumerate(processed, 1):
        name = "D1_2" if i == 1 else f"D{i + 1}"
        save_feature(feature, output_dir / f"{name}_processed_mean.png", f"{name} processed")
        save_channel_grid(feature, output_dir / f"{name}_processed_channels.png", f"{name} processed channels", num_channels=16)

    print("\n" + "=" * 100)
    print("FINAL SCALE CHECK")
    print("=" * 100)
    print(f"D1,2 = {tuple(d12.shape)}")
    print(f"D3   = {tuple(d3_out.shape)}")
    print(f"D4   = {tuple(d4_out.shape)}")
    print(f"D5   = {tuple(d5_out.shape)}")

    print("\nExpected matching with SegFormer-B5:")
    print("T1 = 128x128, 64 channels  <-> D1,2 = 128x128")
    print("T2 = 64x64,   128 channels <-> D3   = 64x64")
    print("T3 = 32x32,   320 channels <-> D4   = 32x32")
    print("T4 = 16x16,   512 channels <-> D5   = 16x16")

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print(f"Visualization output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
    