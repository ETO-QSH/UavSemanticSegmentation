import torch
from pathlib import Path
from PIL import Image

import mmcv
mmcv.__version__ = '2.0.0'

from mmseg.models import build_backbone
from mmengine.config import Config


def main():
    config_path = "DDPM-SegFormer/ddpm_sf5_config.py"
    image_path = "dataset/examples/images/0000.png"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Config.fromfile(config_path)
    backbone = build_backbone(cfg.model.backbone).to(device).eval()

    print("=" * 100)
    print("SEGFORMER-B5 REAL FEATURE SCALE CHECK")
    print("=" * 100)
    print(f"Device: {device}")

    image = Image.open(image_path).convert("RGB").resize((1024, 1024))
    image = torch.tensor(__import__("numpy").array(image), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    image = ((image - mean) / std).to(device)

    print(f"Input: {tuple(image.shape)}")
    print("\n" + "=" * 100)
    print("BACKBONE INTERNAL STRUCTURE")
    print("=" * 100)

    for name, module in backbone.named_children():
        print(f"{name}: {module.__class__.__name__}")

    print("\n" + "=" * 100)
    print("FORWARD OUTPUT")
    print("=" * 100)

    with torch.inference_mode():
        features = backbone(image)

    for i, feature in enumerate(features):
        print(f"T{i + 1}: {tuple(feature.shape)}")

    del features
    del image
    torch.cuda.empty_cache()

    print("\n" + "=" * 100)
    print("EXPECTED MiT-B5 SCALE")
    print("=" * 100)
    print("T1 = [1, 64, 256, 256]")
    print("T2 = [1, 128, 128, 128]")
    print("T3 = [1, 320, 64, 64]")
    print("T4 = [1, 512, 32, 32]")
    print("=" * 100)


if __name__ == "__main__":
    main()