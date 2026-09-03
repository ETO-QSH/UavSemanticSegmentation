import os
import sys
import torch
import importlib.util


def load_config(path):
    spec = importlib.util.spec_from_file_location("ddpm_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def build_unet(cfg):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)

    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from ddpm_sf5_train import UNet

    print("[Model] Import UNet from ddpm_sf5_train.py")

    model = UNet(
        in_channel=cfg["in_channel"],
        out_channel=cfg["out_channel"],
        inner_channel=cfg["inner_channel"],
        channel_mults=cfg["channel_mults"],
        attn_res=cfg["attn_res"],
        res_blocks=cfg["res_blocks"],
        dropout=cfg["dropout"],
        image_size=cfg["image_size"]
    )

    return model


def print_children(model):
    print("\n")
    print("=" * 100)
    print("LEVEL-1 MODULES")
    print("=" * 100)

    total = 0

    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name:<40}", f"{params/1e6:>12.3f} M")
        total += params


    print("-" * 100)
    print(f"{'TOTAL':<40}", f"{total/1e6:>12.3f} M")


def print_leaf_modules(model):
    print("\n")
    print("=" * 100)
    print("LEAF MODULES")
    print("=" * 100)

    total = 0

    for name, module in model.named_modules():
        children = list(module.children())
        if len(children) == 0:
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                print(f"{name:<80}", f"{params/1e6:>10.3f} M")
                total += params

    print("-" * 100)
    print(f"Total leaf params: {total/1e6:.3f} M")


def print_parameter_groups(model):
    print("\n")
    print("=" * 100)
    print("PARAMETER GROUPS")
    print("=" * 100)

    groups = {}

    for name, param in model.named_parameters():
        prefix = name.split('.')[0]
        groups.setdefault(prefix, 0)
        groups[prefix] += param.numel()

    for k, v in groups.items():
        print(f"{k:<40}", f"{v/1e6:>12.3f} M")


def main():
    config_path = "DDPM-SegFormer/ddpm/ddpm_adapt_config.py"
    cfg = load_config(config_path)

    print("="*100)
    print("BUILD DDPM UNET")
    print("="*100)

    model = build_unet(cfg.unet)
    total = sum(p.numel() for p in model.parameters())

    print("\n")
    print("="*100)
    print(f"TOTAL PARAMETERS: {total/1e6:.3f} M")
    print("="*100)

    print_children(model)
    print_parameter_groups(model)
    print_leaf_modules(model)

    print("\n")
    print("="*100)
    print("DONE")
    print("="*100)


if __name__ == "__main__":
    main()
