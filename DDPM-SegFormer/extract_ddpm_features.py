import os
import sys
import json
import argparse
from collections import OrderedDict

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =============================================================================
# PATH
# =============================================================================

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT)
DDPM_ROOT = os.path.join(ROOT, "ddpm")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if DDPM_ROOT not in sys.path:
    sys.path.insert(0, DDPM_ROOT)


# =============================================================================
# DDPM-CD SR3 UNET
# =============================================================================

from model.sr3_modules.unet import UNet


# =============================================================================
# CONFIG
# =============================================================================

JSON_PATH = os.path.join(ROOT, "domain_labels.json")

CKPT_PATH = "/root/autodl-tmp/UavSemanticSegmentation/pretrain/ddpm_pretrained.pth"

OUTPUT_ROOT = os.path.join(ROOT, "ddpm_features")

IMAGE_SIZE = 1024

# 与 sf5_loveda_config.py 的 SegDataPreProcessor 完全一致
MEAN = torch.tensor(
    [123.675, 116.28, 103.53],
    dtype=torch.float32
).view(3, 1, 1)

STD = torch.tensor(
    [58.395, 57.12, 57.375],
    dtype=torch.float32
).view(3, 1, 1)

# domain_labels.json 中：
# domain=1 -> LoveDA
DOMAIN_FILTER = 1
SPLIT = "test"

# DDPM-SR3 配置
IN_CHANNEL = 3
OUT_CHANNEL = 3
INNER_CHANNEL = 128
CHANNEL_MULTS = [1, 2, 4, 8, 8]
ATTN_RES = [16]
RES_BLOCKS = 2
DROPOUT = 0.2
DDPM_IMAGE_SIZE = 256


# =============================================================================
# PRINT
# =============================================================================

def title(text):
    print("\n" + "=" * 100)
    print(text)
    print("=" * 100)


def sub_title(text):
    print("\n" + "-" * 100)
    print(text)
    print("-" * 100)


# =============================================================================
# DATASET
# =============================================================================

class LoveDADDPMDataset(Dataset):

    def __init__(
        self,
        json_path,
        split="test",
        domain_filter=1,
        image_size=1024,
        max_samples=None,
    ):
        self.json_path = json_path
        self.split = split
        self.domain_filter = domain_filter
        self.image_size = image_size

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.samples = []

        for s in data.get("samples", []):

            if s.get("split") != split:
                continue

            if domain_filter is not None and s.get("domain") != domain_filter:
                continue

            self.samples.append(
                {
                    "img_path": s["img_path"],
                    "mask_path": s.get("mask_path"),
                    "domain": s.get("domain"),
                    "domain_name": s.get("domain_name"),
                }
            )

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        print(
            f"[LoveDADDPMDataset] "
            f"split='{split}' "
            f"domain='{domain_filter}' "
            f"| {len(self.samples)} samples"
        )

    def __len__(self):
        return len(self.samples)

    def _resolve_path(self, path):

        if os.path.isabs(path):
            return path

        # 与 SF5 中 data_root='.' 的逻辑一致：
        # JSON 中的路径直接相对于当前项目根目录解析。
        candidates = [
            os.path.join(PROJECT_ROOT, path),
            os.path.join(os.getcwd(), path),
            path,
        ]

        for p in candidates:
            if os.path.isfile(p):
                return os.path.abspath(p)

        return os.path.abspath(
            os.path.join(PROJECT_ROOT, path)
        )

    def __getitem__(self, idx):

        sample = self.samples[idx]

        img_path = self._resolve_path(sample["img_path"])

        if not os.path.isfile(img_path):
            raise FileNotFoundError(
                f"Image not found:\n"
                f"  JSON path : {sample['img_path']}\n"
                f"  resolved  : {img_path}"
            )

        # ---------------------------------------------------------------------
        # Load
        # ---------------------------------------------------------------------

        img = Image.open(img_path).convert("RGB")

        ori_w, ori_h = img.size

        # ---------------------------------------------------------------------
        # 与 SF5 val_pipeline 的 Resize 保持一致：
        #
        # Resize(scale=(1024,1024), keep_ratio=False)
        # ---------------------------------------------------------------------

        img = img.resize(
            (self.image_size, self.image_size),
            Image.BILINEAR
        )

        img = np.asarray(img, dtype=np.float32)

        # HWC -> CHW
        img = torch.from_numpy(
            img.transpose(2, 0, 1)
        )

        # ---------------------------------------------------------------------
        # 与 SF5 SegDataPreProcessor 完全一致
        # bgr_to_rgb=True
        #
        # 这里 PIL 已经是 RGB，所以无需再次交换。
        # ---------------------------------------------------------------------

        img = (img - MEAN) / STD

        return {
            "image": img,
            "img_path": img_path,
            "relative_path": sample["img_path"],
            "mask_path": sample["mask_path"],
            "domain": sample["domain"],
            "domain_name": sample["domain_name"],
            "ori_shape": (ori_h, ori_w),
        }


# =============================================================================
# CHECKPOINT
# =============================================================================

def load_checkpoint(path):

    title("1. LOAD DDPM CHECKPOINT")

    print("Checkpoint:", path)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}"
        )

    ckpt = torch.load(
        path,
        map_location="cpu"
    )

    print("Type:", type(ckpt))

    if isinstance(ckpt, dict):
        print(
            "Top-level keys:",
            list(ckpt.keys())[:20]
        )

    if isinstance(ckpt, OrderedDict):
        state = ckpt

    elif isinstance(ckpt, dict):

        if "state_dict" in ckpt:
            state = ckpt["state_dict"]

        elif "model" in ckpt:
            state = ckpt["model"]

        elif "denoise_fn" in ckpt:
            state = ckpt["denoise_fn"]

        else:
            state = ckpt

    else:
        raise TypeError(
            f"Unsupported checkpoint type: {type(ckpt)}"
        )

    print("State dict keys:", len(state))

    return state


# =============================================================================
# BUILD SR3
# =============================================================================

def build_unet():

    title("2. BUILD SR3 UNET")

    print("Configuration:")
    print("  in_channel      =", IN_CHANNEL)
    print("  out_channel     =", OUT_CHANNEL)
    print("  inner_channel   =", INNER_CHANNEL)
    print("  channel_mults   =", CHANNEL_MULTS)
    print("  attn_res        =", ATTN_RES)
    print("  res_blocks      =", RES_BLOCKS)
    print("  dropout         =", DROPOUT)
    print("  image_size      =", DDPM_IMAGE_SIZE)

    model = UNet(
        in_channel=IN_CHANNEL,
        out_channel=OUT_CHANNEL,
        inner_channel=INNER_CHANNEL,
        channel_mults=CHANNEL_MULTS,
        attn_res=ATTN_RES,
        res_blocks=RES_BLOCKS,
        dropout=DROPOUT,
        image_size=DDPM_IMAGE_SIZE,
    )

    print(
        "Local parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    return model


# =============================================================================
# LOAD UNET WEIGHTS
# =============================================================================

def load_unet_weights(model, state):

    title("3. LOAD SR3 UNET WEIGHTS")

    unet_state = OrderedDict()

    for k, v in state.items():

        if k.startswith("denoise_fn."):
            new_k = k[len("denoise_fn."):]
            unet_state[new_k] = v

    model_state = model.state_dict()

    print("Checkpoint UNet keys:", len(unet_state))
    print("Local UNet keys     :", len(model_state))

    if set(unet_state.keys()) != set(model_state.keys()):

        missing = sorted(
            set(model_state.keys()) -
            set(unet_state.keys())
        )

        unexpected = sorted(
            set(unet_state.keys()) -
            set(model_state.keys())
        )

        print("\nMissing:", len(missing))
        print("\nUnexpected:", len(unexpected))

        if missing:
            print("\nFirst missing keys:")
            for k in missing[:20]:
                print(" ", k)

        if unexpected:
            print("\nFirst unexpected keys:")
            for k in unexpected[:20]:
                print(" ", k)

        raise RuntimeError(
            "DDPM SR3 UNet key structure does not match."
        )

    shape_mismatch = []

    for k in model_state:

        if tuple(model_state[k].shape) != tuple(unet_state[k].shape):

            shape_mismatch.append(
                (
                    k,
                    tuple(unet_state[k].shape),
                    tuple(model_state[k].shape)
                )
            )

    if shape_mismatch:

        print("\nShape mismatch:", len(shape_mismatch))

        for k, ckpt_shape, model_shape in shape_mismatch[:20]:
            print(
                f"  {k}: "
                f"checkpoint={ckpt_shape}, "
                f"model={model_shape}"
            )

        raise RuntimeError(
            "DDPM SR3 UNet shape mismatch."
        )

    result = model.load_state_dict(
        unet_state,
        strict=True
    )

    print("\nstrict=True:", result)
    print("SR3 UNet weight loading: PASS")


# =============================================================================
# FEATURE EXTRACTOR
# =============================================================================

class SR3FeatureExtractor:

    """
    不修改 DDPM-CD 原始 UNet。

    通过 forward hook 获取：

        downs:
            0
            1
            ...
            13

        mid:
            0
            1

        ups:
            0
            ...
            18

    这里重点保存真正有代表性的多尺度特征。

    对 1024 输入，理论上：
        1024
        512
        256
        128
        64

    最深层为 16x16。
    """

    def __init__(self, model):

        self.model = model

        self.features = OrderedDict()
        self.handles = []

        # ---------------------------------------------------------------------
        # downsample stage 的输出
        # ---------------------------------------------------------------------

        down_indices = [
            1,
            3,
            5,
            7,
            9,
            11,
            13,
        ]

        for idx in down_indices:

            module = model.downs[idx]

            handle = module.register_forward_hook(
                self._make_hook(f"down_{idx}")
            )

            self.handles.append(handle)

        # ---------------------------------------------------------------------
        # mid
        # ---------------------------------------------------------------------

        for idx, module in enumerate(model.mid):

            handle = module.register_forward_hook(
                self._make_hook(f"mid_{idx}")
            )

            self.handles.append(handle)

        # ---------------------------------------------------------------------
        # up
        # ---------------------------------------------------------------------

        up_indices = [
            0,
            3,
            7,
            11,
            15,
            18,
        ]

        for idx in up_indices:

            module = model.ups[idx]

            handle = module.register_forward_hook(
                self._make_hook(f"up_{idx}")
            )

            self.handles.append(handle)

    def _make_hook(self, name):

        def hook(module, inputs, output):

            if isinstance(output, torch.Tensor):
                self.features[name] = output.detach()

            elif isinstance(output, (tuple, list)):

                for item in output:

                    if isinstance(item, torch.Tensor):
                        self.features[name] = item.detach()
                        break

        return hook

    @torch.no_grad()
    def forward(self, x, timestep):

        self.features.clear()

        b = x.shape[0]

        t = torch.full(
            (b,),
            int(timestep),
            dtype=torch.long,
            device=x.device
        )

        output = self.model(
            x,
            t
        )

        return output, OrderedDict(self.features)

    def close(self):

        for handle in self.handles:
            handle.remove()

        self.handles = []


# =============================================================================
# FEATURE SUMMARY
# =============================================================================

def print_feature_summary(features):

    print("\nFeature structure:")

    for name, feat in features.items():

        print(
            f"  {name:<15} "
            f"shape={tuple(feat.shape)} "
            f"dtype={feat.dtype}"
        )


# =============================================================================
# SAVE
# =============================================================================

def save_features(
    features,
    output_path,
    image_path,
    relative_path,
    timestep,
    ori_shape,
):

    payload = {
        "features": {
            k: v.cpu()
            for k, v in features.items()
        },
        "image_path": image_path,
        "relative_path": relative_path,
        "timestep": int(timestep),
        "ori_shape": tuple(ori_shape),
        "input_size": IMAGE_SIZE,
        "ddpm_config": {
            "in_channel": IN_CHANNEL,
            "out_channel": OUT_CHANNEL,
            "inner_channel": INNER_CHANNEL,
            "channel_mults": CHANNEL_MULTS,
            "attn_res": ATTN_RES,
            "res_blocks": RES_BLOCKS,
            "dropout": DROPOUT,
        },
    }

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    torch.save(
        payload,
        output_path
    )


# =============================================================================
# OUTPUT NAME
# =============================================================================

def make_output_path(
    output_root,
    relative_path,
    timestep,
):

    rel = relative_path

    # 防止 Windows 路径
    rel = rel.replace("\\", "/")

    stem = os.path.splitext(rel)[0]

    return os.path.join(
        output_root,
        f"t{timestep}",
        stem + ".pt"
    )


# =============================================================================
# MAIN EXTRACTION
# =============================================================================

def extract(
    args,
    model,
    dataset,
):

    title("4. EXTRACT DDPM FEATURES")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Input size:", IMAGE_SIZE)
    print("Timestep:", args.timestep)
    print("Output:", args.output)

    model = model.to(device)
    model.eval()

    extractor = SR3FeatureExtractor(model)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    total = len(dataset)

    print("Total samples:", total)

    first_batch = True

    for batch in tqdm(
        loader,
        desc="Extracting",
        total=len(loader)
    ):

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        for timestep in args.timestep:

            output, features = extractor.forward(
                images,
                timestep
            )

            if first_batch:

                print("\n" + "-" * 100)
                print("FIRST BATCH CHECK")
                print("-" * 100)

                print("Input:", tuple(images.shape))
                print("Output:", tuple(output.shape))

                print_feature_summary(features)

                first_batch = False

            batch_size = images.shape[0]

            for i in range(batch_size):

                relative_path = batch["relative_path"][i]

                image_path = batch["img_path"][i]

                ori_shape = batch["ori_shape"]

                if isinstance(ori_shape, (list, tuple)):

                    if len(ori_shape) == 2:
                        sample_ori_shape = (
                            int(ori_shape[0][i]),
                            int(ori_shape[1][i]),
                        )
                    else:
                        sample_ori_shape = ori_shape[i]

                else:
                    sample_ori_shape = ori_shape

                sample_features = OrderedDict()

                for name, feat in features.items():

                    sample_features[name] = (
                        feat[i:i + 1].cpu()
                    )

                output_path = make_output_path(
                    args.output,
                    relative_path,
                    timestep
                )

                save_features(
                    sample_features,
                    output_path,
                    image_path,
                    relative_path,
                    timestep,
                    sample_ori_shape,
                )

    extractor.close()

    title("5. EXTRACTION FINISHED")

    print("Output directory:")
    print(" ", args.output)


# =============================================================================
# VERIFY SAVED FEATURES
# =============================================================================

def verify_one_file(output_root, timestep):

    title("6. VERIFY SAVED FEATURE")

    root = os.path.join(
        output_root,
        f"t{timestep}"
    )

    if not os.path.isdir(root):

        print("No output directory:")
        print(root)

        return

    pt_files = []

    for dirpath, _, filenames in os.walk(root):

        for filename in filenames:

            if filename.endswith(".pt"):

                pt_files.append(
                    os.path.join(dirpath, filename)
                )

    if not pt_files:

        print("No .pt feature files found.")

        return

    path = pt_files[0]

    print("Checking:")
    print(path)

    data = torch.load(
        path,
        map_location="cpu"
    )

    print("\nKeys:")

    for k in data.keys():

        if k == "features":

            print("  features:")

            for name, feat in data["features"].items():

                print(
                    f"    {name:<15}",
                    tuple(feat.shape),
                    feat.dtype
                )

        else:

            print(
                f"  {k}:",
                data[k]
            )

    print("\nVERIFY: PASS")


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Extract DDPM/SR3 features for LoveDA"
    )

    parser.add_argument(
        "--json-path",
        type=str,
        default=JSON_PATH
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=CKPT_PATH
    )

    parser.add_argument(
        "--output",
        type=str,
        default=OUTPUT_ROOT
    )

    parser.add_argument(
        "--split",
        type=str,
        default=SPLIT
    )

    parser.add_argument(
        "--domain",
        type=int,
        default=DOMAIN_FILTER
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2
    )

    parser.add_argument(
        "--timestep",
        type=int,
        nargs="+",
        default=[0]
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None
    )

    return parser.parse_args()


# =============================================================================
# MAIN
# =============================================================================

def main():

    args = parse_args()

    title("DDPM-SegFormer FEATURE EXTRACTION")

    print("Project root :", PROJECT_ROOT)
    print("JSON         :", args.json_path)
    print("Checkpoint   :", args.checkpoint)
    print("Output       :", args.output)
    print("Split        :", args.split)
    print("Domain       :", args.domain)
    print("Image size   :", IMAGE_SIZE)
    print("Timesteps    :", args.timestep)

    # -------------------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------------------

    dataset = LoveDADDPMDataset(
        json_path=args.json_path,
        split=args.split,
        domain_filter=args.domain,
        image_size=IMAGE_SIZE,
        max_samples=args.max_samples,
    )

    if len(dataset) == 0:

        raise RuntimeError(
            "No samples found. "
            "Please check domain_labels.json / split / domain."
        )

    # -------------------------------------------------------------------------
    # Checkpoint
    # -------------------------------------------------------------------------

    state = load_checkpoint(
        args.checkpoint
    )

    # -------------------------------------------------------------------------
    # Build
    # -------------------------------------------------------------------------

    model = build_unet()

    # -------------------------------------------------------------------------
    # Strict load
    # -------------------------------------------------------------------------

    load_unet_weights(
        model,
        state
    )

    # -------------------------------------------------------------------------
    # Extract
    # -------------------------------------------------------------------------

    extract(
        args,
        model,
        dataset
    )

    # -------------------------------------------------------------------------
    # Verify
    # -------------------------------------------------------------------------

    verify_one_file(
        args.output,
        args.timestep[0]
    )


if __name__ == "__main__":
    main()
