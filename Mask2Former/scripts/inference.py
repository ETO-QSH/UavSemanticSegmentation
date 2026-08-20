import os
import torch
import argparse
import numpy as np
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from mmseg.apis import init_model
from mmseg.utils import register_all_modules


SCALES = [0.75, 1.0, 1.25]
WINDOW, STRIDE = 512, 384

D4_TRANSFORMS = [
    ("identity", lambda x: x, lambda t: t),
    ("hflip", lambda x: np.fliplr(x), lambda t: torch.flip(t, dims=[3])),
    ("vflip", lambda x: np.flipud(x), lambda t: torch.flip(t, dims=[2])),
    ("rot90", lambda x: np.rot90(x, k=1, axes=(0, 1)),  lambda t: torch.rot90(t, k=3, dims=[2, 3])),
    ("rot180", lambda x: np.rot90(x, k=2, axes=(0, 1)), lambda t: torch.rot90(t, k=2, dims=[2, 3])),
    ("rot270", lambda x: np.rot90(x, k=3, axes=(0, 1)), lambda t: torch.rot90(t, k=1, dims=[2, 3])),
    ("transpose", lambda x: x.transpose(1, 0, 2), lambda t: t.transpose(2, 3)),
    ("anti_transpose", lambda x: np.rot90(x.transpose(1, 0, 2), k=2, axes=(0, 1)), lambda t: torch.rot90(t.transpose(2, 3), k=2, dims=[2, 3])),
]

def _tta_predict_prob_from_array(model, arr):
    H, W = arr.shape[:2]
    preds = []

    for s in SCALES:
        h, w = int(H * s), int(W * s)
        scaled = np.array(Image.fromarray(arr.astype(np.uint8)).resize((w, h))).astype(np.float32)

        batch_imgs = []
        transforms_meta = []

        for name, np_tf, torch_tf in D4_TRANSFORMS:
            x = np_tf(scaled)
            batch_imgs.append(x)
            transforms_meta.append(torch_tf)

        batch = torch.from_numpy(np.stack(batch_imgs)).permute(0, 3, 1, 2).float()
        mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        batch = (batch - mean) / std
        batch = batch.cuda()

        with torch.no_grad():
            logits = model.encode_decode(batch, None)
        logits = logits.cpu()

        for i, torch_tf in enumerate(transforms_meta):
            logit = logits[i:i + 1]
            logit = torch_tf(logit)
            if logit.shape[2] != H or logit.shape[3] != W:
                logit = F.interpolate(logit, size=(H, W), mode='bilinear', align_corners=False)
            preds.append(F.softmax(logit, dim=1))

    avg = torch.cat(preds).mean(dim=0, keepdim=True)
    return avg.squeeze(0).numpy()


def slide_with_tta(model, img_path, num_classes):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img).astype(np.float32)
    H, W = arr.shape[:2]

    patches = []
    positions = []
    for y in range(0, H - WINDOW + 1, STRIDE):
        for x in range(0, W - WINDOW + 1, STRIDE):
            patches.append(arr[y:y + WINDOW, x:x + WINDOW].copy())
            positions.append((y, x))
    if (H - WINDOW) % STRIDE != 0:
        for x in range(0, W - WINDOW + 1, STRIDE):
            patches.append(arr[H - WINDOW:H, x:x + WINDOW].copy())
            positions.append((H - WINDOW, x))
    if (W - WINDOW) % STRIDE != 0:
        for y in range(0, H - WINDOW + 1, STRIDE):
            patches.append(arr[y:y + WINDOW, W - WINDOW:W].copy())
            positions.append((y, W - WINDOW))
    if (H - WINDOW) % STRIDE != 0 and (W - WINDOW) % STRIDE != 0:
        patches.append(arr[H - WINDOW:H, W - WINDOW:W].copy())
        positions.append((H - WINDOW, W - WINDOW))

    acc = np.zeros((num_classes, H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)

    for patch, (y, x) in zip(patches, positions):
        prob = _tta_predict_prob_from_array(model, patch)
        acc[:, y:y + WINDOW, x:x + WINDOW] += prob
        cnt[y:y + WINDOW, x:x + WINDOW] += 1

    avg_prob = acc / cnt
    return avg_prob.argmax(axis=0).astype(np.uint8)


def validate_submission(result_dir, test_dir):
    print(f"\n{'='*60}")
    print(f"  提交格式校验")
    print(f"{'='*60}")

    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    errors = []

    for img_name in tqdm(test_images, desc="校验中"):
        pred_path = os.path.join(result_dir, img_name)

        if not os.path.exists(pred_path):
            errors.append(f"缺失: {img_name}")
            continue

        pred = Image.open(pred_path)
        if pred.mode != 'L':
            pred_arr = np.array(pred)
            if len(pred_arr.shape) == 3:
                errors.append(f"非单通道 (shape={pred_arr.shape}): {img_name}")
                continue

        if pred.size != (1024, 1024):
            errors.append(f"尺寸错误 ({pred.size}): {img_name}")
            continue

        pred_arr = np.array(pred)
        if pred_arr.min() < 0 or pred_arr.max() > 8:
            errors.append(f"像素值越界 [{pred_arr.min()}, {pred_arr.max()}]: {img_name}")

    if errors:
        print(f"\n  ERROR: 发现 {len(errors)} 个问题!")
        for e in errors[:20]:
            print(f"    - {e}")
        if len(errors) > 20:
            print(f"    ... 还有 {len(errors)-20} 个")
    else:
        print(f"\n  PASS: 全部 {len(test_images)} 张预测图格式正确!")

    return len(errors) == 0


def main():
    parser = argparse.ArgumentParser(description="Mask2Former 推理（全策略默认开启）")
    parser.add_argument("--config", type=str, default="../configs/mask2former_swin_l_uav.py")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径")
    parser.add_argument("--test-dir", type=str, required=True, help="测试图像目录")
    parser.add_argument("--output-dir", type=str, required=True, help="预测输出目录")

    args = parser.parse_args()

    register_all_modules()

    print(f"{'='*60}")
    print(f"  Mask2Former 推理")
    print(f"{'='*60}")
    print(f"  配置文件: {args.config}")
    print(f"  权重文件: {args.checkpoint}")
    print(f"  测试目录: {args.test_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  策略: 滑动窗口({WINDOW}x{WINDOW}/{STRIDE}) + 多尺度TTA({SCALES}) + 水平翻转")

    model = init_model(args.config, args.checkpoint, device='cuda:0')
    num_classes = model.decode_head.num_classes

    test_images = sorted([f for f in os.listdir(args.test_dir) if f.endswith('.png')])
    os.makedirs(args.output_dir, exist_ok=True)

    for img_name in tqdm(test_images, desc="推理中"):
        img_path = os.path.join(args.test_dir, img_name)
        pred = slide_with_tta(model, img_path, num_classes)
        Image.fromarray(pred).save(os.path.join(args.output_dir, img_name))

    print(f"  完成! 共处理 {len(test_images)} 张 → {args.output_dir}")

    validate_submission(args.output_dir, args.test_dir)


if __name__ == "__main__":
    main()
    