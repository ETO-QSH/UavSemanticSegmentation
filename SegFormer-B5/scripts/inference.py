import os
import torch
import argparse
import uav_dataset
import numpy as np
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.runner import load_checkpoint
from mmseg.apis import inference_model, init_model
from mmseg.models import build_segmentor
from mmseg.utils import register_all_modules


def tta_predict(model, img_path):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img).astype(np.float32)
    
    scales = [0.75, 1.0, 1.25]
    H, W = 1024, 1024
    batch = []
    for s in scales:
        h, w = int(H*s), int(W*s)
        scaled = np.array(Image.fromarray(arr.astype(np.uint8)).resize((w,h))).astype(np.float32)
        for flip in [False, True]:
            x = scaled.copy()
            if flip:
                x = np.fliplr(x)
            if h < H or w < W:
                pad_h = (H - h) // 2
                pad_w = (W - w) // 2
                x = np.pad(x, ((pad_h, H-h-pad_h), (pad_w, W-w-pad_w), (0,0)), mode='constant')
            batch.append(x)
            
    batch = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1,3,1,1)
    std  = torch.tensor([58.395, 57.12, 57.375]).view(1,3,1,1)
    batch = (batch - mean) / std
    batch = batch.cuda()
    with torch.no_grad():
        logits = model.encode_decode(batch, None)
        
    logits = logits.cpu()
    preds = []
    for i, (s, flip) in enumerate([(s, f) for s in scales for f in [False, True]]):
        logit = logits[i:i+1]
        if flip:
            logit = torch.flip(logit, dims=[3])
        h, w = int(H*s), int(W*s)
        if h < H or w < W:
            pad_h = (H - h) // 2
            pad_w = (W - w) // 2
            logit = logit[:, :, pad_h:pad_h+h, pad_w:pad_w+w]
        logit = F.interpolate(logit, size=(H,W), mode='bilinear', align_corners=False)
        preds.append(F.softmax(logit, dim=1))
    avg = torch.cat(preds).mean(dim=0, keepdim=True)
    return avg.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)


def sliding_window_predict(model, img_path, window=512, stride=384):
    """Sliding window inference with overlap averaging"""
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img).astype(np.float32)
    H, W = 1024, 1024
    
    # Generate all windows
    windows = []
    positions = []
    for y in range(0, H - window + 1, stride):
        for x in range(0, W - window + 1, stride):
            win = arr[y:y+window, x:x+window].copy()
            windows.append(win)
            positions.append((y, x))
    # Edge windows
    if (H - window) % stride != 0:
        for x in range(0, W - window + 1, stride):
            win = arr[H-window:H, x:x+window].copy()
            windows.append(win)
            positions.append((H-window, x))
    if (W - window) % stride != 0:
        for y in range(0, H - window + 1, stride):
            win = arr[y:y+window, W-window:W].copy()
            windows.append(win)
            positions.append((y, W-window))
    if (H - window) % stride != 0 and (W - window) % stride != 0:
        win = arr[H-window:H, W-window:W].copy()
        windows.append(win)
        positions.append((H-window, W-window))
    
    # Batch forward
    batch = torch.from_numpy(np.stack(windows)).permute(0, 3, 1, 2).float()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1,3,1,1)
    std  = torch.tensor([58.395, 57.12, 57.375]).view(1,3,1,1)
    batch = (batch - mean) / std
    batch = batch.cuda()
    with torch.no_grad():
        logits = model.encode_decode(batch, None)
    logits = logits.cpu()
    
    # Stitch with overlap averaging
    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    for i, (y, x) in enumerate(positions):
        prob = F.softmax(logits[i:i+1], dim=1)
        pred = prob.argmax(dim=1).squeeze(0).numpy().astype(np.float32)
        acc[y:y+window, x:x+window] += pred
        cnt[y:y+window, x:x+window] += 1
    return np.round(acc / cnt).astype(np.uint8)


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


def run_inference_single_scale(model, img_dir, output_dir):
    """单尺度推理"""
    test_images = sorted([f for f in os.listdir(img_dir) if f.endswith('.png')])
    os.makedirs(output_dir, exist_ok=True)

    for img_name in tqdm(test_images, desc="推理中"):
        img_path = os.path.join(img_dir, img_name)
        pred = tta_predict(model, img_path)
        Image.fromarray(pred).save(os.path.join(output_dir, img_name))

    print(f"  完成! 共处理 {len(test_images)} 张 → {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="SegFormer-B5 推理")
    parser.add_argument("--config", type=str, default="../configs/segformer_b5_uav.py")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型权重路径")
    parser.add_argument("--test-dir", type=str, required=True, help="测试图像目录")
    parser.add_argument("--output-dir", type=str, required=True, help="预测输出目录")
    parser.add_argument("--tta", action="store_true", help="启用 TTA (多尺度+翻转)")
    parser.add_argument("--validate", action="store_true", help="推理后校验格式")
    args = parser.parse_args()

    register_all_modules()

    print(f"=" * 60)
    print(f"  SegFormer-B5 推理")
    print(f"=" * 60)
    print(f"  配置文件: {args.config}")
    print(f"  权重文件: {args.checkpoint}")
    print(f"  测试目录: {args.test_dir}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  TTA: {args.tta}")

    model = init_model(args.config, args.checkpoint, device='cuda:0')

    if args.tta:
        print("  TTA 推理暂用单尺度模式 (TTA 完整实现需自定义 loop)")
        # TTA 框架需要更复杂的 MMSeg 配置, 这里先用单尺度
        run_inference_single_scale(model, args.test_dir, args.output_dir)
    else:
        run_inference_single_scale(model, args.test_dir, args.output_dir)

    if args.validate:
        validate_submission(args.output_dir, args.test_dir)


if __name__ == "__main__":
    main()
