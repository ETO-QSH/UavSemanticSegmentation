import os
import torch
import numpy as np
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from mmseg.apis import init_model
from mmseg.utils import register_all_modules


SCALES = [0.75, 1.0, 1.25]
WINDOW, STRIDE = 512, 384
BATCH_SIZE = 24

D4_TRANSFORMS = [
    ("identity",       lambda x: x,                                              lambda x: x),
    ("hflip",          lambda x: torch.flip(x, dims=[3]),                        lambda x: torch.flip(x, dims=[3])),
    ("vflip",          lambda x: torch.flip(x, dims=[2]),                        lambda x: torch.flip(x, dims=[2])),
    ("rot90",          lambda x: torch.rot90(x, k=1, dims=[2,3]),                lambda x: torch.rot90(x, k=3, dims=[2,3])),
    ("rot180",         lambda x: torch.rot90(x, k=2, dims=[2,3]),                lambda x: torch.rot90(x, k=2, dims=[2,3])),
    ("rot270",         lambda x: torch.rot90(x, k=3, dims=[2,3]),                lambda x: torch.rot90(x, k=1, dims=[2,3])),
    ("transpose",      lambda x: x.transpose(2, 3),                              lambda x: x.transpose(2, 3)),
    ("anti_transpose", lambda x: torch.rot90(x.transpose(2,3), k=2, dims=[2,3]), lambda x: torch.rot90(x, k=2, dims=[2,3]).transpose(2,3)),
]


def load_model(config, checkpoint, device='cuda:0', use_ema=False):
    register_all_modules()

    if not use_ema:
        return init_model(config, checkpoint, device=device)

    ckpt = torch.load(checkpoint, map_location='cpu')
    
    if 'ema_state_dict' not in ckpt:
        print(f"  [INFO] EMA not found in {checkpoint}, using original weights")
        return init_model(config, checkpoint, device=device)

    print(f"  [INFO] Loading EMA weights: {checkpoint}")
    model = init_model(config, None, device=device)
    ema_state = {
        k.replace('module.', ''): v
        for k, v in ckpt['ema_state_dict'].items()
        if k != 'steps'
    }

    missing, unexpected = model.load_state_dict(ema_state, strict=False)
    if missing:
        print(f"    Missing keys: {len(missing)}")
    if unexpected:
        print(f"    Unexpected keys: {len(unexpected)}")

    model.eval()
    return model


def _forward_and_accumulate(model, views, inv_tfs, p_idxs, positions, mean, std, acc, cnt, WINDOW):
    if not views:
        return

    batch = torch.cat(views, dim=0)
    batch = (batch - mean) / std

    batch_img_metas = [
        {
            'img_shape': (batch.shape[2], batch.shape[3], 3),
            'ori_shape': (WINDOW, WINDOW, 3),
            'pad_shape': (batch.shape[2], batch.shape[3], 3),
            'scale_factor': (1.0, 1.0),
            'flip': False,
            'flip_direction': None,
        } for _ in range(len(batch))
    ]

    with torch.no_grad():
        logits = model.encode_decode(batch, batch_img_metas)

    for i in range(len(views)):
        logit = logits[i:i + 1]
        logit = inv_tfs[i](logit)
        logit = F.interpolate(logit, size=(WINDOW, WINDOW), mode='bilinear', align_corners=False)
        prob = F.softmax(logit, dim=1).squeeze(0)

        y, x = positions[p_idxs[i]]
        acc[:, y:y + WINDOW, x:x + WINDOW] += prob
        cnt[y:y + WINDOW, x:x + WINDOW] += 1


def predict_image(model, img_path, num_classes, conf=None):
    img = Image.open(img_path).convert('RGB')
    arr = np.array(img).astype(np.float32)
    H, W = arr.shape[:2]
    device = next(model.parameters()).device

    patches = []
    positions = []
    for y in range(0, H - WINDOW + 1, STRIDE):
        for x in range(0, W - WINDOW + 1, STRIDE):
            patches.append(arr[y:y + WINDOW, x:x + WINDOW])
            positions.append((y, x))
    if (H - WINDOW) % STRIDE != 0:
        for x in range(0, W - WINDOW + 1, STRIDE):
            patches.append(arr[H - WINDOW:H, x:x + WINDOW])
            positions.append((H - WINDOW, x))
    if (W - WINDOW) % STRIDE != 0:
        for y in range(0, H - WINDOW + 1, STRIDE):
            patches.append(arr[y:y + WINDOW, W - WINDOW:W])
            positions.append((y, W - WINDOW))
    if (H - WINDOW) % STRIDE != 0 and (W - WINDOW) % STRIDE != 0:
        patches.append(arr[H - WINDOW:H, W - WINDOW:W])
        positions.append((H - WINDOW, W - WINDOW))

    n_patches = len(patches)
    patch_batch = torch.from_numpy(np.stack(patches, axis=0)).permute(0, 3, 1, 2).float().to(device)
    acc = torch.zeros((num_classes, H, W), dtype=torch.float32, device=device)
    cnt = torch.zeros((H, W), dtype=torch.float32, device=device)

    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device=device).view(1, 3, 1, 1)

    for s in SCALES:
        ph, pw = int(WINDOW * s), int(WINDOW * s)
        scaled = F.interpolate(patch_batch, size=(ph, pw), mode='bilinear', align_corners=False)

        views = []
        inv_tfs = []
        p_idxs = []

        for p_idx in range(n_patches):
            patch_img = scaled[p_idx:p_idx + 1]
            for name, img_tf, logit_inv in D4_TRANSFORMS:
                x = img_tf(patch_img)
                if x.shape[2] < WINDOW or x.shape[3] < WINDOW:
                    pad_h = (WINDOW - x.shape[2]) // 2
                    pad_w = (WINDOW - x.shape[3]) // 2
                    x = F.pad(x, (pad_w, WINDOW - x.shape[3] - pad_w, pad_h, WINDOW - x.shape[2] - pad_h))
                views.append(x)
                inv_tfs.append(logit_inv)
                p_idxs.append(p_idx)

                if len(views) == BATCH_SIZE:
                    _forward_and_accumulate(model, views, inv_tfs, p_idxs, positions, mean, std, acc, cnt, WINDOW)
                    views.clear()
                    inv_tfs.clear()
                    p_idxs.clear()

        if views:
            _forward_and_accumulate(model, views, inv_tfs, p_idxs, positions, mean, std, acc, cnt, WINDOW)
            views.clear()
            inv_tfs.clear()
            p_idxs.clear()

    prob = acc / cnt
    pred = prob.argmax(dim=0).cpu().numpy().astype(np.uint8)
    confidence = prob.max(dim=0).values.cpu().numpy()

    if conf:
        pred[confidence < conf] = 0

    mean_conf = float(confidence.mean())
    return pred, mean_conf


def validate_submission(result_dir, test_dir):
    print(f"\n{'='*60}")
    print(f"  提交格式校验")
    print(f"{'='*60}")

    pred_images = sorted([f for f in os.listdir(result_dir) if f.endswith('.png')])
    errors = []

    for img_name in tqdm(pred_images, desc="校验中"):
        pred_path = os.path.join(result_dir, img_name)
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
        print(f"\n  PASS: 全部 {len(pred_images)} 张预测图格式正确!")

    return len(errors) == 0
