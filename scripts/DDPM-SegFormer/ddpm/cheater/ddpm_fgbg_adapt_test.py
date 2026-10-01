import os
import sys
import argparse
import math
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'

from PIL import Image
from tqdm import tqdm

sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet


LOVE_DA_IMAGES = [
    r'resource/dataset/LoveDA/Train/Rural/images_png',
    r'resource/dataset/LoveDA/Train/Urban/images_png',
    r'resource/dataset/LoveDA/Val/Rural/images_png',
    r'resource/dataset/LoveDA/Val/Urban/images_png',
]

LOVE_DA_MASKS = [
    r'resource/dataset/LoveDA/Train/Rural/masks_png',
    r'resource/dataset/LoveDA/Train/Urban/masks_png',
    r'resource/dataset/LoveDA/Val/Rural/masks_png',
    r'resource/dataset/LoveDA/Val/Urban/masks_png',
]


class FGBGDDPMModel(nn.Module):
    def __init__(self, in_channel=3, out_channel=3, inner_channel=128, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.0, with_noise_level_emb=True, image_size=256):
        super().__init__()
        self.unet = UNet(in_channel=in_channel, out_channel=out_channel, inner_channel=inner_channel, norm_groups=norm_groups, channel_mults=channel_mults, attn_res=attn_res, res_blocks=res_blocks, dropout=dropout, with_noise_level_emb=with_noise_level_emb, image_size=image_size)
        self.fg_head = nn.Conv2d(inner_channel, 1, 1)
        self.train_timesteps = (50, 100)
        self.num_timesteps = 2000

        timesteps = torch.arange(self.num_timesteps + 1, dtype=torch.float64) / self.num_timesteps + 8e-3
        alphas = timesteps / (1 + 8e-3) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])
        self.register_buffer('sqrt_alphas_cumprod_prev', torch.sqrt(alphas_cumprod_prev.float()))

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)

        state_dict = dict(checkpoint)
        state_dict['sqrt_alphas_cumprod_prev'] = self.sqrt_alphas_cumprod_prev

        result = self.load_state_dict(state_dict, strict=True)

        print(f'[Checkpoint] Loaded: {path}')
        print(f'[Checkpoint] Keys: {len(checkpoint)}')
        print(f'[Checkpoint] Missing keys: {len(result.missing_keys)}')
        print(f'[Checkpoint] Unexpected keys: {len(result.unexpected_keys)}')

    def normalize_input(self, x):
        x = x.float()
        if x.max() > 1.5:
            x = x / 127.5 - 1.0
        return x

    def get_noise_level(self, timestep, batch_size, device, dtype):
        low = self.sqrt_alphas_cumprod_prev[timestep - 1]
        high = self.sqrt_alphas_cumprod_prev[timestep]
        noise_level = torch.rand(batch_size, device=device, dtype=dtype)
        noise_level = low.to(device=device, dtype=dtype) + (high.to(device=device, dtype=dtype) - low.to(device=device, dtype=dtype)) * noise_level
        return noise_level

    def forward_fg_bg(self, x):
        x = self.normalize_input(x)

        logits_sum = None

        for timestep in self.train_timesteps:
            noise_level = self.get_noise_level(timestep, x.shape[0], x.device, x.dtype)
            _, decoder_features = self.unet(x, noise_level, feat_need=True)
            logits = self.fg_head(decoder_features[0])
            logits_sum = logits if logits_sum is None else logits_sum + logits

        return logits_sum / len(self.train_timesteps)


def collect_samples(num_samples=None):
    data_list = []

    for image_dir, mask_dir in zip(LOVE_DA_IMAGES, LOVE_DA_MASKS):
        image_dir = os.path.abspath(image_dir)
        mask_dir = os.path.abspath(mask_dir)

        for name in sorted(os.listdir(image_dir)):
            if not name.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                continue

            image_path = os.path.join(image_dir, name)
            mask_path = os.path.join(mask_dir, name)

            if os.path.isfile(mask_path):
                data_list.append((image_path, mask_path))

    data_list = sorted(data_list, key=lambda x: x[0])

    if num_samples is not None:
        data_list = data_list[:num_samples]

    print(f'[LoveDA Dataset] total={len(data_list)} samples')
    return data_list


def resize_image(image, size):
    return mmcv.imresize(image, (size, size), interpolation='bilinear')


def resize_mask(mask, size):
    return mmcv.imresize(mask, (size, size), interpolation='nearest')


def load_image(path, size):
    image = mmcv.imread(path, channel_order='bgr')
    image = resize_image(image, size)
    image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    image = image.unsqueeze(0)
    return image


def load_mask(path, size):
    mask = mmcv.imread(path, flag='unchanged')
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = resize_mask(mask, size)
    return mask.astype(np.int64)


def resize_prediction(pred, size):
    if pred.shape[-2:] == (size, size):
        return pred

    pred = F.interpolate(pred.float(), size=(size, size), mode='nearest')
    return pred.long()


def update_confusion(conf, pred, gt):
    valid = gt != 0

    p = pred[valid].astype(np.int64)
    g = np.isin(gt[valid], [2, 3, 4, 5, 6, 7, 8]).astype(np.int64)

    index = g * 2 + p
    bincount = np.bincount(index, minlength=4)

    conf[0, 0] += bincount[0]
    conf[0, 1] += bincount[1]
    conf[1, 0] += bincount[2]
    conf[1, 1] += bincount[3]


def compute_metrics(conf):
    iou = []
    acc = []

    for c in range(2):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp

        denom = tp + fp + fn
        iou.append(tp / denom if denom else 0.0)

        total = conf[c, :].sum()
        acc.append(tp / total if total else 0.0)

    miou = float(np.mean(iou))
    macc = float(np.mean(acc))
    aacc = float(np.trace(conf) / conf.sum()) if conf.sum() else 0.0

    return iou, macc, aacc, miou


def run_experiment(model, samples, input_size, eval_size, name, device, amp=True):
    print()
    print('=' * 100)
    print(f'Experiment: {name}')
    print(f'Input size : {input_size}x{input_size}')
    print(f'Eval size  : {eval_size}x{eval_size}')
    print(f'AMP        : {amp}')
    print('Augment    : RandomFlip + PhotoMetricDistortion')
    print('=' * 100)

    conf = np.zeros((2, 2), dtype=np.int64)

    model.eval()

    with torch.no_grad():
        for image_path, mask_path in tqdm(samples, desc=name):
            image = Image.open(image_path).convert('RGB')
            image = image.resize((input_size, input_size), Image.BILINEAR)
            image = np.asarray(image, dtype=np.float32)

            flip_h = np.random.rand() < 0.5
            flip_v = np.random.rand() < 0.5

            if flip_h:
                image = np.fliplr(image).copy()

            if flip_v:
                image = np.flipud(image).copy()

            if np.random.rand() < 0.5:
                delta = np.random.uniform(-6, 6)
                image = np.clip(image + delta, 0, 255)

            if np.random.rand() < 0.5:
                factor = np.random.uniform(0.85, 1.15)
                image = np.clip((image - 127.5) * factor + 127.5, 0, 255)

            if np.random.rand() < 0.5:
                image = np.clip(image * np.random.uniform(0.85, 1.15), 0, 255)

            if np.random.rand() < 0.5:
                image = image.astype(np.uint8)
                hsv = np.array(Image.fromarray(image).convert('HSV'), dtype=np.float32)
                hue_delta = np.random.uniform(-6, 6) / 360.0 * 255.0
                hsv[:, :, 0] = (hsv[:, :, 0] + hue_delta) % 255
                image = np.array(Image.fromarray(hsv.astype(np.uint8), mode='HSV').convert('RGB'), dtype=np.float32)

            image = torch.from_numpy(image).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)

            try:
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and device.type == 'cuda'):
                    logits = model.forward_fg_bg(image)
            except RuntimeError as e:
                if 'Sizes of tensors must match' in str(e):
                    raise RuntimeError(f'\n{name} failed: U-Net does not support input size {input_size}x{input_size} with its current architecture. Do not modify unet.py.') from e
                raise

            pred = (torch.sigmoid(logits[:, 0:1].float()) >= 0.5).long()

            if flip_v:
                pred = torch.flip(pred, dims=[2])

            if flip_h:
                pred = torch.flip(pred, dims=[3])

            pred = resize_prediction(pred, eval_size)
            pred = pred[0, 0].cpu().numpy()

            gt = load_mask(mask_path, eval_size)

            update_confusion(conf, pred, gt)

            del image
            del logits
            del pred

    iou, macc, aacc, miou = compute_metrics(conf)

    print()
    print('-' * 80)
    print(f'{name}')
    print('-' * 80)
    print(f'BG IoU   : {iou[0]:.4f} ({iou[0] * 100:.2f}%)')
    print(f'FG IoU   : {iou[1]:.4f} ({iou[1] * 100:.2f}%)')
    print(f'mIoU     : {miou:.4f} ({miou * 100:.2f}%)')
    print(f'mAcc     : {macc:.4f} ({macc * 100:.2f}%)')
    print(f'aAcc     : {aacc:.4f} ({aacc * 100:.2f}%)')
    print()
    print('Confusion Matrix:')
    print(conf)
    print('-' * 80)

    torch.cuda.empty_cache()

    return {
        'name': name,
        'bg_iou': iou[0],
        'fg_iou': iou[1],
        'miou': miou,
        'macc': macc,
        'aacc': aacc,
        'conf': conf
    }


def save_full_dataset_predictions(model, samples, output_path, device, amp=False):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print('=' * 80)
    print('Sample FG/BG Visualization')
    print('=' * 80)
    print(f'Total samples: {len(samples)}')
    print(f'Output PDF: {output_path}')
    print('Inference : 256x256 -> 1024x1024')
    print('GT mapping: 1 -> BG, 2-7 -> FG, 0/8 -> Ignore')
    print('=' * 80)

    model.eval()

    with PdfPages(output_path) as pdf:
        with torch.no_grad():
            for image_path, mask_path in tqdm(samples, desc='Saving PDF'):
                image = Image.open(image_path).convert('RGB')
                image = image.resize((256, 256), Image.BILINEAR)
                image_np = np.asarray(image, dtype=np.float32)

                image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)

                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=amp and device.type == 'cuda'):
                    logits = model.forward_fg_bg(image_tensor)

                pred = (torch.sigmoid(logits[:, 0:1].float()) >= 0.5).long()
                pred = F.interpolate(pred.float(), size=(1024, 1024), mode='nearest')
                pred = pred[0, 0].cpu().numpy().astype(np.uint8)

                original = Image.open(image_path).convert('RGB')
                original = original.resize((1024, 1024), Image.BILINEAR)
                original = np.asarray(original, dtype=np.uint8)

                gt = load_mask(mask_path, 1024)

                gt_valid = np.isin(gt, [1, 2, 3, 4, 5, 6, 7])
                gt_fg = np.isin(gt, [2, 3, 4, 5, 6, 7]).astype(np.uint8)

                pred_fg = pred.astype(np.uint8)

                gt_overlay = original.astype(np.float32).copy()
                pred_overlay = original.astype(np.float32).copy()

                gt_color = np.zeros_like(gt_overlay)
                gt_color[:, :, 0] = 255
                gt_color[:, :, 1] = 255
                gt_color[:, :, 2] = 255

                pred_color = np.zeros_like(pred_overlay)
                pred_color[:, :, 0] = 255
                pred_color[:, :, 1] = 255
                pred_color[:, :, 2] = 255

                gt_overlay[gt_fg == 1] = 0.5 * gt_overlay[gt_fg == 1] + 0.5 * gt_color[gt_fg == 1]
                pred_overlay[pred_fg == 1] = 0.5 * pred_overlay[pred_fg == 1] + 0.5 * pred_color[pred_fg == 1]

                gt_overlay = np.clip(gt_overlay, 0, 255).astype(np.uint8)
                pred_overlay = np.clip(pred_overlay, 0, 255).astype(np.uint8)

                diff = np.zeros_like(original)

                correct_bg = (gt_fg == 0) & (pred_fg == 0) & gt_valid
                correct_fg = (gt_fg == 1) & (pred_fg == 1) & gt_valid
                false_positive = (gt_fg == 0) & (pred_fg == 1) & gt_valid
                false_negative = (gt_fg == 1) & (pred_fg == 0) & gt_valid
                ignored = ~gt_valid

                diff[correct_bg] = [0, 0, 0]
                diff[correct_fg] = [255, 255, 255]
                diff[false_positive] = [255, 0, 0]
                diff[false_negative] = [255, 0, 0]
                diff[ignored] = original[ignored]

                fig, axes = plt.subplots(1, 4, figsize=(20, 5))

                axes[0].imshow(original)
                axes[0].set_title('Original')
                axes[0].axis('off')

                axes[1].imshow(gt_overlay)
                axes[1].set_title('GT FG/BG')
                axes[1].axis('off')

                axes[2].imshow(pred_overlay)
                axes[2].set_title('Prediction FG/BG')
                axes[2].axis('off')

                axes[3].imshow(diff)
                axes[3].set_title('GT vs Prediction')
                axes[3].axis('off')

                fig.suptitle(Path(image_path).name, fontsize=12)
                plt.tight_layout()

                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

                del image_tensor
                del logits
                del pred

    print(f'Saved {len(samples)} samples to: {output_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_pretrained/best_epoch_fgbg.pth')
    parser.add_argument('--num-samples', type=int, default=40)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    amp = not args.no_amp

    print('=' * 100)
    print('DDPM LoveDA Resolution Test')
    print('=' * 100)
    print(f'Checkpoint : {args.checkpoint}')
    print(f'Device     : {device}')
    print(f'Samples    : {"ALL" if args.num_samples is None else args.num_samples}')
    print(f'AMP        : {amp}')
    print('Timesteps  : [50, 100] -> training-time noise level')
    print('Augment    : RandomFlip + PhotoMetricDistortion')
    print('=' * 100)

    samples = collect_samples(args.num_samples)

    model = FGBGDDPMModel(
        in_channel=3,
        out_channel=3,
        inner_channel=128,
        norm_groups=32,
        channel_mults=(1, 2, 4, 8, 8),
        attn_res=(16,),
        res_blocks=2,
        dropout=0.0,
        with_noise_level_emb=True,
        image_size=256
    )

    model.load_checkpoint(args.checkpoint)
    model = model.to(device)
    model.eval()

    results = []

    results.append(run_experiment(
        model,
        samples,
        input_size=256,
        eval_size=256,
        name='256 baseline',
        device=device,
        amp=amp
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=512,
        eval_size=512,
        name='512 direct',
        device=device,
        amp=amp
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=256,
        eval_size=512,
        name='256->512',
        device=device,
        amp=amp
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=1024,
        eval_size=1024,
        name='1024 direct',
        device=device,
        amp=amp
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=256,
        eval_size=1024,
        name='256->1024',
        device=device,
        amp=amp
    ))

    print()
    print('=' * 100)
    print('FINAL RESULTS')
    print('=' * 100)
    print(f'{"Experiment":<20} {"BG IoU":>12} {"FG IoU":>12} {"mIoU":>12} {"mAcc":>12} {"aAcc":>12}')
    print('-' * 100)

    for result in results:
        print(f'{result["name"]:<20} {result["bg_iou"] * 100:>11.2f}% {result["fg_iou"] * 100:>11.2f}% {result["miou"] * 100:>11.2f}% {result["macc"] * 100:>11.2f}% {result["aacc"] * 100:>11.2f}%')

    print('=' * 100)

    save_full_dataset_predictions(
        model,
        samples,
        'DDPM-SegFormer/work_dirs/ddpm_pretrained/fgbg_samples.pdf',
        device,
        amp=False
    )


if __name__ == '__main__':
    main()
