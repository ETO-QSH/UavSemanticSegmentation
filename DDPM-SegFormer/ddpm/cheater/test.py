import os
import sys
import argparse
import numpy as np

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
    def __init__(self, in_channel=6, out_channel=3, inner_channel=128, norm_groups=32, channel_mults=(1, 2, 4, 8, 8), attn_res=(16,), res_blocks=2, dropout=0.0, with_noise_level_emb=True, image_size=256):
        super().__init__()
        self.unet = UNet(in_channel=in_channel, out_channel=out_channel, inner_channel=inner_channel, norm_groups=norm_groups, channel_mults=channel_mults, attn_res=attn_res, res_blocks=res_blocks, dropout=dropout, with_noise_level_emb=with_noise_level_emb, image_size=image_size)
        self.fg_head = nn.Conv2d(inner_channel, 1, 1)
        self.train_timesteps = (50, 100)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        state_dict = checkpoint['state_dict']
        result = self.load_state_dict(state_dict, strict=True)
        print(f'[Checkpoint] Loaded: {path}')
        print(f'[Checkpoint] Missing keys: {len(result.missing_keys)}')
        print(f'[Checkpoint] Unexpected keys: {len(result.unexpected_keys)}')

    def normalize_input(self, x):
        x = x.float()
        if x.max() > 1.5:
            x = x / 127.5 - 1.0
        return x

    def forward_fg_bg(self, x):
        x = self.normalize_input(x)
        if x.shape[1] == 3 and self.unet.init_conv.in_channels == 6:
            x = torch.cat([x, x], dim=1)

        logits_sum = None

        for timestep in self.train_timesteps:
            time = torch.full((x.shape[0],), float(timestep) / 1000.0, device=x.device, dtype=x.dtype)
            _, decoder_features = self.unet(x, time, feat_need=True)
            logits = self.fg_head(decoder_features[0])
            logits_sum = logits if logits_sum is None else logits_sum + logits

        return logits_sum / len(self.train_timesteps)


def collect_samples(num_samples=50):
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
    data_list = data_list[:num_samples]

    print(f'[LoveDA50Dataset] total={len(data_list)} samples')

    for i, (image_path, mask_path) in enumerate(data_list):
        print(f'  [{i:02d}] {os.path.basename(image_path)}')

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


def run_experiment(model, samples, input_size, eval_size, name, device):
    print()
    print('=' * 100)
    print(f'Experiment: {name}')
    print(f'Input size : {input_size}x{input_size}')
    print(f'Eval size  : {eval_size}x{eval_size}')
    print('=' * 100)

    conf = np.zeros((2, 2), dtype=np.int64)

    model.eval()

    with torch.no_grad():
        for image_path, mask_path in tqdm(samples, desc=name):
            image = load_image(image_path, input_size).to(device)

            logits = model.forward_fg_bg(image)

            pred = (torch.sigmoid(logits[:, 0:1]) >= 0.5).long()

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='DDPM-SegFormer/work_dirs/ddpm_loveda_50_overfit/best_loveda_mIoU_epoch_49.pth')
    parser.add_argument('--num-samples', type=int, default=50)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print('=' * 100)
    print('DDPM LoveDA Resolution Test')
    print('=' * 100)
    print(f'Checkpoint : {args.checkpoint}')
    print(f'Device     : {device}')
    print(f'Samples    : {args.num_samples}')
    print('Timesteps  : [50, 100] -> [0.05, 0.10]')
    print('=' * 100)

    samples = collect_samples(args.num_samples)

    model = FGBGDDPMModel(
        in_channel=6,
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
        device=device
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=512,
        eval_size=512,
        name='512 direct',
        device=device
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=256,
        eval_size=512,
        name='256->512',
        device=device
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=1024,
        eval_size=1024,
        name='1024 direct',
        device=device
    ))

    results.append(run_experiment(
        model,
        samples,
        input_size=256,
        eval_size=1024,
        name='256->1024',
        device=device
    ))

    print()
    print()
    print('=' * 100)
    print('FINAL RESULTS')
    print('=' * 100)
    print(f'{"Experiment":<20} {"BG IoU":>12} {"FG IoU":>12} {"mIoU":>12} {"mAcc":>12} {"aAcc":>12}')
    print('-' * 100)

    for result in results:
        print(f'{result["name"]:<20} {result["bg_iou"] * 100:>11.2f}% {result["fg_iou"] * 100:>11.2f}% {result["miou"] * 100:>11.2f}% {result["macc"] * 100:>11.2f}% {result["aacc"] * 100:>11.2f}%')

    print('=' * 100)


if __name__ == '__main__':
    main()