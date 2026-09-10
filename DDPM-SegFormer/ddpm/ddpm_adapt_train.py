import os
import sys
import json
import math
import time
import random
import argparse
import numpy as np
import importlib.util

from tqdm import tqdm
from PIL import Image

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet, ResnetBlocWithAttn

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader


def load_config(path):
    spec = importlib.util.spec_from_file_location('ddpm_config', path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LoveDADomainDataset(Dataset):
    def __init__(self, json_path, split, domain_filter=1, crop_size=256, augment=False):
        self.json_path = json_path
        self.split = split
        self.domain_filter = domain_filter
        self.crop_size = crop_size
        self.augment = augment

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.samples = []

        for s in data.get('samples', []):
            if s.get('split') != split:
                continue

            if domain_filter is not None and s.get('domain') != domain_filter:
                continue

            self.samples.append({
                'img_path': s['img_path'],
                'domain': s.get('domain'),
                'domain_name': s.get('domain_name', 'unknown'),
            })

        print(f'[Dataset] split={split} domain={domain_filter} samples={len(self.samples)}')

        if len(self.samples) == 0:
            raise RuntimeError(f'No samples found: split={split}, domain={domain_filter}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
    
        image_path = item['img_path']
        image = Image.open(image_path).convert('RGB')
    
        w, h = image.size
    
        if w < self.crop_size or h < self.crop_size:
            image = image.resize((self.crop_size, self.crop_size), Image.BILINEAR)
        elif w > self.crop_size or h > self.crop_size:
            if self.augment:
                left = random.randint(0, w - self.crop_size)
                top = random.randint(0, h - self.crop_size)
            else:
                left = (w - self.crop_size) // 2
                top = (h - self.crop_size) // 2
    
            image = image.crop((left, top, left + self.crop_size, top + self.crop_size))
    
        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
    
            if random.random() < 0.5:
                image = TF.vflip(image)
    
            if random.random() < 0.5:
                k = random.randint(0, 3)
                image = TF.rotate(image, 90 * k)
    
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    
        image = image * 2.0 - 1.0
        return image


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)

    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(1e-6, 0.999).float()


class GaussianDiffusion:
    def __init__(self, timesteps=2000, device='cuda'):
        self.timesteps = timesteps

        betas = cosine_beta_schedule(timesteps).to(device)
        self.betas = betas

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod

        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def extract(self, a, t, x_shape):
        out = a.gather(0, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise


class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    @torch.no_grad()
    def update(self, model):
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if name not in self.shadow:
                self.shadow[name] = param.detach().clone()
                continue

            self.shadow[name].mul_(self.decay)
            self.shadow[name].add_(param.detach(), alpha=1.0 - self.decay)

    def store(self, model):
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.detach().clone()

    @torch.no_grad()
    def copy_to(self, model):
        for name, param in model.named_parameters():
            if name in self.shadow:
                param.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model):
        for name, param in model.named_parameters():
            if name in self.backup:
                param.copy_(self.backup[name])


class MetricsRecorder:
    def __init__(self, json_path):
        self.json_path = json_path
        self.history = {"Iterations": {}}

        folder = os.path.dirname(json_path)

        if folder:
            os.makedirs(folder, exist_ok=True)

        if os.path.exists(json_path):
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    self.history = json.load(f)
            except:
                pass

    def update_train(self, iteration, loss, grad):
        key = str(iteration)

        self.history["Iterations"].setdefault(key, {})

        self.history["Iterations"][key]["loss"] = round(loss, 6)
        self.history["Iterations"][key]["grad"] = round(grad, 6)

        self.save()

    def update_val(self, iteration, val_loss, t50_loss, t100_loss, t400_loss, score):
        key = str(iteration)

        self.history["Iterations"].setdefault(key, {})
        self.history["Iterations"][key]["val_loss"] = round(val_loss, 8)
        self.history["Iterations"][key]["t50_loss"] = round(t50_loss, 8)
        self.history["Iterations"][key]["t100_loss"] = round(t100_loss, 8)
        self.history["Iterations"][key]["t400_loss"] = round(t400_loss, 8)
        self.history["Iterations"][key]["score"] = round(score, 8)

        self.save()

    def save(self):
        with open(self.json_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)


class FolderImageDataset(Dataset):
    def __init__(self, folders, crop_size=256, augment=False):
        self.folders = folders
        self.crop_size = crop_size
        self.augment = augment

        self.images = []

        for folder in folders:
            for root, _, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                        self.images.append(os.path.join(root, f))

        print(f'[FolderDataset] images={len(self.images)}')

        if len(self.images) == 0:
            raise RuntimeError('No images found')

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        item = self.samples[idx]
    
        image_path = item['img_path']
        image = Image.open(image_path).convert('RGB')
    
        w, h = image.size
    
        if w < self.crop_size or h < self.crop_size:
            image = image.resize((self.crop_size, self.crop_size), Image.BILINEAR)
        elif w > self.crop_size or h > self.crop_size:
            if self.augment:
                left = random.randint(0, w - self.crop_size)
                top = random.randint(0, h - self.crop_size)
            else:
                left = (w - self.crop_size) // 2
                top = (h - self.crop_size) // 2
    
            image = image.crop((left, top, left + self.crop_size, top + self.crop_size))
    
        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
    
            if random.random() < 0.5:
                image = TF.vflip(image)
    
            if random.random() < 0.5:
                k = random.randint(0, 3)
                image = TF.rotate(image, 90 * k)
    
        image = np.asarray(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1).contiguous()
    
        image = image * 2.0 - 1.0
        return image


def build_unet(cfg):
    model = UNet(
        in_channel=cfg['in_channel'],
        out_channel=cfg['out_channel'],
        inner_channel=cfg['inner_channel'],
        channel_mults=cfg['channel_mults'],
        attn_res=cfg['attn_res'],
        res_blocks=cfg['res_blocks'],
        dropout=cfg['dropout'],
        image_size=cfg['image_size']
    )
    return model


def load_adapted_checkpoint(model, checkpoint_path, device, adapt_size):
    print('=' * 70)
    print(f'Loading original DDPM -> 3-channel to 6-channel -> 256x256 to {adapt_size}x{adapt_size}')
    print('=' * 70)
    print(f'Checkpoint: {checkpoint_path}')

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if isinstance(checkpoint, dict):
        if 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned = {}

    for key, value in state_dict.items():
        if key.startswith('denoise_fn.'):
            key = key[len('denoise_fn.'):]
        elif key.startswith('module.'):
            key = key[len('module.'):]
        cleaned[key] = value

    key = 'init_conv.weight'

    if key in cleaned:
        pretrained_weight = cleaned[key]
        model_weight = model.state_dict()[key]

        print(f'[Init] {key}')
        print(f'       pretrained shape : {tuple(pretrained_weight.shape)}')
        print(f'       model shape      : {tuple(model_weight.shape)}')

        if pretrained_weight.ndim == 4 and pretrained_weight.shape[1] == 3 and model_weight.shape[1] == 6:
            new_weight = torch.cat([pretrained_weight, pretrained_weight], dim=1)
            new_weight = new_weight / (2.0 ** 0.5)
            cleaned[key] = new_weight
            print('[Init] 3-channel -> 6-channel conversion successful')
            print('[Init] x channels   : pretrained weights')
            print('[Init] x_t channels : pretrained weights')
            print('[Init] Scale        : 1/sqrt(2)')
        elif pretrained_weight.shape != model_weight.shape:
            print('[Init] WARNING: init_conv.weight shape mismatch, skipping')
            del cleaned[key]

    model_state = model.state_dict()

    common_keys = []
    missing_keys = []
    unexpected_keys = []
    shape_mismatch = []

    for key in model_state.keys():
        if key not in cleaned:
            missing_keys.append(key)
        elif cleaned[key].shape != model_state[key].shape:
            shape_mismatch.append((key, tuple(cleaned[key].shape), tuple(model_state[key].shape)))
        else:
            common_keys.append(key)

    for key in cleaned.keys():
        if key not in model_state:
            unexpected_keys.append(key)

    print(f'Common tensors    : {len(common_keys)}')
    print(f'Missing tensors   : {len(missing_keys)}')
    print(f'Unexpected tensors: {len(unexpected_keys)}')
    print(f'Shape mismatches  : {len(shape_mismatch)}')

    if shape_mismatch:
        print('[ERROR] Shape mismatches detected:')
        for key, old_shape, new_shape in shape_mismatch[:20]:
            print(f'  {key}: checkpoint={old_shape}, model={new_shape}')
        raise RuntimeError('Weight transfer has unexpected shape mismatches.')

    result = model.load_state_dict(cleaned, strict=False)

    print(f'Missing keys     : {len(result.missing_keys)}')
    print(f'Unexpected keys  : {len(result.unexpected_keys)}')

    if result.missing_keys:
        print('First missing keys:')
        for k in result.missing_keys[:10]:
            print(f'  {k}')

    if result.unexpected_keys:
        print('First unexpected keys:')
        for k in result.unexpected_keys[:30]:
            print(f'  {k}')

    print('[Transfer] Original 3-channel DDPM -> 6-channel initialization successful.')
    print(f'[Transfer] 256x256 -> {adapt_size}x{adapt_size} weight transfer successful.')
    print(f'[Transfer] Ready for {adapt_size}x{adapt_size} Global LoveDA domain adaptation.')
    print('=' * 70)

    model.to(device)
    return model


def train_step(model, diffusion, images, optimizer, scaler, device, grad_clip):
    images = images.to(device, non_blocking=True)
    batch_size = images.shape[0]

    t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device, dtype=torch.long)

    noise = torch.randn_like(images)
    noisy_images = diffusion.q_sample(images, t, noise)

    model_input = torch.cat([images, noisy_images], dim=1)

    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
        predicted_noise = model(model_input, t)
        loss = F.mse_loss(predicted_noise, noise)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()

    return float(loss.detach().item()), float(grad_norm)


@torch.no_grad()
def validate(model, diffusion, loader, device, num_batches=None, seed=42):
    model.eval()

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    total_loss = 0.0
    total_count = 0

    t_losses = {50: [], 100: [], 400: []}

    for batch_idx, images in enumerate(loader):
        if num_batches is not None and batch_idx >= num_batches:
            break

        images = images.to(device, non_blocking=True)
        b = images.shape[0]

        t = torch.randint(0, diffusion.timesteps, (b,), device=device, dtype=torch.long)

        noise = torch.randn_like(images)
        noisy_images = diffusion.q_sample(images, t, noise)

        model_input = torch.cat([images, noisy_images], dim=1)
        predicted_noise = model(model_input, t)

        loss = F.mse_loss(predicted_noise, noise, reduction='mean')

        total_loss += float(loss.item()) * b
        total_count += b

        for fixed_t in t_losses.keys():
            if fixed_t >= diffusion.timesteps:
                continue

            ft = torch.full((b,), fixed_t, device=device, dtype=torch.long)

            fnoise = torch.randn_like(images)
            fnoisy = diffusion.q_sample(images, ft, fnoise)

            fmodel_input = torch.cat([images, fnoisy], dim=1)
            fpred = model(fmodel_input, ft)

            floss = F.mse_loss(fpred, fnoise)
            t_losses[fixed_t].append(float(floss.item()))

    avg_loss = total_loss / max(total_count, 1)

    fixed_losses = {}

    for t, values in t_losses.items():
        if values:
            fixed_losses[t] = sum(values) / len(values)

    return avg_loss, fixed_losses


@torch.no_grad()
def validate_original(model, diffusion, loader, device, adapt_size):
    print('=' * 70)
    print(f'{adapt_size}x{adapt_size} DDPM Baseline Validation')
    print('=' * 70)

    model.eval()

    _, fixed_losses = validate(
        model=model,
        diffusion=diffusion,
        loader=loader,
        device=device
    )

    ref_t50 = fixed_losses[50]
    ref_t100 = fixed_losses[100]
    ref_t400 = fixed_losses[400]

    print(f'[Reference] t=50   noise_mse={ref_t50:.8f}')
    print(f'[Reference] t=100  noise_mse={ref_t100:.8f}')
    print(f'[Reference] t=400  noise_mse={ref_t400:.8f}')
    print('=' * 70)

    return ref_t50, ref_t100, ref_t400


def save_checkpoint(path, model, optimizer, scaler, ema, iteration, best_score):
    state = {
        'iteration': iteration,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'best_score': best_score,
    }

    if ema is not None:
        state['ema'] = ema.shadow

    torch.save(state, path)


def freeze_for_domain_adapt(model, adapt_size):
    for p in model.parameters():
        p.requires_grad = False

    train_modules = ["init_conv", "downs", "mid", "ups"]

    for name, module in model.named_modules():
        if name in train_modules:
            for p in module.parameters():
                p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    print("=" * 70)
    print(f"{adapt_size}x{adapt_size} DOMAIN ADAPT FINETUNE")
    print("=" * 70)
    print(f"Trainable: {trainable / 1e6:.3f} M / {total / 1e6:.3f} M")
    print("Train modules:")
    for m in train_modules:
        print("  ", m)
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='DDPM-SegFormer/ddpm/ddpm_adapt_config.py')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    cfg = load_config(args.config)

    os.makedirs(cfg.work_dir, exist_ok=True)

    set_seed(cfg.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('=' * 80)
    print(f'DDPM {cfg.adapt_size}x{cfg.adapt_size} GLOBAL LOVE DA DOMAIN ADAPTATION')
    print('=' * 80)
    print(f'Device       : {device}')
    print(f'Domain       : {cfg.domain_name}')
    print(f'Domain ID    : {cfg.domain_filter}')
    print(f'Train splits : {cfg.train_splits}')
    print(f'Val splits   : {cfg.val_splits}')
    print(f'Image size   : {cfg.image_size}')
    print(f'Adapt size   : {cfg.adapt_size}')
    print(f'Image size   : {cfg.image_size}')
    print(f'Crop size    : {cfg.crop_size}')
    print(f'Attn res     : {cfg.unet["attn_res"]}')
    print(f'Batch size   : {cfg.batch_size}')
    print(f'LR           : {cfg.lr}')
    print(f'Max iters    : {cfg.max_iters}')
    print(f'Init checkpoint: {cfg.pretrained}')
    print('=' * 80)

    train_datasets = []

    for split in cfg.train_splits:
        train_datasets.append(
            LoveDADomainDataset(
                json_path=cfg.json_path,
                split=split,
                domain_filter=cfg.domain_filter,
                crop_size=cfg.crop_size,
                augment=True
            )
        )

    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        train_dataset = ConcatDataset(train_datasets)

    val_datasets = []

    for split in cfg.val_splits:
        val_datasets.append(
            LoveDADomainDataset(
                json_path=cfg.json_path,
                split=split,
                domain_filter=cfg.domain_filter,
                crop_size=cfg.crop_size,
                augment=False
            )
        )

    if len(val_datasets) == 1:
        val_dataset = val_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        val_dataset = ConcatDataset(val_datasets)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0
    )

    print(f'Train images : {len(train_dataset)}')
    print(f'Val images   : {len(val_dataset)}')

    model = build_unet(cfg.unet)
    model = load_adapted_checkpoint(model, cfg.pretrained, device, cfg.adapt_size)

    diffusion = GaussianDiffusion(timesteps=cfg.diffusion['n_timestep'], device=device)
    print(f'Diffusion timesteps: {cfg.diffusion["n_timestep"]}')

    ref_t50, ref_t100, ref_t400 = validate_original(model=model, diffusion=diffusion, loader=val_loader, device=device, adapt_size=cfg.adapt_size)

    print(f'[Baseline] {cfg.adapt_size} Reference values:')
    print(f'  ref_t50  = {ref_t50:.8f}')
    print(f'  ref_t100 = {ref_t100:.8f}')
    print(f'  ref_t400 = {ref_t400:.8f}')

    freeze_for_domain_adapt(model, cfg.adapt_size)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {trainable_params:,}')

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    ema = EMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    recorder = MetricsRecorder(os.path.join(cfg.adapt_metrics, "adapt_metrics.json"))

    start_iter = 0
    bad_val_count = 0
    best_score = float('inf')

    if args.resume:
        print('=' * 70)
        print(f'Resuming {cfg.adapt_size} adaptation training')
        print('=' * 70)

        if not os.path.exists(cfg.resume_file):
            print(f'[Resume] File not found: {cfg.resume_file}')
            print('[Resume] Starting training from scratch.')
        else:
            with open(cfg.resume_file, 'r', encoding='utf-8') as f:
                resume_path = f.read().strip()

            if not resume_path:
                print(f'[Resume] File is empty: {cfg.resume_file}')
                print('[Resume] Starting training from scratch.')
            elif not os.path.exists(resume_path):
                print(f'[Resume] Checkpoint not found: {resume_path}')
                print('[Resume] Starting training from scratch.')
            else:
                print(f'Resume checkpoint: {resume_path}')

                state = torch.load(resume_path, map_location='cpu')

                model.load_state_dict(state['model'])
                optimizer.load_state_dict(state['optimizer'])

                if 'scaler' in state:
                    scaler.load_state_dict(state['scaler'])

                if ema is not None and 'ema' in state:
                    ema.shadow = {k: v.to(device).clone() for k, v in state['ema'].items()}

                start_iter = state.get('iteration', 0)
                best_score = state.get('best_score', float('inf'))

                print(f'Resume iteration: {start_iter}')
                print(f'Best score      : {best_score}')

    model.train()
    train_iter = iter(train_loader)

    running_loss = 0.0
    running_grad = 0.0

    iteration = start_iter
    start_time = time.time()

    while iteration < cfg.max_iters:
        try:
            images = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images = next(train_iter)

        iteration += 1

        loss, grad_norm = train_step(
            model=model,
            diffusion=diffusion,
            images=images,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            grad_clip=cfg.grad_clip
        )

        if ema is not None:
            ema.update(model)

        running_loss += loss
        running_grad += grad_norm

        if iteration % cfg.log_interval == 0:
            avg_loss = running_loss / cfg.log_interval
            avg_grad = running_grad / cfg.log_interval

            elapsed = time.time() - start_time

            print(f'[Train]', f'iter={iteration:07d}', f'loss={avg_loss:.6f}', f'grad={avg_grad:.4f}', f'time={elapsed:.1f}s')
            recorder.update_train(iteration, avg_loss, avg_grad)

            running_loss = 0.0
            running_grad = 0.0

        if iteration % cfg.save_interval == 0:
            periodic_path = os.path.join(cfg.work_dir, f'iter_{iteration}.pth')

            old_resume_path = None

            if os.path.exists(cfg.resume_file):
                with open(cfg.resume_file, 'r', encoding='utf-8') as f:
                    old_resume_path = f.read().strip()

            save_checkpoint(periodic_path, model, optimizer, scaler, ema, iteration, best_score)

            with open(cfg.resume_file, 'w', encoding='utf-8') as f:
                f.write(periodic_path)

            if old_resume_path and old_resume_path != periodic_path and os.path.exists(old_resume_path):
                os.remove(old_resume_path)
                print(f'[Checkpoint] removed old: {old_resume_path}')

            print(f'[Checkpoint] saved: {periodic_path}')
            print(f'[Resume] updated: {cfg.resume_file}')

        if iteration % cfg.val_interval == 0:
            print('=' * 70)
            print(f'Validation @ iteration {iteration}')
            print('=' * 70)

            val_loss, fixed_losses = validate(model, diffusion, val_loader, device)

            t50_loss = fixed_losses[50]
            t100_loss = fixed_losses[100]
            t400_loss = fixed_losses[400]

            print(f'[Val] noise_mse={val_loss:.8f}')
            print(f'[Val] t=50   noise_mse={t50_loss:.8f}')
            print(f'[Val] t=100  noise_mse={t100_loss:.8f}')
            print(f'[Val] t=400  noise_mse={t400_loss:.8f}')

            score = (t50_loss / ref_t50 + t100_loss / ref_t100 + t400_loss / ref_t400) / 3
            print(f'[Val] score={score:.8f}')

            recorder.update_val(iteration, val_loss, t50_loss, t100_loss, t400_loss, score)

            if score < best_score:
                best_score = score
                bad_val_count = 0

                best_path = os.path.join(cfg.work_dir, 'best.pth')
                save_checkpoint(best_path, model, optimizer, scaler, ema, iteration, best_score)

                print(f'[Best] score={best_score:.8f}')
                print(f'[Best] saved: {best_path}')
            else:
                bad_val_count += 1
                print(f'[EarlyStop] no improvement {bad_val_count}/{cfg.early_stop_patience}')

            if iteration >= cfg.min_val_iters and bad_val_count >= cfg.early_stop_patience:
                print('=' * 70)
                print('[EarlyStop] stopping training')
                print(f'[EarlyStop] best_score={best_score:.8f}')
                print('=' * 70)
                break

            model.train()

    final_path = os.path.join(cfg.work_dir, 'final.pth')
    save_checkpoint(final_path, model, optimizer, scaler, ema, iteration, best_score)

    print('\n' + '=' * 80)
    print(f'DDPM {cfg.adapt_size}x{cfg.adapt_size} GLOBAL LOVE DA DOMAIN ADAPTATION')
    print('=' * 80)
    print(f'Iteration       : {iteration}')
    print(f'Best score      : {best_score:.8f}')
    print(f'Best checkpoint : {cfg.work_dir}/best.pth')
    print(f'Final checkpoint: {final_path}')
    print('=' * 80)


if __name__ == '__main__':
    main()
