import os
import json
import math
import time
import random
import argparse
import numpy as np
import importlib.util

from tqdm import tqdm
from PIL import Image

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
            scale = max(self.crop_size / w, self.crop_size / h)

            new_w = int(round(w * scale))
            new_h = int(round(h * scale))

            image = image.resize((new_w, new_h), Image.BILINEAR)

            w, h = image.size

        if self.augment:
            x = random.randint(0, w - self.crop_size)
            y = random.randint(0, h - self.crop_size)
        else:
            x = max(0, (w - self.crop_size) // 2)
            y = max(0, (h - self.crop_size) // 2)

        image = image.crop((x, y, x + self.crop_size, y + self.crop_size))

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
    alphas_cumprod = (alphas_cumprod / alphas_cumprod[0])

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

        return (sqrt_alpha * x_start + sqrt_one_minus_alpha * noise)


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


def build_unet(cfg):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if project_root not in os.sys.path:
        os.sys.path.insert(0, project_root)

    from ddpm_sf5_train import UNet

    print('[Model] Using UNet from ddpm_sf5_train.py')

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


def load_pretrained(model, checkpoint_path, device):
    print('=' * 70)
    print('Loading pretrained DDPM')
    print('=' * 70)
    print(f'Checkpoint: {checkpoint_path}')

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if isinstance(checkpoint, dict):
        if 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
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

    result = model.load_state_dict(cleaned, strict=False)

    print(f'Missing keys   : {len(result.missing_keys)}')
    print(f'Unexpected keys: {len(result.unexpected_keys)}')

    if result.missing_keys:
        print('First missing keys:')
        for k in result.missing_keys[:10]:
            print(f'  {k}')

    if result.unexpected_keys:
        print('First unexpected keys:')
        for k in result.unexpected_keys[:10]:
            print(f'  {k}')

    print('Pretrained DDPM loaded.')
    print('=' * 70)

    model.to(device)
    return model


def train_step(model, diffusion, images, optimizer, scaler, device, grad_clip):
    images = images.to(device, non_blocking=True)
    batch_size = images.shape[0]

    t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device, dtype=torch.long)

    noise = torch.randn_like(images)
    noisy_images = diffusion.q_sample(images, t, noise)

    optimizer.zero_grad(set_to_none=True)

    with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
        predicted_noise = model(noisy_images, t)
        loss = F.mse_loss(predicted_noise, noise)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    scaler.step(optimizer)
    scaler.update()

    return (float(loss.detach().item()), float(grad_norm))


@torch.no_grad()
def validate(model, diffusion, loader, device, num_batches=None):
    model.eval()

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

        predicted_noise = model(noisy_images, t)
        loss = F.mse_loss(predicted_noise, noise, reduction='mean')

        total_loss += float(loss.item()) * b
        total_count += b

        for fixed_t in t_losses.keys():
            if fixed_t >= diffusion.timesteps:
                continue

            ft = torch.full((b,), fixed_t, device=device, dtype=torch.long)

            fnoise = torch.randn_like(images)
            fnoisy = diffusion.q_sample(images, ft, fnoise)

            fpred = model(fnoisy, ft)
            floss = F.mse_loss(fpred, fnoise)

            t_losses[fixed_t].append(float(floss.item()))

    avg_loss = total_loss / max(total_count, 1)

    fixed_losses = {}

    for t, values in t_losses.items():
        if values:
            fixed_losses[t] = sum(values) / len(values)

    return avg_loss, fixed_losses


def save_checkpoint(path, model, optimizer, scaler, ema, iteration, best_val_loss):
    state = {
        'iteration': iteration,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict(),
        'best_val_loss': best_val_loss,
    }

    if ema is not None:
        state['ema'] = ema.shadow

    torch.save(state, path)


def freeze_for_domain_adapt(model):
    for p in model.parameters():
        p.requires_grad = False

    train_modules=[
        "downs.0", "downs.1", "downs.2", "downs.3", "downs.4",
        "downs.5", "downs.6", "downs.7", "downs.8", "downs.9",
        "downs.10", "downs.11", "downs.12", "downs.13", "mid",
    ]

    for name, module in model.named_modules():
        if name in train_modules:
            for p in module.parameters():
                p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    print("="*70)
    print("DOMAIN ADAPT FINETUNE")
    print("="*70)
    print(f"Trainable: {trainable/1e6:.3f} M /", f"{total/1e6:.3f} M")
    print("Train modules:")

    for m in train_modules:
        print("  ", m)
    print("="*70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='DDPM-SegFormer/ddpm/ddpm_adapt_config.py')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    os.makedirs(cfg.work_dir, exist_ok=True)

    set_seed(cfg.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('=' * 80)
    print('DDPM LoveDA DOMAIN ADAPTATION')
    print('=' * 80)
    print(f'Device       : {device}')
    print(f'Domain       : {cfg.domain_name}')
    print(f'Domain ID    : {cfg.domain_filter}')
    print(f'Train splits : {cfg.train_splits}')
    print(f'Val splits   : {cfg.val_splits}')
    print(f'Image size   : {cfg.image_size}')
    print(f'Batch size   : {cfg.batch_size}')
    print(f'LR           : {cfg.lr}')
    print(f'Max iters    : {cfg.max_iters}')
    print(f'Pretrained   : {cfg.pretrained_checkpoint}')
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

    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        train_dataset = ConcatDataset(train_datasets)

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
    model = load_pretrained(model, cfg.pretrained_checkpoint, device)

    freeze_for_domain_adapt(model)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {trainable_params:,}')

    diffusion = GaussianDiffusion(timesteps=cfg.diffusion['n_timestep'], device=device)
    print(f'Diffusion timesteps:', f'{cfg.diffusion["n_timestep"]}')

    optimizer = torch.optim.AdamW([
        p for p in model.parameters() if p.requires_grad
    ], lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    ema = EMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    start_iter = 0
    best_val_loss = float('inf')
    bad_val_count = 0

    if args.resume is not None:
        print('=' * 70)
        print('Resuming adaptation training')
        print('=' * 70)

        state = torch.load(args.resume, map_location='cpu')

        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])

        if 'scaler' in state:
            scaler.load_state_dict(state['scaler'])

        if ema is not None and 'ema' in state:
            ema.shadow = {k: v.clone() for k, v in state['ema'].items()}

        start_iter = state.get('iteration', 0)
        best_val_loss = state.get('best_val_loss', float('inf'))

        print(f'Resume iteration: {start_iter}')
        print(f'Best val loss   : {best_val_loss}')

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

            running_loss = 0.0
            running_grad = 0.0

        if iteration % cfg.val_interval == 0:
            print()
            print('=' * 80)
            print(f'Validation @ iteration {iteration}')
            print('=' * 80)

            if ema is not None:
                ema.store(model)
                ema.copy_to(model)

            val_loss, fixed_losses = validate(
                model=model,
                diffusion=diffusion,
                loader=val_loader,
                device=device
            )

            print(f'[Val] noise_mse={val_loss:.8f}')

            for t, loss_value in fixed_losses.items():
                print(f'[Val] t={t:<4d}',  f'noise_mse={loss_value:.8f}')

            if ema is not None:
                ema.restore(model)

            if val_loss < best_val_loss:
                improvement = (best_val_loss - val_loss if best_val_loss != float('inf') else 0.0)

                best_val_loss = val_loss
                bad_val_count = 0

                best_path = os.path.join(cfg.work_dir, 'best.pth')
                save_checkpoint(best_path, model, optimizer, scaler, ema, iteration, best_val_loss)

                print(f'[BEST] val_loss improved', f'to {val_loss:.8f}', f'(delta={improvement:.8f})')

            else:
                bad_val_count += 1
                print(f'[EarlyStop]', f'no improvement', f'{bad_val_count}/', f'{cfg.early_stop_patience}')

            periodic_path = os.path.join(cfg.work_dir, f'iter_{iteration}.pth')

            if iteration % cfg.save_interval == 0:
                save_checkpoint(periodic_path, model, optimizer, scaler, ema, iteration, best_val_loss)
                print(f'[Checkpoint] saved:', f'{periodic_path}')

            print('=' * 80, end='\n\n')

            if (iteration >= cfg.min_val_iters and bad_val_count >= cfg.early_stop_patience):
                print('=' * 80)
                print('EARLY STOP')
                print('=' * 80)
                print(f'Iteration : {iteration}')
                print(f'Best loss : {best_val_loss:.8f}')
                print(f'Patience  : {bad_val_count}')
                print('=' * 80)
                break

            model.train()

    final_path = os.path.join(cfg.work_dir, 'final.pth')
    save_checkpoint(final_path, model, optimizer, scaler, ema, iteration, best_val_loss)

    print('\n' + '=' * 80)
    print('DDPM LOVE DA DOMAIN ADAPTATION FINISHED')
    print('=' * 80)
    print(f'Iteration       : {iteration}')
    print(f'Best val loss   : {best_val_loss:.8f}')
    print(f'Best checkpoint : {cfg.work_dir}/best.pth')
    print(f'Final checkpoint: {final_path}')
    print('=' * 80)


if __name__ == '__main__':
    main()
    