import os


work_dir = 'DDPM-SegFormer/work_dirs/ddpm_loveda_adapt'
json_path = 'DDPM-SegFormer/metrics/domain_labels.json'
pretrained_checkpoint = 'DDPM-SegFormer/pretrain/ddpm_pretrained.pth'

domain_filter = 1
domain_name = 'LoveDA'

train_splits = ['test']
val_splits = ['val']

image_size = 256
crop_size = 256

unet = dict(
    in_channel=3,
    out_channel=3,
    inner_channel=128,
    channel_mults=[1, 2, 4, 8, 8],
    attn_res=[16],
    res_blocks=2,
    dropout=0.2,
    image_size=256,
)

diffusion = dict(
    n_timestep=2000,
    schedule='cosine',
    linear_start=1e-6,
    linear_end=1e-2,
)

batch_size = 8
num_workers = 4

lr = 1e-5
betas = (0.9, 0.999)
weight_decay = 0.0

grad_clip = 1.0
max_iters = 100000

val_interval = 1000
save_interval = 5000
print_interval = 100

early_stop_patience = 10
min_val_iters = 10000

use_ema = True
ema_decay = 0.9999

random_horizontal_flip = True
random_vertical_flip = True
random_rotate = True

log_interval = 100
use_amp = True
seed = 42
