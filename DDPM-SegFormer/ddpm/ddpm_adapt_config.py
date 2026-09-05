work_dir = 'DDPM-SegFormer/work_dirs/ddpm_loveda_adapt'
json_path = 'DDPM-SegFormer/metrics/domain_labels.json'
pretrained = 'pretrain/ddpm_pretrained.pth'
resume_file = work_dir + '/resume.txt'

domain_filter = 1
domain_name = 'LoveDA'

train_num = 5987

batch_size = 4
num_workers = 4

train_splits = ['test']
val_splits = ['val']

image_size = 256
crop_size = 256
grad_clip = 1.0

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

lr = 1e-5
betas = (0.9, 0.999)
weight_decay = 0.0

val_interval = train_num
save_interval = 1000
log_interval = 250

early_stop_patience = 4
max_iters = train_num * 8
min_val_iters = train_num * 4

use_ema = True
ema_decay  = round(0.5 ** (1 / ((train_num + batch_size - 1) // batch_size)), 6)

random_horizontal_flip = True
random_vertical_flip = True
random_rotate = True

use_amp = True
seed = 42
