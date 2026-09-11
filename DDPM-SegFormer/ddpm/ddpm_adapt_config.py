work_dir = 'DDPM-SegFormer/work_dirs/ddpm_loveda_adapt'
json_path = 'DDPM-SegFormer/metrics/domain_labels.json'
pretrained = 'pretrain/ddpm_pretrained.pth'
adapt_metrics = 'DDPM-SegFormer/metrics'
resume_file = work_dir + '/resume.txt'

domain_filter = 1
domain_name = 'LoveDA'

train_num = 2522
adapt_size = 1024

batch_size = 1
num_workers = 4

train_splits = ['test']
val_splits = ['val']

image_size = adapt_size
crop_size = adapt_size

grad_clip = 1.0
attn_res = [adapt_size // 16]

unet = dict(
    in_channel=6,
    out_channel=3,
    inner_channel=128,
    channel_mults=[1, 2, 4, 8, 8],
    attn_res=attn_res,
    res_blocks=2,
    dropout=0.2,
    image_size=adapt_size
)

diffusion = dict(
    n_timestep=2000,
    schedule='cosine'
)

lr = 1e-5
betas = (0.9, 0.999)
weight_decay = 0.0

val_interval = train_num
save_interval = 1000
log_interval = 100

early_stop_patience = 2
max_iters = train_num * 4
min_val_iters = train_num * 2

use_ema = True
steps_per_epoch = (train_num + batch_size - 1) // batch_size
ema_decay = round(0.5 ** (4 / steps_per_epoch), 6)

use_amp = True
seed = 42
