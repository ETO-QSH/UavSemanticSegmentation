import torch
from collections import OrderedDict


src_path = 'DDPM-SegFormer/work_dirs/ddpm_pretrained/best_mIoU_epoch_ema_fgbg.pth'
ref_path = 'pretrain/ddpm_pretrained.pth'
out_path = 'submit/pretrain/ddpm_pretrained.pth'


src = torch.load(src_path, map_location='cpu', weights_only=False)
ref = torch.load(ref_path, map_location='cpu', weights_only=False)

new_state_dict = OrderedDict()

schedule_keys = [
    'betas',
    'alphas_cumprod',
    'alphas_cumprod_prev',
    'sqrt_alphas_cumprod',
    'sqrt_one_minus_alphas_cumprod',
    'log_one_minus_alphas_cumprod',
    'sqrt_recip_alphas_cumprod',
    'sqrt_recipm1_alphas_cumprod',
    'posterior_variance',
    'posterior_log_variance_clipped',
    'posterior_mean_coef1',
    'posterior_mean_coef2',
]

for key in schedule_keys:
    if key not in ref:
        raise KeyError(f'Missing schedule key in reference checkpoint: {key}')
    new_state_dict[key] = ref[key]

unet_count = 0
fg_count = 0

for key, value in src.items():
    if key.startswith('unet.'):
        new_key = 'denoise_fn.' + key[5:]
        new_state_dict[new_key] = value
        unet_count += 1
    elif key.startswith('fg_head.'):
        fg_count += 1

torch.save(new_state_dict, out_path)

print('=' * 80)
print(f'Source:    {src_path}')
print(f'Reference: {ref_path}')
print(f'Output:    {out_path}')
print('=' * 80)
print(f'Schedule keys: {len(schedule_keys)}')
print(f'UNet keys:     {unet_count}')
print(f'FG head keys:  {fg_count} (discarded)')
print(f'Total keys:    {len(new_state_dict)}')
print('=' * 80)

assert unet_count == 362
assert fg_count == 2
assert len(new_state_dict) == 374

for key in schedule_keys:
    assert key in new_state_dict

for key in src:
    if key.startswith('unet.'):
        assert 'denoise_fn.' + key[5:] in new_state_dict

print('[OK] Checkpoint conversion completed.')