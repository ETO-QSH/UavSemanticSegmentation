work_dir = 'DDPM-SegFormer/work_dirs/ddpm_loveda_pretrained'
pretrained = 'pretrain/ddpm_pretrained.pth'

crop_size = (256, 256)
num_classes = 9
ignore_index = 0
batch_size = 1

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

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='LoveDASDataset',
        image_dirs=LOVE_DA_IMAGES,
        mask_dirs=LOVE_DA_MASKS,
        num_samples=4191,
        pipeline=train_pipeline
    )
)

val_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='LoveDASDataset',
        image_dirs=LOVE_DA_IMAGES,
        mask_dirs=LOVE_DA_MASKS,
        num_samples=400,
        pipeline=val_pipeline
    )
)

val_evaluator = dict(
    type='FGBGMetric',
    ignore_index=ignore_index
)

test_dataloader = val_dataloader
test_evaluator = val_evaluator
test_pipeline = val_pipeline

model = dict(
    type='FGBGDDPMModel',
    in_channel=3,
    out_channel=3,
    inner_channel=128,
    norm_groups=32,
    channel_mults=[1, 2, 4, 8, 8],
    attn_res=[16],
    res_blocks=2,
    dropout=0.0,
    with_noise_level_emb=True,
    use_noise=True,
    image_size=256,
    num_timesteps=2000,
    train_timesteps=[50, 100],
    pretrained=pretrained,
    fg_classes=[2, 3, 4, 5, 6, 7, 8],
    bg_classes=[1],
    ignore_index=ignore_index,
    fg_weight=1.0,
    bg_weight=1.0
)

optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    optimizer=dict(
        type='AdamW',
        lr=1e-5,
        betas=(0.9, 0.999),
        weight_decay=0.01
    ),
    paramwise_cfg=dict(
        custom_keys=dict(
            fg_head=dict(lr_mult=10.0)
        )
    ),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1 / 9, by_epoch=True, begin=0, end=5),
    dict(type='PolyLR', power=1.0, eta_min=0, by_epoch=True, begin=5, end=32)
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=32,
    val_interval=1
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=400),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=1,
        save_last=True,
        save_optimizer=True,
        save_best='loveda/mIoU',
        save_param_scheduler=True,
    ),
    sampler_seed=dict(type='DistSamplerSeedHook')
)

half_momentum = round(0.5 ** (1 / ((4191 + batch_size - 1) // batch_size)), 6)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExponentialMovingAverage',
        momentum=half_momentum,
        priority='ABOVE_NORMAL'
    ),
    dict(
        type='MetricsRecorderHook',
        json_path='../../metrics/pretrained_metrics.json',
        keep_line=75.0,
        stop_miou=96.0
    )
]

default_scope = 'mmseg'

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(
        mp_start_method='fork',
        opencv_num_threads=0
    ),
    dist_cfg=dict(backend='nccl')
)

load_from = None
log_processor = dict(by_epoch=True, window_size=10)
log_level = 'INFO'
resume = False
