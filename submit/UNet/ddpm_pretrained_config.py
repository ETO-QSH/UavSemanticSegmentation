pretrained = 'submit/pretrain/ddpm_pretrained.pth'
work_dir = 'submit/work_dirs/ddpm_pretrained'
json_path = 'submit/domain_labels_test.json'

crop_size = (256, 256)
num_classes = 9
ignore_index = 0
batch_size = 1

_meta_keys = (
    'img_path', 'seg_map_path', 'domain', 'domain_name', 'ori_shape',
    'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction'
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion', brightness_delta=6, contrast_range=(0.85, 1.15), saturation_range=(0.85, 1.15), hue_delta=6),
    dict(type='PackSegInputs', meta_keys=_meta_keys)
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs', meta_keys=_meta_keys)
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split='train',
        domain_filter=1,
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=train_pipeline
    )
)

val_dataloader = dict(
    batch_size=batch_size,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split='val',
        domain_filter=1,
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=val_pipeline
    )
)

test_dataloader = val_dataloader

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
    fg_weight=0.7756,
    bg_weight=1.4072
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
            unet=dict(lr_mult=1.0),
            fg_bg_head=dict(lr_mult=1.0)
        )
    ),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1 / 9, by_epoch=True, begin=0, end=3),
    dict(type='PolyLR', power=1.0, eta_min=1e-6, by_epoch=True, begin=3, end=16)
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=16, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

val_evaluator = dict(type='DDPMNoiseMetric')
test_evaluator = val_evaluator

default_scope = 'mmseg'

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=1,
        save_last=True,
        save_optimizer=True,
        save_param_scheduler=True,
    ),
    logger=dict(
        type='LoggerHook',
        interval=300
    )
)

custom_hooks = [
    dict(
        type='BestNoiseCheckpointHook',
        filename='best_noise_loss.pth'
    )
]

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl')
)

log_processor = dict(by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
