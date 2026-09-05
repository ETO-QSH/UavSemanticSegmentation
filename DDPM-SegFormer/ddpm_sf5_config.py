json_path = 'DDPM-SegFormer/metrics/domain_labels.json'

crop_size = (1024, 1024)
num_classes = 9
ignore_index = 0
batch_size = 4

ddpm_timestep = [50, 100, 400]

norm_cfg = dict(type='SyncBN', requires_grad=True)

_meta_keys = (
    'img_path', 'seg_map_path', 'domain', 'domain_name', 'ori_shape',
    'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction'
)

class_weight = [0.0, 0.3493, 1.1301, 2.3718, 1.9548, 2.3963, 0.7776, 0.6189, 0.0]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(1024, 1024), ratio_range=(0.8, 1.25), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.0),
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
        split='test',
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

val_evaluator = dict(
    type='LoveDAIoUMetric',
    ignore_index=ignore_index,
    num_classes=num_classes
)

test_evaluator = val_evaluator

model = dict(
    type='DDPMSegFormer',
    ddpm_timestep=ddpm_timestep,
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        size=crop_size,
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=0
    ),
    ddpm=dict(
        in_channel=3,
        out_channel=3,
        inner_channel=128,
        channel_mults=[1, 2, 4, 8, 8],
        attn_res=[16],
        res_blocks=2,
        dropout=0.2,
        image_size=256,
        checkpoint='DDPM-SegFormer/work_dirs/ddpm_loveda_adapt/best.pth'
    ),
    backbone=dict(
        type='MixVisionTransformer',
        in_channels=3,
        embed_dims=64,
        num_stages=4,
        num_layers=[3, 6, 40, 3],
        num_heads=[1, 2, 5, 8],
        patch_sizes=[7, 3, 3, 3],
        sr_ratios=[8, 4, 2, 1],
        out_indices=(0, 1, 2, 3),
        mlp_ratio=4,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.15,
        with_cp=True,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='pretrain/mit_b5_backbone.pth'
        )
    ),
    cross_attention=dict(
        heads=[8, 8, 8, 8],
        dim_head=32
    ),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        ignore_index=ignore_index,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                loss_weight=0.4,
                class_weight=class_weight
            ),
            dict(
                type='DiceLoss',
                loss_weight=0.2,
                ignore_index=ignore_index
            ),
            dict(
                type='SafeFocalLoss',
                loss_weight=0.1,
                gamma=2.0,
                class_weight=class_weight,
                ignore_index=ignore_index
            ),
            dict(
                type='LovaszLoss',
                loss_weight=0.3,
                reduction='none'
            ),
            # dict(
            #     type='ForeBackLoss',
            #     loss_weight=0.15,
            #     background_class=1,
            #     ignore_index=ignore_index,
            #     boundary_width=3,
            #     boundary_weight=2.0,
            #     bg2fg_weight=0.25,
            #     interior_weight=0.25,
            #     hard_threshold=0.25,
            #     gamma=2.0
            # )
        ]
    ),
    auxiliary_head=None,
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01
    ),
    paramwise_cfg=dict(
        custom_keys=dict(
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0)
        )
    ),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1 / 9, by_epoch=True, begin=0, end=5),
    dict(type='PolyLR', power=1.0, eta_min=1e-6, by_epoch=True, begin=5, end=32)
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
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=2,
        save_last=True,
        save_optimizer=True,
        save_best='loveda/mIoU', 
        save_param_scheduler=True,
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)

half_momentum = round(0.5 ** (1 / ((2522 + batch_size - 1) // batch_size)), 6)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExponentialMovingAverage',
        momentum=half_momentum,
        priority='ABOVE_NORMAL'
    ),
    dict(
        type='MetricsRecorderHook',
        json_path='../../metrics/ddpm_sf5_metrics.json',
        keep_line=60.0,
        stop_miou=90.0
    )
]

default_scope = 'mmseg'

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(
        mp_start_method='fork',
        opencv_num_threads=0,
    ),
    dist_cfg=dict(backend='nccl')
)

vis_backends = [dict(type='LocalVisBackend')]

visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

load_from = None
log_processor = dict(by_epoch=True)
log_level = 'INFO'
resume = False

tta_model = dict(
    type='SegTTAModel',
    tta_cfg=dict(
        flip_direction=['horizontal', 'vertical', 'diagonal']
    )
)

tta_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs', meta_keys=_meta_keys)
]
