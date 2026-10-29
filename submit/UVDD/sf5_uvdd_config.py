pretrained = 'submit/pretrain/mit_b5_backbone.pth'
metrics = '../../metrics/sf5_uvdd_metrics.json'
json_path = 'submit/domain_labels_test.json'

crop_size = (1024, 1024)
num_classes = 9
ignore_index = 0
batch_size = 4

norm_cfg = dict(type='SyncBN', requires_grad=True)

_meta_keys = (
    'img_path', 'seg_map_path', 'domain', 'domain_name', 'ori_shape',
    'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction'
)

class_weight = [0.000000, 1.370886, 0.513080, 0.700284, 0.926432, 0.000000, 0.391221, 0.000000, 2.098096]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion', brightness_delta=16, contrast_range=(0.85, 1.15), saturation_range=(0.75, 1.25), hue_delta=9),
    dict(type='PackSegInputs', meta_keys=_meta_keys)
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs', meta_keys=_meta_keys),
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
        domain_filter=0,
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
        domain_filter=0,
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=val_pipeline
    )
)

val_evaluator = dict(
    type='UVDDIoUMetric',
    ignore_index=ignore_index,
    num_classes=num_classes,
)

test_dataloader = val_dataloader
test_evaluator = val_evaluator
test_pipeline = val_pipeline

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        size=crop_size,
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=0,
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
            checkpoint=pretrained
        )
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
                class_weight=class_weight,
            ),
            dict(
                type='DiceLoss',
                loss_weight=0.2,
                ignore_index=ignore_index,
            ),
            dict(
                type='SafeFocalLoss',
                loss_weight=0.1,
                gamma=2.0,
                class_weight=class_weight,
                ignore_index=ignore_index,
            ),
            dict(
                type='LovaszLoss',
                loss_weight=0.2,
                reduction='none',
            ),
            dict(
                type='SegBoundaryLoss',
                boundary_width=3,
                loss_weight=0.1,
                ignore_index=0,
                hard_threshold=0.5,
                gamma=2.0,
            )
        ]
    ),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=128,
        in_index=1,
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        num_classes=num_classes,
        ignore_index=ignore_index,
        loss_decode=[
            dict(
                type='CrossEntropyLoss',
                use_sigmoid=False,
                class_weight=class_weight,
                loss_weight=0.4,
            ),
            dict(
                type='SmallRegionDiceLoss',
                rare_classes=(8,),
                patch_size=128,
                max_patches=4,
                loss_weight=0.1,
                ignore_index=ignore_index,
            )
        ]
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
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
    dict(type='PolyLR', power=1.0, eta_min=1e-6, by_epoch=True, begin=5, end=32),
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=24,
    val_interval=1,
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=1,
        save_last=True,
        save_optimizer=True,
        save_best='uvdd/mIoU',
        save_param_scheduler=True,
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'),
)

half_momentum = round(0.5 ** (1 / ((3500 + batch_size - 1) // batch_size)), 6)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExponentialMovingAverage',
        momentum=half_momentum,
        priority='ABOVE_NORMAL'
    ),
    dict(
        type='MetricsRecorderHook',
        json_path=metrics,
        keep_line=60.0,
        stop_miou=96.0
    )
]

default_scope = 'mmseg'

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(
        mp_start_method='fork',
        opencv_num_threads=0,
    ),
    dist_cfg=dict(backend='nccl'),
)

vis_backends = [dict(type='LocalVisBackend')]

visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer',
)

log_processor = dict(by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
