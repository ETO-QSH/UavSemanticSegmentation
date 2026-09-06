_meta_keys = (
    'img_path',
    'seg_map_path',
    'domain',
    'domain_name',
    'ori_shape',
    'img_shape',
    'pad_shape',
    'scale_factor',
    'flip',
    'flip_direction',
)
batch_size = 4
class_weight = [
    0.0,
    0.5254,
    0.5633,
    1.1467,
    2.0048,
    0.0,
    0.3504,
    0.0,
    10.3467,
]
crop_size = (
    1024,
    1024,
)
custom_hooks = [
    dict(
        ema_type='ExponentialMovingAverage',
        momentum=0.999381,
        priority='ABOVE_NORMAL',
        type='EMAHook'),
    dict(
        json_path='../../unl_uvdd_metrics.json',
        keep_line=60.0,
        stop_miou=90.0,
        type='MetricsRecorderHook'),
]
default_hooks = dict(
    checkpoint=dict(
        interval=1,
        max_keep_ckpts=2,
        save_best='uvdd/mIoU',
        save_last=True,
        save_optimizer=True,
        save_param_scheduler=True,
        type='CheckpointHook'),
    logger=dict(interval=200, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook'))
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
half_momentum = 0.999381
ignore_index = 0
json_path = 'QuadHead/domain_labels.json'
load_from = 'DDPM-SegFormer/work_dirs/ddpm_sf5_loveda/best_loveda_mIoU_epoch_10.pth'
log_level = 'INFO'
log_processor = dict(by_epoch=True)
model = dict(
    auxiliary_head=dict(
        align_corners=False,
        channels=256,
        concat_input=False,
        dropout_ratio=0.1,
        ignore_index=0,
        in_channels=768,
        in_index=2,
        loss_decode=dict(
            class_weight=[
                0.0,
                0.5254,
                0.5633,
                1.1467,
                2.0048,
                0.0,
                0.3504,
                0.0,
                10.3467,
            ],
            loss_weight=0.4,
            type='CrossEntropyLoss',
            use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='SyncBN'),
        num_classes=9,
        num_convs=1,
        type='FCNHead'),
    backbone=dict(
        act_cfg=dict(type='GELU'),
        attn_drop_rate=0.0,
        depths=(
            2,
            2,
            18,
            2,
        ),
        drop_path_rate=0.15,
        drop_rate=0.0,
        embed_dims=192,
        in_channels=3,
        init_cfg=dict(
            checkpoint='pretrain/swin_large_backbone.pth', type='Pretrained'),
        mlp_ratio=4,
        norm_cfg=dict(type='LN'),
        num_heads=(
            6,
            12,
            24,
            48,
        ),
        out_indices=(
            0,
            1,
            2,
            3,
        ),
        patch_norm=True,
        patch_size=4,
        pretrain_img_size=224,
        qk_scale=None,
        qkv_bias=True,
        strides=(
            4,
            2,
            2,
            2,
        ),
        type='SwinTransformer',
        use_abs_pos_embed=False,
        window_size=7,
        with_cp=True),
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_val=0,
        seg_pad_val=0,
        size=(
            1024,
            1024,
        ),
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='SegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        channels=512,
        dropout_ratio=0.1,
        ignore_index=0,
        in_channels=[
            192,
            384,
            768,
            1536,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        loss_decode=[
            dict(
                class_weight=[
                    0.0,
                    0.5254,
                    0.5633,
                    1.1467,
                    2.0048,
                    0.0,
                    0.3504,
                    0.0,
                    10.3467,
                ],
                loss_weight=0.3,
                type='CrossEntropyLoss',
                use_sigmoid=False),
            dict(ignore_index=0, loss_weight=0.15, type='DiceLoss'),
            dict(
                class_weight=[
                    0.0,
                    0.5254,
                    0.5633,
                    1.1467,
                    2.0048,
                    0.0,
                    0.3504,
                    0.0,
                    10.3467,
                ],
                gamma=2.0,
                ignore_index=0,
                loss_weight=0.1,
                type='SafeFocalLoss'),
            dict(loss_weight=0.3, reduction='none', type='LovaszLoss'),
            dict(
                boundary_width=1,
                gamma=2.0,
                hard_threshold=0.5,
                ignore_index=0,
                loss_weight=0.15,
                type='SegBoundaryLoss'),
        ],
        norm_cfg=dict(requires_grad=True, type='SyncBN'),
        num_classes=9,
        pool_scales=(
            1,
            2,
            3,
            6,
        ),
        type='UPerHead'),
    test_cfg=dict(mode='whole'),
    train_cfg=dict(),
    type='EncoderDecoder')
norm_cfg = dict(requires_grad=True, type='SyncBN')
num_classes = 9
optim_wrapper = dict(
    clip_grad=dict(max_norm=1.0),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ), lr=0.0001, type='AdamW', weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            absolute_pos_embed=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0),
            norm=dict(decay_mult=0.0),
            relative_position_bias_table=dict(decay_mult=0.0))),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=True,
        end=5,
        start_factor=0.1111111111111111,
        type='LinearLR'),
    dict(begin=5, by_epoch=True, end=32, eta_min=1e-06, type='PolyLR'),
]
resume = False
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=4,
    dataset=dict(
        data_prefix=dict(img_path='.', seg_map_path='.'),
        data_root='.',
        domain_filter=0,
        json_path='QuadHead/domain_labels.json',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(keep_ratio=False, scale=(
                1024,
                1024,
            ), type='Resize'),
            dict(
                meta_keys=(
                    'img_path',
                    'seg_map_path',
                    'domain',
                    'domain_name',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'scale_factor',
                    'flip',
                    'flip_direction',
                ),
                type='PackSegInputs'),
        ],
        split='val',
        type='UAVDatasetWithDomain'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    boundary_width=1,
    class_names=[
        'ignore',
        'background',
        'building',
        'road',
        'water',
        'barren',
        'vegetation',
        'agricultural',
        'vehicle',
    ],
    ignore_index=0,
    num_classes=9,
    output_dir='QuadHead/error_analysis',
    type='ErrorAnalysisMetric')
train_cfg = dict(max_epochs=32, type='EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        data_prefix=dict(img_path='.', seg_map_path='.'),
        data_root='.',
        domain_filter=0,
        json_path='QuadHead/domain_labels.json',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(
                keep_ratio=True,
                ratio_range=(
                    0.8,
                    1.25,
                ),
                scale=(
                    1024,
                    1024,
                ),
                type='RandomResize'),
            dict(
                cat_max_ratio=1.0, crop_size=(
                    1024,
                    1024,
                ), type='RandomCrop'),
            dict(direction='horizontal', prob=0.5, type='RandomFlip'),
            dict(direction='vertical', prob=0.5, type='RandomFlip'),
            dict(
                brightness_delta=12,
                contrast_range=(
                    0.85,
                    1.15,
                ),
                hue_delta=9,
                saturation_range=(
                    0.75,
                    1.25,
                ),
                type='PhotoMetricDistortion'),
            dict(
                meta_keys=(
                    'img_path',
                    'seg_map_path',
                    'domain',
                    'domain_name',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'scale_factor',
                    'flip',
                    'flip_direction',
                ),
                type='PackSegInputs'),
        ],
        split='test',
        type='UAVDatasetWithDomain'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='DefaultSampler'))
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        keep_ratio=True,
        ratio_range=(
            0.8,
            1.25,
        ),
        scale=(
            1024,
            1024,
        ),
        type='RandomResize'),
    dict(cat_max_ratio=1.0, crop_size=(
        1024,
        1024,
    ), type='RandomCrop'),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(direction='vertical', prob=0.5, type='RandomFlip'),
    dict(
        brightness_delta=12,
        contrast_range=(
            0.85,
            1.15,
        ),
        hue_delta=9,
        saturation_range=(
            0.75,
            1.25,
        ),
        type='PhotoMetricDistortion'),
    dict(
        meta_keys=(
            'img_path',
            'seg_map_path',
            'domain',
            'domain_name',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'scale_factor',
            'flip',
            'flip_direction',
        ),
        type='PackSegInputs'),
]
tta_model = dict(
    tta_cfg=dict(flip_direction=[
        'horizontal',
        'vertical',
        'diagonal',
    ]),
    type='SegTTAModel')
tta_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(keep_ratio=False, scale=(
        1024,
        1024,
    ), type='Resize'),
    dict(
        meta_keys=(
            'img_path',
            'seg_map_path',
            'domain',
            'domain_name',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'scale_factor',
            'flip',
            'flip_direction',
        ),
        type='PackSegInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=4,
    dataset=dict(
        data_prefix=dict(img_path='.', seg_map_path='.'),
        data_root='.',
        domain_filter=0,
        json_path='QuadHead/domain_labels.json',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(keep_ratio=False, scale=(
                1024,
                1024,
            ), type='Resize'),
            dict(
                meta_keys=(
                    'img_path',
                    'seg_map_path',
                    'domain',
                    'domain_name',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'scale_factor',
                    'flip',
                    'flip_direction',
                ),
                type='PackSegInputs'),
        ],
        split='val',
        type='UAVDatasetWithDomain'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(ignore_index=0, num_classes=9, type='UVDDIoUMetric')
val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(keep_ratio=False, scale=(
        1024,
        1024,
    ), type='Resize'),
    dict(
        meta_keys=(
            'img_path',
            'seg_map_path',
            'domain',
            'domain_name',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'scale_factor',
            'flip',
            'flip_direction',
        ),
        type='PackSegInputs'),
]
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
    ])
work_dir = 'QuadHead/error_analysis'
