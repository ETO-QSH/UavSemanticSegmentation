# Domain Classification Config - ResNet18 Pretrained, 1024x1024, 50 epochs
# Target: 99.5%+ accuracy on UVDD vs LoveDA domain classification

# ========== 路径 ==========
json_path = 'QuadHead/domain_labels.json'

# ========== 基础设置 ==========
crop_size = (1024, 1024)
num_domains = 2

# 类别权重：sqrt反比（更温和，避免压制UVDD梯度）
# UVDD 4474, LoveDA 2522, total 6996
import math
w_uvdd = math.sqrt(1.0 / 4474)
w_loveda = math.sqrt(1.0 / 2522)
total_w = w_uvdd + w_loveda
domain_class_weight = [w_uvdd / total_w, w_loveda / total_w]
# 结果约 [0.428, 0.572]

# ========== 强数据增强（接近完美需要更强的泛化） ==========
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(1024, 1024), ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.0),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.3, 1.7),
        saturation_range=(0.3, 1.7),
        hue_delta=18,
    ),
    dict(type='PackSegInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=crop_size, keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

# ========== DataLoader ==========
train_dataloader = dict(
    batch_size=4,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='DomainDataset',
        json_path=json_path,
        split='test',  # 6996张训练
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=4,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='DomainDataset',
        json_path=json_path,
        split='val',
        pipeline=val_pipeline,
    )
)

test_dataloader = val_dataloader

# ========== Evaluator ==========
val_evaluator = dict(type='DomainAccuracy')
test_evaluator = val_evaluator

# ========== Model ==========
model = dict(
    type='LightweightDomainModel',
    domain_class_weight=domain_class_weight,
    label_smoothing=0.1,  # Label Smoothing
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
        type='ResNet18Backbone',
        pretrained=True,
        out_channels=512,
    ),
    decode_head=dict(
        type='DomainClsHead',
        in_channels=512,
        num_domains=2,
        dropout_ratio=0.5,  # 更强的正则化
    ),
)

# ========== Optimizer（分层学习率） ==========
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-3, betas=(0.9, 0.999), weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),  # backbone 用 1e-4
            'decode_head': dict(lr_mult=1.0),  # head 用 1e-3
        }
    ),
    clip_grad=dict(max_norm=1.0)
)

# ========== Scheduler ==========
param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=True, begin=0, end=5),
    dict(type='CosineAnnealingLR', eta_min=1e-6, by_epoch=True, begin=3, end=32),
]

# ========== Training Loop ==========
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=32, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ========== Hooks ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=250),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=10,
        save_best='domain/score',
        save_last=True,
        rule='greater',
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExponentialMovingAverage',
        momentum=0.0002,
        priority='ABOVE_NORMAL'
    ),
    dict(
        type='DomainMetricsLogger',
        json_path='QuadHead/domain_metrics.json',
    ),
]

# ========== Runtime ==========
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

log_processor = dict(by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False