# Domain Classification Experiment Config
# 基于 SegFormer-B5 backbone，训练 Domain 二分类器
# 数据通过 JSON 文件加载，自动按 split 划分 train/val

custom_imports = dict(imports=['domain_experiment'], allow_failed_imports=False)

# ========== 数据路径 (请修改为你的实际路径) ==========
json_path = 'domain/domain_labels.json'

# ========== 基础设置 ==========
crop_size = (512, 512)
num_domains = 2

# ========== 数据增强 ==========
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(512, 512), ratio_range=(0.8, 1.2), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=1.0),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=16,
        contrast_range=(0.8, 1.2),
        saturation_range=(0.8, 1.2),
        hue_delta=9,
    ),
    dict(type='PackSegInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(512, 512), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

# ========== DataLoader ==========
# 注意：JSON 中 split="test" 对应 dataset/train/（训练集）
#       split="val"  对应 cheater/TestOrganized/（验证集）
train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='DomainDataset',
        json_path=json_path,
        split='test',  # dataset/train/ 作为训练数据
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='DomainDataset',
        json_path=json_path,
        split='val',  # cheater/TestOrganized/ 作为验证数据
        pipeline=val_pipeline,
    )
)

test_dataloader = val_dataloader

# ========== Evaluator ==========
val_evaluator = dict(type='DomainAccuracy')
test_evaluator = val_evaluator

# ========== Model ==========
model = dict(
    type='DomainClsModel',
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
        init_cfg=dict(
            type='Pretrained',
            checkpoint='pretrain/mit_b5_backbone.pth'
        ),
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
        drop_path_rate=0.1,
    ),
    decode_head=dict(
        type='DomainClsHead',
        in_channels=512,
        num_domains=2,
        dropout_ratio=0.1,
    ),
)

# ========== Optimizer ==========
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
            'decode_head': dict(lr_mult=10.0),
        }
    ),
    clip_grad=dict(max_norm=1.0)
)

# ========== Scheduler ==========
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=True,
        begin=0,
        end=1,
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=1e-6,
        by_epoch=True,
        begin=1,
        end=10,
    ),
]

# ========== Training Loop ==========
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=10,
    val_interval=2,
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ========== Hooks ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=3,
        save_best='domain/accuracy',
        save_last=True,
        rule='greater',
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
)

custom_hooks = [
    dict(
        type='EMAHook',
        ema_type='ExponentialMovingAverage',
        momentum=0.0001,
        priority='ABOVE_NORMAL'
    )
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