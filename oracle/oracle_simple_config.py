# Oracle Dual Head Segmentation - Simple Config
# 基于 simple_config.py 模板

# ========== 路径 ==========
json_path = '/root/autodl-tmp/UavSemanticSegmentation/domain/domain_labels.json'

# ========== 基础设置 ==========
crop_size = (1024, 1024)
num_classes = 9
ignore_index = 0
norm_cfg = dict(type='SyncBN', requires_grad=True)

# ========== Pipeline ==========
_meta_keys = (
    'img_path', 'seg_map_path', 'domain', 'domain_name',
    'ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 'flip', 'flip_direction'
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs', meta_keys=_meta_keys),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs', meta_keys=_meta_keys),
]

# ========== DataLoader ==========
train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split='test',
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='UAVDatasetWithDomain',
        json_path=json_path,
        split='val',
        data_root='.',
        data_prefix=dict(img_path='.', seg_map_path='.'),
        pipeline=val_pipeline,
    )
)

test_dataloader = val_dataloader

# ========== Evaluator ==========
val_evaluator = dict(
    type='OracleIoUMetric',
    ignore_index=ignore_index,
    num_classes=num_classes,
)
test_evaluator = val_evaluator

# ========== Head 配置 ==========
_head_cfg = dict(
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
            loss_weight=0.5,
            class_weight=None,
        ),
        dict(
            type='DiceLoss',
            loss_weight=0.3,
            ignore_index=ignore_index,
        ),
        dict(
            type='SafeFocalLoss',
            loss_weight=0.05,
            gamma=2.0,
            class_weight=None,
            ignore_index=ignore_index,
        ),
        dict(
            type='LovaszLoss',
            loss_weight=0.1,
            reduction='none',
        ),
    ],
)

# ========== Model ==========
model = dict(
    type='OracleDualHeadModel',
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
        drop_path_rate=0.15,
    ),
    head_uav=_head_cfg,
    head_loveda=_head_cfg,
    # 关键：MMSeg 的 BaseDecodeHead.loss() 和 predict() 需要 train_cfg / test_cfg
    train_cfg=dict(),
    test_cfg=dict(mode='whole'),
)

# ========== Optimizer ==========
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys=dict(
            pos_block=dict(decay_mult=0.0),
            norm=dict(decay_mult=0.0),
            head=dict(lr_mult=10.0),
        )
    ),
    clip_grad=dict(max_norm=1.0)
)

# ========== Scheduler ==========
param_scheduler = [
    dict(type='LinearLR', start_factor=1/9, by_epoch=True, begin=0, end=3),
    dict(type='CosineAnnealingLR', eta_min=1e-6, by_epoch=True, begin=3, end=16),
]

# ========== Training Loop ==========
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=16, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ========== Hooks ==========
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=-1,
        save_last=True,
        save_optimizer=False,
        save_param_scheduler=False,
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'),
)

custom_hooks = [
    dict(type='MetricsRecorderHook', json_path='metrics.json', keep_line=75.0, stop_miou=90.0)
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

load_from = None
log_processor = dict(by_epoch=True)
log_level = 'INFO'
resume = False