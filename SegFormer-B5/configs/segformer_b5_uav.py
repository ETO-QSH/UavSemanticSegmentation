import json

class_weight = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/labels.json"))["WEIGHTS"]
_state = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/state.json"))

_current_stage = "A"
for m in ["SF5", "M2F"]:
    if m in _state:
        for s in ["C3", "C2", "C1", "B", "A"]:
            if s in _state[m] and not _state[m][s]["Status"].get("train", False):
                _current_stage = s
                break
        break

lr_sf = 1e-4 / 9

if _current_stage == "A":
    _lr = lr_sf * 9
    _eta_min = lr_sf * 3
    _warmup = 3
    _max_epochs = 32
    _paramwise = {
        'pos_block': dict(decay_mult=0.0),
        'norm': dict(decay_mult=0.0),
        'head': dict(lr_mult=10.0),
    }

elif _current_stage == "B":
    _lr = lr_sf * 6
    _eta_min = lr_sf * 2
    _warmup = 2
    _max_epochs = 16
    _paramwise = {
        'pos_block': dict(decay_mult=0.0),
        'norm': dict(decay_mult=0.0),
        'head': dict(lr_mult=10.0),
    }

elif _current_stage in ["C1", "C2", "C3"]:
    _lr = lr_sf * 3
    _eta_min = lr_sf * 1
    _warmup = 1
    _max_epochs = 16
    _paramwise = {
        'pos_block': dict(decay_mult=0.0),
        'norm': dict(decay_mult=0.0),
        'backbone': dict(lr_mult=0.1),
        'head': dict(lr_mult=1.0),
    }

try:
    _miou = 0
    for _s in ["C3", "C2", "C1", "B", "A"]:
        _models = (_state.get("SF5", {}).get(_s, {}) or {}).get("Models", {}) or {}
        if _models:
            _last_key = max(_models.keys(), key=int)
            _miou = _models[_last_key].get("miou", 0)
            break
except: 
    pass

noise_p = 0.20 if _miou > 67 else (0.15 if _miou > 50 else 0.10)

dataset_type = 'UAVDataset'
data_root = '/root/autodl-tmp/UavSemanticSegmentation/dataset/format/'

crop_size = (1024, 1024)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(1024, 1024), ratio_range=(0.75, 1.25), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='Albu', transforms=[dict(type='RandomRotate90', p=1.0)]),
    dict(
        type='PhotoMetricDistortion', brightness_delta=32, 
        contrast_range=(0.5, 1.5), saturation_range=(0.5, 1.5), hue_delta=18
    ),
    dict(type='Albu', transforms=[
        dict(type='GaussianBlur', blur_limit=(1, 5), p=noise_p),
        dict(type='GaussNoise', var_limit=(5, 25), p=noise_p),
    ]),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

tta_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='TestTimeAug',
        transforms=[
            [
                dict(type='Resize', scale_factor=s, keep_ratio=True) for s in [0.75, 1.0, 1.25]
            ],
            [
                dict(type='RandomFlip', prob=0.0, direction='horizontal'),
                dict(type='RandomFlip', prob=1.0, direction='horizontal')
            ],
            [
                dict(type='RandomFlip', prob=0.0, direction='vertical'),
                dict(type='RandomFlip', prob=1.0, direction='vertical')
            ]
        ]
    ),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='DefaultSampler', 
        shuffle=True
    ),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='img_dir/train', 
            seg_map_path='ann_dir/train'
        ),
        pipeline=train_pipeline,
    )
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='DefaultSampler', 
        shuffle=False
    ),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='img_dir/val', 
            seg_map_path='ann_dir/val'
        ),
        pipeline=test_pipeline
    )
)

test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'], ignore_index=0)
test_evaluator = val_evaluator

norm_cfg = dict(type='SyncBN', requires_grad=True)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        size=crop_size,
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=0
    ),
    backbone=dict(
        init_cfg=dict(
            type='Pretrained', 
            checkpoint='/root/autodl-tmp/UavSemanticSegmentation/pretrain/mit_b5_backbone.pth'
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
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=9,
        norm_cfg=norm_cfg,
        align_corners=False,
        ignore_index=0, 
        loss_decode=[
            dict(
                type='CrossEntropyLoss', 
                use_sigmoid=False, 
                loss_weight=0.5,
                class_weight=class_weight
            ),
            dict(
                type='DiceLoss', 
                loss_weight=0.3, 
                ignore_index=0
            ),
            dict(
                type='SafeFocalLoss',
                loss_weight=0.05,
                gamma=2.0,
                class_weight=None,
                ignore_index=0
            ),
            dict(
                type='LovaszLoss', 
                loss_weight=0.1, 
                reduction='none'
            )
        ]
    ),
    train_cfg=dict(),
    test_cfg=dict(
        mode='whole'
    )
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=_lr,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(custom_keys=_paramwise),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1/9,
        by_epoch=True,
        begin=0,
        end=_warmup,
    ),
    dict(
        type='CosineAnnealingLR',
        eta_min=_eta_min,
        by_epoch=True,
        begin=_warmup,
        end=_max_epochs,
    ),
]

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=_max_epochs,
    val_interval=4
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

custom_hooks = [] if _current_stage in ["C1", "C2", "C3"] else [
    dict(
        type='EMAHook', 
        ema_type='ExponentialMovingAverage', 
        momentum=0.0001, 
        priority='ABOVE_NORMAL'
    )
]

default_hooks = dict(
    timer=dict(
        type='IterTimerHook'
    ),
    logger=dict(
        type='LoggerHook', 
        interval=1486
    ),
    param_scheduler=dict(
        type='ParamSchedulerHook'
    ),
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1, 
        max_keep_ckpts=4, 
        save_best='mIoU', 
        save_last=True
    ),
    sampler_seed=dict(
        type='DistSamplerSeedHook'
    ),
    visualization=dict(
        type='SegVisualizationHook'
    )
)

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(
        mp_start_method='fork', 
        opencv_num_threads=0
    ),
    dist_cfg=dict(
        backend='nccl'
    )
)

vis_backends = [
    dict(type='LocalVisBackend')
]

visualizer = dict(
    type='SegLocalVisualizer', 
    vis_backends=vis_backends, 
    name='visualizer'
)

tta_model = dict(type='SegTTAModel')
log_processor = dict(by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
