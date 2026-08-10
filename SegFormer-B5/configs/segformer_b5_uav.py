dataset_type = 'UAVDataset'
data_root = '/root/autodl-tmp/UavSemanticSegmentation/dataset/format/'

crop_size = (1024, 1024)

import numpy as np
from torch.utils.data import Sampler

class BalancedSampler(Sampler):
    def __init__(self, dataset, target_classes=(5,7,8), repeat=2, seed=42):
        self.dataset = dataset
        self.repeat = repeat
        self.seed = seed
        self.epoch = 0

        img_dir = os.path.join(dataset.data_root, dataset.data_prefix['img_path'])
        mask_dir = os.path.join(dataset.data_root, dataset.data_prefix['seg_map_path'])

        fnames = sorted(os.listdir(img_dir))
        self.indices = []

        for i, fn in enumerate(fnames):
            m = np.array(Image.open(os.path.join(mask_dir, fn)))
            self.indices.append(i)
            if any(c in m for c in target_classes):
                for _ in range(repeat - 1): 
                    self.indices.append(i)

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        return iter(rng.permutation(self.indices).tolist())

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

train_pipeline = [
    dict(
        type='LoadImageFromFile'
    ),
    dict(
        type='LoadAnnotations'
    ),
    dict(
        type='RandomResize',
        scale=(1024, 1024),
        ratio_range=(0.75, 1.5),
        keep_ratio=True
    ),
    dict(
        type='RandomCrop', 
        crop_size=crop_size, 
        cat_max_ratio=0.75
    ),
    dict(
        type='RandomFlip', 
        prob=0.5
    ),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=32,
        contrast_range=(0.5, 1.5),
        saturation_range=(0.5, 1.5),
        hue_delta=18
    ),
    dict(
        type='GaussianBlur', 
        blur_limit=(3,7), 
        p=noise_p
    ),
    dict(
        type='RandomNoise', 
        noise_type='gaussian', 
        p=noise_p
    ),
    dict(
        type='PackSegInputs'
    )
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
            ]
        ]
    ),
    dict(
        type='PackSegInputs'
    )
]

train_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(
        type='BalancedSampler', 
        target_classes=[5,7,8], 
        repeat=2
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

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator

norm_cfg = dict(type='SyncBN', requires_grad=True)

import json
class_weight = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/labels.json"))["WEIGHTS"]

try:
    _st = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/state.json"))
    _l = (_st.get("SF5",{}).get("checkpoints",{}) or {}).get("last",{}) or {}
    _m = _l.get("mIoU",0) if isinstance(_l,dict) else 0
except: 
    _m = 0

noise_p = 0.3 if _m > 67 else (0.2 if _m > 50 else 0.15)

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
        loss_decode=[
            dict(
                type='CrossEntropyLoss', 
                use_sigmoid=False, 
                loss_weight=0.5,
                class_weight=class_weight, 
                avg_non_ignore=True, 
                label_smoothing=0.1
            ),
            dict(
                type='DiceLoss', 
                loss_weight=0.3, 
                ignore_index=0
            ),
            dict(
                type='FocalLoss', 
                use_sigmoid=False, 
                loss_weight=0.2, 
                gamma=2.0,
                class_weight=class_weight, 
                avg_non_ignore=True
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
        lr=0.0001,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    ),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.0),
            'norm': dict(decay_mult=0.0),
            'head': dict(lr_mult=10.0),
        },
    ),
    clip_grad=dict(max_norm=1.0)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='CosineAnnealingLR', eta_min=0, begin=1500, end=450000, by_epoch=False),
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=64, val_interval=8)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

custom_hooks = [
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
        max_keep_ckpts=2, 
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
