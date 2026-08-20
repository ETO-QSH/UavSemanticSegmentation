import json

class_weight = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/labels.json"))["WEIGHTS"]
_state = json.load(open("/root/autodl-tmp/UavSemanticSegmentation/metrics/state.json"))

try:
    _miou = 0
    for _s in ["C", "B", "A"]:
        _models = (_state.get("M2F", {}).get(_s, {}) or {}).get("Models", {}) or {}
        if _models:
            _last_key = max(_models.keys(), key=int)
            _miou = _models[_last_key].get("miou", 0)
            break
except: 
    pass

noise_p = 0.3 if _miou > 67 else (0.2 if _miou > 50 else 0.15)

custom_imports = dict(
    imports=['mmdet.models'], 
    allow_failed_imports=False
)

dataset_type = 'UAVDataset'
data_root = '/root/autodl-tmp/UavSemanticSegmentation/dataset/format/'
crop_size = (1024, 1024)

train_pipeline = [
    dict(type='LoadImageFromFile'), 
    dict(type='LoadAnnotations'),
    dict(type='RandomResize', scale=(1024, 1024), ratio_range=(0.75, 1.5), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='Albu', transforms=[dict(type='RandomRotate90', p=1.0)]),
    dict(type='PhotoMetricDistortion'),
    dict(type='Albu', transforms=[
        dict(type='GaussianBlur', blur_limit=(5, 15), p=noise_p),
        dict(type='GaussNoise', var_limit=(25.0, 75.0), p=noise_p),
    ]),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'), 
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations'), 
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
        pipeline=train_pipeline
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

backbone_Swin = dict(
    type='SwinTransformer',
    init_cfg=dict(
        type='Pretrained', 
        checkpoint='/root/autodl-tmp/UavSemanticSegmentation/pretrain/swin_large_mmseg.pth'
    ),
    embed_dims=192, 
    depths=[2, 2, 18, 2], 
    num_heads=[6, 12, 24, 48], 
    window_size=12,
    mlp_ratio=4, 
    qkv_bias=True, 
    qk_scale=None, 
    drop_rate=0.0, 
    attn_drop_rate=0.0,
    drop_path_rate=0.33, 
    patch_norm=True, 
    out_indices=(0, 1, 2, 3)
)

backbone_ConvNeXt = dict(
    type='ConvNeXt',
    init_cfg=dict(
        type='Pretrained', 
        checkpoint='/root/autodl-tmp/UavSemanticSegmentation/pretrain/convnext_large_mmseg.pth'
    ),
    arch='large',
    out_indices=(0, 1, 2, 3),
    drop_path_rate=0.33,
    gap_before_final_norm=False
)

model = dict(
    type='EncoderDecoder',
    backbone=backbone_Swin,
    data_preprocessor=dict(
        type='SegDataPreProcessor', 
        mean=[123.675, 116.28, 103.53], 
        std=[58.395, 57.12, 57.375],
        size=crop_size, 
        bgr_to_rgb=True, 
        pad_val=0, 
        seg_pad_val=0
    ),
    decode_head=dict(
        type='Mask2FormerHead',
        in_channels=[192, 384, 768, 1536],
        feat_channels=256, 
        out_channels=256,
        num_classes=9, 
        ignore_index=0,
        num_queries=100, 
        num_transformer_feat_level=3, 
        align_corners=False,
        pixel_decoder=dict(
            type='mmdet.MSDeformAttnPixelDecoder', 
            num_outs=3,
            norm_cfg=dict(
                type='GN', 
                num_groups=32
            ), 
            act_cfg=dict(
                type='ReLU'
            ),
            encoder=dict(
                num_layers=6, 
                layer_cfg=dict(
                    self_attn_cfg=dict(
                        embed_dims=256, 
                        num_heads=8, 
                        num_levels=3, 
                        num_points=4, 
                        dropout=0.0, 
                        batch_first=True
                    ),
                    ffn_cfg=dict(
                        embed_dims=256, 
                        feedforward_channels=1024, 
                        num_fcs=2, 
                        ffn_drop=0.0, 
                        act_cfg=dict(
                            type='ReLU', 
                            inplace=True
                        )
                    )
                )
            ),
            positional_encoding=dict(
                num_feats=128, 
                normalize=True
            )
        ),
        enforce_decoder_input_project=False,
        positional_encoding=dict(
            num_feats=128, 
            normalize=True
        ),
        transformer_decoder=dict(
            return_intermediate=True, 
            num_layers=9, 
            layer_cfg=dict(
                self_attn_cfg=dict(
                    embed_dims=256, 
                    num_heads=8, 
                    attn_drop=0.0, 
                    proj_drop=0.0, 
                    batch_first=True
                ),
                cross_attn_cfg=dict(
                    embed_dims=256, 
                    num_heads=8, 
                    attn_drop=0.0, 
                    proj_drop=0.0,
                    batch_first=True
                ),
                ffn_cfg=dict(
                    embed_dims=256, 
                    feedforward_channels=2048, 
                    num_fcs=2, 
                    ffn_drop=0.0, 
                    act_cfg=dict(
                        type='ReLU', 
                        inplace=True
                    ),
                    add_identity=True
                )
            )
        ),
        loss_cls=dict(
            type='mmdet.FocalLoss', 
            use_sigmoid=False, 
            loss_weight=0.5, 
            gamma=2.0, 
            reduction='mean', 
            class_weight=class_weight
        ),
        loss_mask=dict(
            type='mmdet.CrossEntropyLoss', 
            use_sigmoid=True, 
            reduction='mean', 
            loss_weight=3.0
        ),
        loss_dice=dict(
            type='mmdet.DiceLoss', 
            use_sigmoid=True, 
            activate=True, 
            reduction='mean', 
            naive_dice=True, 
            eps=1.0, 
            loss_weight=3.0
        ),
        train_cfg=dict(
            num_points=12544, 
            oversample_ratio=10.0, 
            importance_sample_ratio=0.85,
            assigner=dict(
                type='mmdet.HungarianAssigner', 
                match_costs=[
                    dict(type='mmdet.ClassificationCost', weight=2.0),
                    dict(type='mmdet.CrossEntropyLossCost', weight=5.0, use_sigmoid=True),
                    dict(type='mmdet.DiceCost', weight=5.0, pred_act=True, eps=1.0)
                ]
            ),
            sampler=dict(
                type='mmdet.MaskPseudoSampler'
            )
        )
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
        weight_decay=0.05, 
        eps=1e-8, 
        betas=(0.9, 0.999)
    ),
    clip_grad=dict(
        max_norm=35, 
        norm_type=2
    ), 
    paramwise_cfg=dict(
        custom_keys=dict(
            norm=dict(
                decay_mult=0.0
            )
        )
    )
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='CosineAnnealingLR', eta_min=0, begin=1500, end=500000, by_epoch=False),
]

train_cfg = dict(
    type='EpochBasedTrainLoop', 
    max_epochs=64, 
    val_interval=4
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

custom_hooks = [
    dict(type='EMAHook', ema_type='ExponentialMovingAverage', momentum=0.0001, priority='ABOVE_NORMAL')
]

default_hooks = dict(
    timer=dict(
        type='IterTimerHook'
    ), 
    logger=dict(
        type='LoggerHook', interval=1486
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

log_processor = dict(by_epoch=True)
log_level = 'INFO'
load_from = None
resume = False
