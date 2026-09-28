num_classes = 9
ignore_index = 0
crop_size = (1024, 1024)

norm_cfg = dict(
    type='SyncBN', 
    requires_grad=True
)

val_pipeline = [
    dict(
        type='LoadImageFromFile'
    ),
    dict(
        type='Resize', 
        scale=(1024, 1024), 
        keep_ratio=False
    ),
    dict(
        type='Normalize', 
        mean=[123.675, 116.28, 103.53], 
        std=[58.395, 57.12, 57.375], 
        to_rgb=True
    ),
    dict(
        type='PackSegInputs'
    )
]

model = dict(
    type='DPSFUPNet',
    domain=dict(
        type='LightweightDomainModel',
        domain_class_weight=[0.5, 0.5],
        label_smoothing=0.1,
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
            type='ResNet18Backbone',
            pretrained=True,
            out_channels=512
        ),
        decode_head=dict(
            type='DomainClsHead',
            in_channels=512,
            num_domains=2,
            dropout_ratio=0.5
        )
    ),
    uvdd=dict(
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
            type='SwinTransformer',
            pretrain_img_size=224,
            in_channels=3,
            embed_dims=192,
            patch_size=4,
            window_size=7,
            mlp_ratio=4,
            depths=(2, 2, 18, 2),
            num_heads=(6, 12, 24, 48),
            strides=(4, 2, 2, 2),
            out_indices=(0, 1, 2, 3),
            qkv_bias=True,
            qk_scale=None,
            patch_norm=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.15,
            use_abs_pos_embed=False,
            act_cfg=dict(type='GELU'),
            norm_cfg=dict(type='LN'),
            with_cp=True,
            init_cfg=None
        ),
        decode_head=dict(
            type='UPerHead',
            in_channels=[192, 384, 768, 1536],
            in_index=[0, 1, 2, 3],
            pool_scales=(1, 2, 3, 6),
            channels=512,
            dropout_ratio=0.1,
            num_classes=9,
            norm_cfg=norm_cfg,
            align_corners=False,
            ignore_index=0
        ),
        auxiliary_head=None,
        train_cfg=None,
        test_cfg=dict(mode='whole')
    ),
    loveda=dict(
        type='DDPMSegFormer',
        ddpm_timestep=[50, 100],
        suppress_weight=0.0,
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
            norm_groups=32,
            channel_mults=[1, 2, 4, 8, 8],
            image_size=256,
            attn_res=[16],
            res_blocks=2,
            dropout=0.0,
            with_noise_level_emb=True,
            n_timestep=2000,
            checkpoint=None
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
            init_cfg=None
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
            num_classes=9,
            norm_cfg=norm_cfg,
            align_corners=False,
            ignore_index=0
        ),
        auxiliary_head=None,
        train_cfg=None,
        test_cfg=dict(mode='whole')
    )
)
