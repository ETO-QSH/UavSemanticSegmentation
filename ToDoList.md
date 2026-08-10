# 优化清单

## ✅ 已实现

| # | 优化项 | 说明 |
|---|--------|------|
| 1 | 预训练权重 | SF5: mit_b5_backbone.pth, M2F: swin_large_mmseg.pth |
| 2 | PhotoMetricDistortion | 色彩抖动, 亮度±32, 对比度 0.5~1.5, 饱和度/Hue |
| 3 | RandomFlip + RandomResize | 几何增强, ratio_range 收紧至 0.75~1.5 (防小目标缩消失) |
| 4 | CE + Dice + Focal + Lovász | SF5: CE(0.5)+Dice(0.3)+Focal(γ=2,0.2)+Lovász(0.1) |
| 5 | TTA batch 推理 | 3 尺度 × 2 翻转, 一次 GPU 前向 |
| 6 | class_weight 自动化 | analyze_data.py -> labels.json |
| 7 | 测试分布权重 | finetune_full.py: 推理 test-1 -> 算权重 -> 100% 全量 |
| 8 | AMP + CosineLR 64 epoch | lr=1e-4, CosineAnnealingLR 450K steps, end=450000 |
| 9 | EMA | EMAHook momentum=0.0001 (99.99% 历史保留) |
| 10 | Label Smoothing | CE Loss label_smoothing=0.1 |
| 11 | RandomBlur + RandomNoise | 自适应 p (0.15/0.2/0.3), 读 state.json mIoU 自动调 |
| 12 | 类别重采样 (SF5) | BalancedSampler: agricultural/barren/vehicle 2x |
| 13 | DropPath 上调 | SF5: 0.1→0.15, M2F: 0.3→0.33 |
| 14 | Sliding Window 推理 | 512 crop + 128 overlap, 默认开启 (不改训练) |
| 15 | FocalLoss cls | loss_cls: CE→FocalLoss(γ=2, weight=0.5) |
| 16 | mask/dice 权重下调 | loss_mask 5.0→3.0, loss_dice 5.0→3.0 |
| 17 | oversample + importance | oversample_ratio 3.0→10.0, importance 0.75→0.85 |
| 18 | ConvNeXt 替换 Swin | config 支持参数切换 backbone |

## 🟡 待考虑

| # | 优化项 | 预估 +mIoU | 说明 |
|---|--------|:---:|------|
| 19 | 增加 query 100→200 | 看 M2F mIoU 是否欠拟合 |
| 20 | 增加 decoder layer 9→12 | 看 d0~d8 loss 分布 |
| 21 | Boundary Loss | 道路/建筑边缘像素额外 loss |
| 22 | Test-Time Adaptation | 推理时 BN 自适应测试图 |
| 23 | CopyPaste | +1~2 | pipeline 加一行 CopyPaste |
| 24 | Class-wise 面积分析 | 配套 | 小目标 CopyPaste 优先, 大目标色彩抖动加强 |
| 25 | MixUp 增强 | 两张图+label 混合, 对抗 Domain Gap |
