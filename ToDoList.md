# 优化清单

## ✅ 已实现

| # | 优化项 | 说明 |
|---|--------|------|
| 1 | 预训练权重 | SF5: mit_b5_backbone.pth, M2F: swin_large_mmseg.pth |
| 2 | PhotoMetricDistortion | 色彩抖动, 亮度±32, 对比度 0.5~1.5, 饱和度/Hue |
| 3 | RandomFlip + RandomResize | 几何增强, 缩放 0.5~2.0x |
| 4 | 加权 CE + Dice Loss | class_weight 按样本频率反比 |
| 5 | TTA batch 推理 | 3 尺度 × 2 翻转, 一次 GPU 前向 |
| 6 | class_weight 自动化 | analyze_data.py -> labels.json |
| 7 | 测试分布权重 | finetune_full.py: 推理 test-1 -> 算权重 -> 100% 全量 |
| 8 | AMP 动态 GradScaler | loss_scale='dynamic' |

---

## 🔴 P0 — 必做 (改动小, 收益大)

| # | 优化项 | 预估 +mIoU | 改动 |
|---|--------|:---:|------|
| 9 | Focal Loss | +2~3 | loss_cls 类型改成 FocalLoss, gamma=2 |
| 10 | CopyPaste | +1~2 | pipeline 加一行 CopyPaste |
| 11 | RandomBlur + RandomNoise | +0.5~1 | pipeline 加两行增强 |
| 12 | EMA (指数移动平均) | +0.5~1.5 | custom_hooks 加 EMAHook |
| 13 | Label Smoothing | +0.2~0.5 | CE Loss 加 label_smoothing=0.1 |

## 🟡 P1 — 推荐 (有效但需验证)

| # | 优化项 | 预估 +mIoU | 说明 |
|---|--------|:---:|------|
| 14 | Cosine LR | +0~0.5 | 替换 PolyLR, 避免后期 lr 过低 |
| 15 | OHEM | +0.5~1 | 只对高 loss 像素反向传播 |
| 16 | Lovász-Softmax Loss | +1~2 | 直接优化 mIoU 的凸代理 |
| 17 | DropPath 上调 0.3->0.5 | +0.5~1 | 需要更长训练 (30+ epoch), 配合 EMA 效果叠加 |

## 🟢 P2 — 看 M2F val 结果再定

| # | 优化项 | 说明 |
|---|--------|------|
| 18 | 增加 query 数 100->200 | 看 M2F mIoU 是否欠拟合 |
| 19 | 增加 decoder layer 9->12 | 看 d0~d8 loss 分布是否均匀 |
| 20 | ConvNeXt-L 替换 Swin | 看农田/车辆 IoU 是否低于预期, 提升纹理敏感度 |
