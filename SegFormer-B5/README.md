# SegFormer-B5 无人机航拍图像语义分割

## 环境

- Python 3.12.5
- PyTorch 2.x + CUDA 11.8
- MMSegmentation 1.x

## 快速开始

### 1. 安装依赖
```bash
# 激活虚拟环境
.\venv\Scripts\Activate.ps1

# 安装 PyTorch (CUDA 11.8)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# 安装 MMSeg
pip install openmim
mim install mmengine mmcv mmsegmentation

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 准备数据
```bash
# 回到项目根目录，拆分训练集
cd ..
python scripts/split_data.py --ratio 0.15 --seed 42

# 分析数据分布
python scripts/analyze_data.py
```

### 3. 训练
```bash
python scripts/train.py --config configs/segformer_b5_uav.py --work-dir work_dirs/segformer_b5
```

### 4. 推理
```bash
python scripts/inference.py \
    --checkpoint work_dirs/segformer_b5/best_mIoU_iter_xxxxx.pth \
    --test-dir ../dataset/test-1/images \
    --output-dir results/test1 \
    --validate
```

### 5. 打包提交
```bash
# Windows PowerShell
Compress-Archive -Path results/test1/*.png -DestinationPath results/submission_test1.zip
```

## 目录结构
```
SegFormer-B5/
├── venv/                  # Python 虚拟环境
├── configs/
│   └── segformer_b5_uav.py   # MMSeg 配置
├── scripts/
│   ├── uav_dataset.py        # 自定义数据集注册
│   ├── train.py              # 训练脚本
│   └── inference.py          # 推理脚本
├── work_dirs/                # 训练输出 (checkpoints, logs)
├── results/                  # 预测结果
└── requirements.txt
```

## 模型说明

- **架构**: SegFormer-B5 (MixVisionTransformer backbone + SegformerHead)
- **预训练**: MIT ADE20K 公开权重
- **参数**: ~82M
- **显存**: batch_size=2 需约 ~10GB (1024x1024)
- **特点**: 分层 Transformer, 天然多尺度特征, 对域偏移鲁棒

## 关键优化

| 策略 | 说明 |
|------|------|
| Weighted CE + Dice Loss | 解决类别不平衡 |
| PhotoMetricDistortion | 色彩抖动对抗域偏移 |
| RandomResize (0.5-2.0x) | 多尺度训练 |
| class_weight | 基于数据分布的反比权重 |
