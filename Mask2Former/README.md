# Mask2Former 无人机航拍图像语义分割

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
# 回到项目根目录，拆分训练集 (如果还没做)
cd ..
python scripts/split_data.py --ratio 0.15 --seed 42

# 分析数据分布
python scripts/analyze_data.py
```

### 3. 训练
```bash
python scripts/train.py --config configs/mask2former_swin_l_uav.py --work-dir work_dirs/mask2former
```

### 4. 推理
```bash
python scripts/inference.py \
    --checkpoint work_dirs/mask2former/best_mIoU_iter_xxxxx.pth \
    --test-dir ../dataset/test-1/images \
    --output-dir results/test1 \
    --validate
```

## 目录结构
```
Mask2Former/
├── venv/                      # Python 虚拟环境
├── configs/
│   └── mask2former_swin_l_uav.py   # MMSeg 配置
├── scripts/
│   ├── uav_dataset.py             # 自定义数据集注册
│   ├── train.py                   # 训练脚本
│   └── inference.py               # 推理脚本
├── work_dirs/                     # 训练输出
├── results/                       # 预测结果
└── requirements.txt
```

## 模型说明

- **架构**: Mask2Former (Swin-L backbone + mask classification head)
- **预训练**: ImageNet-22K (Swin-L) + ADE20K (学术公开权重)
- **参数**: ~215M
- **显存**: batch_size=1 需约 ~12GB (1024x1024)
- **特点**: Mask-based 范式, 天然处理类别不平衡, 匈牙利匹配

## 与 SegFormer-B5 的对比

| 维度 | Mask2Former | SegFormer-B5 |
|------|-------------|--------------|
| 参数 | 215M | 82M |
| 范式 | mask classification | per-pixel classification |
| 不平衡处理 | 天然优势 (query-based) | 依赖损失函数 |
| 训练速度 | 较慢 | 较快 |
| 显存 | 更高 | 较低 |
