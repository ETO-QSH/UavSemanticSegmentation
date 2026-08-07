# SegFormer-B5 自定义 UAV 数据集类
# 在 mmseg 中注册为 'UAVDataset'

from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

CLASSES = (
    'ignore', 'background', 'building', 'road',
    'water', 'barren', 'vegetation', 'agricultural', 'vehicle'
)

PALETTE = [
    [0, 0, 0],       # 0: ignore (black)
    [128, 128, 128], # 1: background (gray)
    [0, 0, 255],     # 2: building (red)
    [128, 0, 128],   # 3: road (purple)
    [0, 255, 255],   # 4: water (cyan)
    [128, 128, 0],   # 5: barren (olive)
    [0, 128, 0],     # 6: vegetation (green)
    [255, 255, 0],   # 7: agricultural (yellow)
    [255, 0, 0],     # 8: vehicle (blue) - actually red, let me fix
]


@DATASETS.register_module()
class UAVDataset(BaseSegDataset):
    METAINFO = dict(
        classes=CLASSES,
        palette=PALETTE,
        label_map={0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8},
        reduce_zero_label=False,
    )

    def __init__(self, **kwargs):
        super().__init__(
            img_suffix='.png',
            seg_map_suffix='.png',
            reduce_zero_label=False,
            **kwargs,
        )
