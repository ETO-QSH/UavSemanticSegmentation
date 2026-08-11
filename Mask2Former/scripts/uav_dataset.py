import json

from pathlib import Path

from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset


with open("../metrics/labels.json") as f:
    labels = json.load(f)

CLASSES = tuple(labels["CLASSES"])
PALETTE = labels["PALETTE"]
NUM = len(labels["CLASSES"])


@DATASETS.register_module()
class UAVDataset(BaseSegDataset):
    METAINFO = dict(
        classes=CLASSES,
        palette=PALETTE,
        label_map={i: i for i in range(NUM)},
        reduce_zero_label=False,
    )
    def __init__(self, **kwargs):
        super().__init__(img_suffix=".png", seg_map_suffix=".png", reduce_zero_label=False, **kwargs)
