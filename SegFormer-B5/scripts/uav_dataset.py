import os
import json
import numpy as np

from PIL import Image
from pathlib import Path
from torch.utils.data import Sampler

from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
from mmengine.registry import DATA_SAMPLERS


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


@DATA_SAMPLERS.register_module()
class BalancedSampler(Sampler):
    def __init__(self, dataset, target_classes=(5, 7, 8), repeat=2, seed=42):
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
    