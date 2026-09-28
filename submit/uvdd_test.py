import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')
import UVDD.unl_uvdd_train

from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.registry import DATASETS
from mmseg.datasets import BaseSegDataset
from mmseg.utils import register_all_modules


PALETTE = {
    "ignore": [0, 0, 0],
    "background": [128, 128, 128],
    "building": [0, 0, 255],
    "road": [128, 0, 128],
    "water": [0, 255, 255],
    "barren": [128, 128, 0],
    "vegetation": [0, 128, 0],
    "agricultural": [255, 255, 0],
    "vehicle": [255, 0, 0],
}

NUM_CLASSES = len(PALETTE)
CLASS_NAMES = list(PALETTE.keys())


@DATASETS.register_module()
class Test2UAVDataset(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, json_path=None, mask_dir=None, domain_filter=None, **kwargs):
        self.reduce_zero_label = kwargs.get('reduce_zero_label', False)
        self.json_path = json_path
        self.mask_dir = mask_dir
        self.domain_filter = domain_filter
        super().__init__(img_suffix='.png', seg_map_suffix='.png', reduce_zero_label=False, **kwargs)

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        data_list = []

        domain_map = {
            0: 'uvdd',
            1: 'loveda',
        }

        domain_filter = domain_map.get(self.domain_filter, self.domain_filter)

        for s in data.get('samples', []):
            if s.get('split') != 'test-2':
                continue
            if domain_filter is not None and s.get('domain') != domain_filter:
                continue

            img_path = s['image']
            mask_name = os.path.basename(img_path)
            mask_path = os.path.join(self.mask_dir, mask_name)

            if not os.path.exists(mask_path):
                raise FileNotFoundError(f'Mask not found: {mask_path}')

            data_list.append(dict(
                img_path=img_path,
                seg_map_path=mask_path,
                domain=s.get('domain'),
            ))

        print(f"[Test2UAVDataset] split='test-2' domain='{domain_filter}' | {len(data_list)} samples")
        print(f"[Test2UAVDataset] mask_dir='{self.mask_dir}'")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = self.reduce_zero_label
        return self.pipeline(data_info)


def main():
    parser = argparse.ArgumentParser(description='UperNet-Swin-L UVDD test-2 Inference')
    parser.add_argument('--config', type=str, default='submit/UVDD/unl_uvdd_config.py')
    parser.add_argument('--checkpoint', type=str, default='submit/work_dirs/upernet_swin_uvdd/best_uvdd_mIoU_epoch_32.pth')
    parser.add_argument('--json', type=str, default='submit/domain_labels_test.json')
    parser.add_argument('--mask-dir', type=str, default='cheater/TestOrganized/masks')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=4)
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)
    cfg.work_dir = 'submit/work_dirs/upernet_swin_uvdd'

    cfg.test_dataloader = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        persistent_workers=True,
        sampler=dict(type='DefaultSampler', shuffle=False),
        dataset=dict(
            type='Test2UAVDataset',
            json_path=args.json,
            mask_dir=args.mask_dir,
            domain_filter=0,
            data_root='.',
            data_prefix=dict(img_path='.', seg_map_path='.'),
            pipeline=cfg.test_pipeline
        )
    )

    cfg.test_evaluator = dict(
        type='UVDDIoUMetric',
        ignore_index=cfg.ignore_index,
        num_classes=cfg.num_classes,
    )

    cfg.load_from = args.checkpoint

    print('=' * 70)
    print('  UperNet-Swin-L UVDD - test-2 Evaluation')
    print('=' * 70)
    print(f'  Config:     {args.config}')
    print(f'  Checkpoint: {args.checkpoint}')
    print(f'  JSON:       {args.json}')
    print(f'  Mask dir:   {args.mask_dir}')
    print(f'  Split:      test-2')
    print(f'  Domain:     uvdd')
    print(f'  Batch size: {args.batch_size}')
    print('=' * 70)

    runner = Runner.from_cfg(cfg)

    results = runner.test()

    print('=' * 70)
    print('  test-2 Evaluation Finished')
    print('=' * 70)

    if results is not None:
        print(results)


if __name__ == '__main__':
    main()
