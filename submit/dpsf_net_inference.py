import os
import sys
import csv
import json
import shutil
import zipfile
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'submit')

from Domain.domain_train import LightweightDomainModel, ResNet18Backbone, DomainClsHead
from Loveda.ddpm_sf5_train import DDPMSegFormer

from mmengine.config import Config
from mmengine.dataset import Compose

from mmseg.registry import MODELS
from mmseg.utils import register_all_modules


@MODELS.register_module()
class DPSFNet(nn.Module):
    def __init__(self, domain, uvdd, loveda):
        super().__init__()

        self.domain = MODELS.build(domain)
        self.uvdd = MODELS.build(uvdd)
        self.loveda = MODELS.build(loveda)

    def forward(self, inputs):
        if inputs.dim() == 3:
            inputs = inputs.unsqueeze(0)

        domain_logits = self.domain(inputs)
        domain_id = torch.argmax(domain_logits, dim=1)

        outputs = []

        for i in range(inputs.shape[0]):
            image = inputs[i:i + 1]

            if domain_id[i].item() == 0:
                output = self.uvdd(image, mode='tensor')
            else:
                output = self.loveda(image, mode='tensor')

            if isinstance(output, (list, tuple)):
                output = output[0]

            outputs.append(output)

        return torch.cat(outputs, dim=0)


def build_model(config_path, checkpoint_path, device):
    register_all_modules()

    cfg = Config.fromfile(str(config_path))

    model = MODELS.build(cfg.model)

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    state_dict = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=False)

    model = model.to(device)
    model.eval()

    return model, cfg


def build_inference_pipeline(cfg):
    pipeline_cfg = []

    for transform in cfg.val_pipeline:
        transform = dict(transform)
        transform_type = transform.get('type')

        if transform_type == 'LoadAnnotations':
            continue

        pipeline_cfg.append(transform)

    return Compose(pipeline_cfg)


@torch.inference_mode()
def infer_prediction(model, data, device):
    inputs = data['inputs']

    if inputs.dim() == 3:
        inputs = inputs.unsqueeze(0)

    inputs = inputs.to(device, non_blocking=True)

    outputs = model(inputs)

    if isinstance(outputs, (list, tuple)):
        outputs = outputs[0]

    if outputs.dim() != 4:
        raise RuntimeError(f'Unexpected model output shape: {tuple(outputs.shape)}')

    outputs = F.interpolate(outputs, size=(1024, 1024), mode='bilinear', align_corners=False)

    return torch.argmax(outputs, dim=1)[0].cpu().numpy().astype(np.uint8)


def load_name_mapping(csv_path):
    # 组织后文件名 -> 原始提交文件名（dataset/test-tabel.csv 的 path -> org）
    mapping = {}

    with open(str(csv_path), 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)

        for row in reader:
            src = os.path.basename(row['path'])
            dst = os.path.basename(row['org'])

            mapping[src] = dst

    return mapping


def load_test_samples(json_path, splits):
    with open(str(json_path), 'r', encoding='utf-8') as f:
        data = json.load(f)

    split_rank = {sp: i for i, sp in enumerate(splits)}

    samples = [s for s in data.get('samples', []) if s.get('split') in splits]

    samples.sort(key=lambda s: (split_rank.get(s['split'], 99), int(Path(s['image']).stem.split('_')[-1])))

    print(f"[JSON] splits={list(splits)} | {len(samples)} samples")

    return samples


def run_inference(model, pipeline, samples, output_dir, device, name_map=None):
    os.makedirs(output_dir, exist_ok=True)

    out_names = []

    for sample in tqdm(samples, desc='DPSF-Net inference'):
        data = pipeline({'img_path': sample['image']})

        pred = infer_prediction(model, data, device)

        name = name_map.get(sample['name'], sample['name']) if name_map else sample['name']

        Image.fromarray(pred, mode='L').save(os.path.join(output_dir, name))

        out_names.append(name)

    return out_names


def validate_submission(result_dir, test_images):
    validate = True

    for name in test_images:
        path = os.path.join(result_dir, name)

        if not os.path.exists(path):
            print(f'缺失: {name}')
            validate = False
            continue

        img = Image.open(path)

        if img.mode != 'L' or img.size != (1024, 1024):
            print(f'格式错误: {name} (mode={img.mode}, size={img.size})')
            validate = False
            continue

        arr = np.array(img)

        if arr.min() < 0 or arr.max() > 8:
            print(f'像素越界: {name} [{arr.min()}, {arr.max()}]')
            validate = False

    if validate:
        print(f'PASS: 全部 {len(test_images)} 张格式正确')
    else:
        print('校验未通过，终止打包')

    return validate


def pack_submission(output_dir, zip_path, test_images):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name in test_images:
            zf.write(os.path.join(output_dir, name), arcname=name)

    shutil.rmtree(output_dir)
    print(f'打包完成: {zip_path}')


def main():
    checkpoint_path = 'submit/output/DPSFNet.pth'
    config_path = 'submit/dpsf_net_config.py'
    json_path = 'submit/domain_labels_test.json'
    mapping_csv = 'dataset/test-tabel.csv'
    output_dir = 'submit/output/submission'
    zip_path = 'submit/output/DPSF-Net-test.zip'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    TEST_SPLITS = ('test-1', 'test-2', 'test-3')

    print('=' * 80)
    print('DPSF-Net | test submission inference')
    print('=' * 80)
    print(f'Checkpoint : {checkpoint_path}')
    print(f'Config     : {config_path}')
    print(f'JSON       : {json_path}')
    print(f'Output dir : {output_dir}')
    print(f'Zip path   : {zip_path}')
    print('=' * 80)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config not found: {config_path}')

    if not os.path.exists(json_path):
        raise FileNotFoundError(f'JSON not found: {json_path}')

    print(f'[Model] Loading DPSF-Net on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building inference pipeline...')
    pipeline = build_inference_pipeline(cfg)

    samples = load_test_samples(json_path, TEST_SPLITS)

    name_map = None

    if os.path.exists(mapping_csv):
        name_map = load_name_mapping(mapping_csv)

        miss = [s['name'] for s in samples if s['name'] not in name_map]

        print(f'[Mapping] {mapping_csv} | 条目 {len(name_map)} | '
              f'命中 {len(samples) - len(miss)}/{len(samples)} | 缺失 {len(miss)}')

        if miss:
            print(f'[Mapping] 缺失样例: {miss[:5]}')

            raise RuntimeError('test-tabel.csv 映射不完整，终止打包')
    else:
        print(f'[Mapping] 未找到 {mapping_csv}，沿用组织后文件名')

    print('[Inference] Generating prediction masks...')
    test_images = run_inference(model, pipeline, samples, output_dir, device, name_map)

    if not validate_submission(output_dir, test_images):
        return

    pack_submission(output_dir, zip_path, test_images)

    
if __name__ == '__main__':
    main()
