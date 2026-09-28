import os
import sys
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
class DPSFUPNet(nn.Module):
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


def run_inference(model, pipeline, test_dir, output_dir, device):
    os.makedirs(output_dir, exist_ok=True)

    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])

    for img_name in tqdm(test_images, desc='DPSFUP-Net inference'):
        img_path = os.path.join(test_dir, img_name)

        data = pipeline({'img_path': img_path})

        pred = infer_prediction(model, data, device)

        Image.fromarray(pred, mode='L').save(os.path.join(output_dir, img_name))

    return test_images


def validate_submission(result_dir, test_dir):
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])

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


def pack_submission(output_dir, zip_path, test_dir):
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name in test_images:
            zf.write(os.path.join(output_dir, name), arcname=name)

    shutil.rmtree(output_dir)
    print(f'打包完成: {zip_path}')


def main():
    checkpoint_path = 'submit/output/DPSFUPNET.pth'
    config_path = 'submit/dpsfup_config.py'
    test_dir = 'dataset/test-2/images'
    output_dir = 'submit/output/submission'
    zip_path = 'submit/output/DPSFUP-Net-test-2.zip'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('=' * 80)
    print('DPSFUP-Net | test-2 submission inference')
    print('=' * 80)
    print(f'Checkpoint : {checkpoint_path}')
    print(f'Config     : {config_path}')
    print(f'Test dir   : {test_dir}')
    print(f'Output dir : {output_dir}')
    print(f'Zip path   : {zip_path}')
    print('=' * 80)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    if not os.path.exists(config_path):
        raise FileNotFoundError(f'Config not found: {config_path}')

    if not os.path.exists(test_dir):
        raise FileNotFoundError(f'Test directory not found: {test_dir}')

    print(f'[Model] Loading DPSFUP-Net on {device}...')
    model, cfg = build_model(config_path, checkpoint_path, device)

    print('[Model] Building inference pipeline...')
    pipeline = build_inference_pipeline(cfg)

    print('[Inference] Generating prediction masks...')
    test_images = run_inference(model, pipeline, test_dir, output_dir, device)

    if not validate_submission(output_dir, test_dir):
        return

    pack_submission(output_dir, zip_path, test_dir)

    
if __name__ == '__main__':
    main()
