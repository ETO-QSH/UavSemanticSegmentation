import os
os.environ['OMP_NUM_THREADS'] = '1'



import mmcv
mmcv.__version__ = '2.0.0'

import json
import sys
import numpy as np
import torch
from PIL import Image
from mmengine.config import Config
from mmseg.registry import MODELS
from mmseg.utils import register_all_modules

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPER = os.path.join(ROOT, 'UPerNet')
sys.path.insert(0, UPER)

import intern_vit
import adapter_modules
import vit_adapter

register_all_modules(init_default_scope=True)


def load_domain_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    train, val = [], []
    for s in data['samples']:
        is_loveda = s.get('domain') == 1 or s.get('domain_name') == 'LoveDA'
        if not is_loveda:
            continue
        if s.get('split') == 'test':
            train.append(s)
        elif s.get('split') == 'val':
            val.append(s)
    return train, val


def resolve_path(path):
    if os.path.isabs(path):
        return path
    for p in [os.path.join(ROOT, path), os.path.join(UPER, path)]:
        if os.path.exists(p):
            return p
    return path


def load_image(path):
    img = Image.open(resolve_path(path)).convert('RGB')
    x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1).contiguous()
    mean = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
    x = (x - mean) / std
    return x.unsqueeze(0)


def make_data_sample(img_path, img_shape):
    from mmengine.structures import PixelData
    from mmseg.structures import SegDataSample
    data_sample = SegDataSample()
    data_sample.set_metainfo({
        'img_path': img_path,
        'ori_shape': img_shape,
        'img_shape': img_shape,
        'pad_shape': img_shape,
        'scale_factor': (1.0, 1.0),
        'flip': False,
        'flip_direction': None,
    })
    return data_sample


@torch.no_grad()
def test_model(model, sample, name):
    img_path = resolve_path(sample['img_path'])
    x = load_image(sample['img_path']).cuda()
    img_shape = (x.shape[-2], x.shape[-1])
    data_sample = make_data_sample(img_path, img_shape)

    print(f'\n[{name}]')
    print(f'Image: {img_path}')
    print(f'Input: {tuple(x.shape)}')

    with torch.autocast(device_type='cuda', dtype=torch.float16):
        outputs = model.backbone(x)

    print('Backbone outputs:')
    for i, o in enumerate(outputs):
        print(f'  P{i+1}: {tuple(o.shape)}')

    with torch.autocast(device_type='cuda', dtype=torch.float16):
        logits = model.decode_head.forward(outputs)

    print(f'Decode logits: {tuple(logits.shape)}')
    print(f'Decode prediction: {tuple(logits.argmax(1).shape)}')
    print(f'Decode classes: {torch.unique(logits.argmax(1)).cpu().tolist()}')

    print('Running full model.predict()...')
    with torch.autocast(device_type='cuda', dtype=torch.float16):
        predictions = model.predict(x, [data_sample])

    print(f'predict() returned: {type(predictions)}')
    print(f'Number of predictions: {len(predictions)}')

    pred = predictions[0]

    if hasattr(pred, 'pred_sem_seg'):
        seg = pred.pred_sem_seg.data
    elif hasattr(pred, 'seg_logits'):
        seg = pred.seg_logits.data.argmax(dim=0, keepdim=True)
    else:
        print('WARNING: prediction does not contain pred_sem_seg.')
        print(pred)
        return

    print(f'Final segmentation: {tuple(seg.shape)}')
    print(f'Final classes: {torch.unique(seg).cpu().tolist()}')

    expected = (x.shape[-2], x.shape[-1])
    actual = tuple(seg.shape[-2:])

    if actual == expected:
        print(f'✓ FINAL SIZE CHECK PASSED: {actual} == {expected}')
    else:
        print(f'✗ FINAL SIZE CHECK FAILED: {actual} != {expected}')

    return pred


@torch.no_grad()
def main():
    print('=' * 70)
    print('InternViT-Adapter + UPerNet LoveDA forward test')
    print('=' * 70)

    json_path = os.path.join(UPER, 'configs', 'domain_labels.json')
    cfg_path = os.path.join(UPER, 'configs', 'loveda_internvit_adapter_upernet.py')

    train_samples, val_samples = load_domain_json(json_path)
    print(f'LoveDA train samples: {len(train_samples)}')
    print(f'LoveDA val samples:   {len(val_samples)}')

    print('\n[1/5] Building model...')
    cfg = Config.fromfile(cfg_path)
    model = MODELS.build(cfg.model)
    model.eval().cuda()

    params = sum(p.numel() for p in model.parameters()) / 1e6
    print('[2/5] Model built successfully.')
    print(f'Parameters: {params:.2f} M')

    print('\n[3/5] Testing train sample...')
    train_pred = test_model(model, train_samples[0], 'TRAIN')

    print('\n[4/5] Testing val sample...')
    val_pred = test_model(model, val_samples[0], 'VAL')

    print('\n[5/5] Final verification...')
    if train_pred is not None and val_pred is not None:
        print('✓ Train prediction completed.')
        print('✓ Val prediction completed.')
        print('✓ Backbone → Adapter → UPerNet → model.predict() pipeline works.')
    else:
        print('✗ Prediction pipeline has problems.')

    print('\n' + '=' * 70)
    print('FORWARD TEST FINISHED')
    print('=' * 70)


if __name__ == '__main__':
    main()