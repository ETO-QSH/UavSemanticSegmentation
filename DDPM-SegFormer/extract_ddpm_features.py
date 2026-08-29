import gc
import os
import sys
import json
import argparse
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path

import torch
import torch.nn as nn

import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.config import Config
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS
from mmseg.utils import register_all_modules


PROJECT_ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = PROJECT_ROOT / 'DDPM-SegFormer/domain_labels.json'
CHECKPOINT = PROJECT_ROOT / 'pretrain/ddpm_pretrained.pth'
OUTPUT_DIR = PROJECT_ROOT / 'DDPM-SegFormer/ddpm_features'

IMAGE_SIZE = 1024
NUM_CLASSES = 9
IGNORE_INDEX = 0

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

CLASS_NAMES = list(PALETTE.keys())


@DATASETS.register_module()
class UAVDatasetWithDomain(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(CLASS_NAMES),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(NUM_CLASSES)},
        reduce_zero_label=False,
    )

    def __init__(self, json_path=None, split='train', domain_filter=None, **kwargs):
        self.reduce_zero_label = kwargs.get('reduce_zero_label', False)
        self.domain_filter = domain_filter
        self.json_path = json_path
        self.split = split
        super().__init__(
            img_suffix='.png',
            seg_map_suffix='.png',
            reduce_zero_label=False,
            **kwargs
        )

    def load_data_list(self):
        with open(self.json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        data_list = []

        for s in data.get('samples', []):
            if s.get('split') != self.split:
                continue
            if self.domain_filter is not None and s.get('domain') != self.domain_filter:
                continue

            data_list.append(dict(
                img_path=s['img_path'],
                seg_map_path=s.get('mask_path', ''),
                domain=s['domain'],
                domain_name=s['domain_name'],
            ))

        print(f"[UAVDatasetWithDomain] split='{self.split}' domain='{self.domain_filter}' | {len(data_list)} samples")
        return data_list

    def prepare_data(self, idx):
        data_info = self.get_data_info(idx)
        data_info['seg_fields'] = []
        data_info['reduce_zero_label'] = self.reduce_zero_label
        return self.pipeline(data_info)


def load_sr3_class():
    from ddpm.model.sr3_modules.unet import UNet
    return UNet


def build_sr3_unet():
    UNet = load_sr3_class()

    model = UNet(
        in_channel=3,
        out_channel=3,
        inner_channel=128,
        channel_mults=[1, 2, 4, 8, 8],
        attn_res=[16],
        res_blocks=2,
        dropout=0.2,
        image_size=256,
    )

    return model


def load_checkpoint(model, checkpoint_path):
    print('=' * 100)
    print('1. LOAD DDPM CHECKPOINT')
    print('=' * 100)
    print(f'Checkpoint: {checkpoint_path}')

    ckpt = torch.load(checkpoint_path, map_location='cpu')

    if not isinstance(ckpt, dict):
        raise TypeError(f'Unexpected checkpoint type: {type(ckpt)}')

    print(f'Type: {type(ckpt)}')

    if 'params' in ckpt:
        state_dict = ckpt['params']
    elif 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    print(f'Top-level keys: {list(state_dict.keys())[:20]}')
    print(f'State dict keys: {len(state_dict)}')

    unet_state = {}
    for key, value in state_dict.items():
        if key.startswith('denoise_fn.'):
            unet_state[key[len('denoise_fn.'):]] = value

    if not unet_state:
        raise RuntimeError('No denoise_fn.* weights found in DDPM checkpoint.')

    print()
    print('=' * 100)
    print('2. BUILD SR3 UNET')
    print('=' * 100)
    print('Configuration:')
    print('  in_channel      = 3')
    print('  out_channel     = 3')
    print('  inner_channel   = 128')
    print('  channel_mults   = [1, 2, 4, 8, 8]')
    print('  attn_res        = [16]')
    print('  res_blocks      = 2')
    print('  dropout         = 0.2')
    print('  image_size      = 256')

    model_param_count = sum(p.numel() for p in model.parameters())
    print(f'Local parameters: {model_param_count:,}')

    print()
    print('=' * 100)
    print('3. LOAD SR3 UNET WEIGHTS')
    print('=' * 100)
    print(f'Checkpoint UNet keys: {len(unet_state)}')
    print(f'Local UNet keys     : {len(model.state_dict())}')

    result = model.load_state_dict(unet_state, strict=True)
    print(f'strict=True: {result}')
    print('SR3 UNet weight loading: PASS')

    return model


class DDPMFeatureExtractor:
    def __init__(self, model, device, fp16=True):
        self.model = model
        self.device = device
        self.fp16 = fp16

        self.features = {}
        self.handles = []

        self.target_layers = {
            'downs.3': 'down_3',
            'downs.5': 'down_5',
            'downs.9': 'down_9',
            'downs.11': 'down_11',
            'mid.1': 'mid_1',
        }

        self._register_hooks()

    def _register_hooks(self):
        modules = dict(self.model.named_modules())

        for module_name, feature_name in self.target_layers.items():
            if module_name not in modules:
                raise RuntimeError(f'Cannot find DDPM layer: {module_name}')

            module = modules[module_name]

            handle = module.register_forward_hook(
                self._make_hook(feature_name)
            )

            self.handles.append(handle)

    def _make_hook(self, feature_name):
        def hook(module, inputs, output):
            if isinstance(output, torch.Tensor):
                self.features[feature_name] = output.detach()
            elif isinstance(output, (tuple, list)):
                for item in output:
                    if isinstance(item, torch.Tensor):
                        self.features[feature_name] = item.detach()
                        break

        return hook

    def clear_features(self):
        self.features.clear()

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def forward(self, image, timestep):
        self.clear_features()

        image = image.to(self.device, non_blocking=True)

        if self.fp16:
            image = image.half()

        timestep = timestep.to(self.device)

        with torch.autocast(
            device_type='cuda',
            dtype=torch.float16,
            enabled=self.fp16
        ):
            output = self.model(image, timestep)

        saved_features = {}

        for name in self.target_layers.values():
            if name not in self.features:
                raise RuntimeError(f'Feature {name} was not captured.')

            feature = self.features[name]

            if self.fp16:
                feature = feature.half()
            else:
                feature = feature.float()

            saved_features[name] = feature.cpu()

        output = output.detach().cpu()

        del image
        del timestep
        del output

        self.clear_features()
        torch.cuda.empty_cache()

        return saved_features


def load_image(image_path):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

    image = np.asarray(image).astype(np.float32)
    image = image / 255.0

    image = image.transpose(2, 0, 1)
    image = torch.from_numpy(image).unsqueeze(0)

    return image


def resolve_image_path(img_path):
    path = Path(img_path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def build_dataset(json_path, split='test', domain_filter=1):
    return UAVDatasetWithDomain(
        json_path=str(json_path),
        split=split,
        domain_filter=domain_filter,
        data_root='.',
        data_prefix=dict(
            img_path='.',
            seg_map_path='.'
        ),
        pipeline=[],
    )


def get_relative_path(image_path):
    try:
        return str(Path(image_path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(image_path)


def save_feature_file(
    output_path,
    features,
    image_path,
    relative_path,
    timestep,
):
    os.makedirs(output_path.parent, exist_ok=True)

    save_dict = {
        'features': features,
        'image_path': str(image_path),
        'relative_path': relative_path,
        'timestep': int(timestep),
        'ori_shape': (IMAGE_SIZE, IMAGE_SIZE),
        'input_size': IMAGE_SIZE,
        'feature_dtype': 'float16',
        'feature_layers': list(features.keys()),
    }

    torch.save(save_dict, output_path)


def print_feature_structure(features):
    print()
    print('Feature structure:')

    for name, feature in features.items():
        print(f'  {name:<15} shape={tuple(feature.shape)} dtype={feature.dtype}')


def extract(
    dataset,
    extractor,
    output_dir,
    timesteps,
    max_samples=None,
):
    total = len(dataset)

    if max_samples is not None:
        total = min(total, max_samples)

    print()
    print('=' * 100)
    print('4. EXTRACT DDPM FEATURES')
    print('=' * 100)
    print(f'Device: {extractor.device}')
    print(f'Input size: {IMAGE_SIZE}')
    print(f'Timesteps: {timesteps}')
    print(f'Output: {output_dir}')
    print(f'Total samples: {total}')
    print('Saved layers: down_3, down_5, down_9, down_11, mid_1')
    print('Save dtype: float16')
    print('Save mode: one image per file')

    for index in tqdm(range(total), desc='Extracting'):
        data_info = dataset.get_data_info(index)

        image_path = resolve_image_path(data_info['img_path'])

        if not image_path.exists():
            raise FileNotFoundError(
                f'Image from JSON does not exist:\n{image_path}'
            )

        image = load_image(image_path)

        relative_path = get_relative_path(image_path)

        for timestep in timesteps:
            timestep_tensor = torch.tensor(
                [timestep],
                dtype=torch.long
            )

            try:
                features = extractor.forward(
                    image,
                    timestep_tensor
                )

                if index == 0 and timestep == timesteps[0]:
                    print()
                    print('-' * 100)
                    print('FIRST SAMPLE CHECK')
                    print('-' * 100)
                    print(f'Input: {tuple(image.shape)}')
                    print_feature_structure(features)

                output_subdir = output_dir / f't{timestep}'

                stem = Path(data_info['img_path']).stem
                output_path = output_subdir / f'{stem}.pt'

                save_feature_file(
                    output_path=output_path,
                    features=features,
                    image_path=image_path,
                    relative_path=relative_path,
                    timestep=timestep,
                )

                del features
                del timestep_tensor
                gc.collect()
                torch.cuda.empty_cache()

            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                    gc.collect()

                    print()
                    print(f'[OOM] sample={index} image={image_path}')
                    print('[OOM] Try reducing IMAGE_SIZE or extracting fewer layers.')
                    raise

                raise

        del image
        gc.collect()
        torch.cuda.empty_cache()


def verify_saved_feature(output_dir, dataset, timestep=0, index=0):
    print()
    print('=' * 100)
    print('5. VERIFY SAVED FEATURE')
    print('=' * 100)

    if index >= len(dataset):
        print('No sample available for verification.')
        return

    data_info = dataset.get_data_info(index)

    stem = Path(data_info['img_path']).stem
    feature_path = output_dir / f't{timestep}' / f'{stem}.pt'

    print(f'Checking:')
    print(feature_path)

    if not feature_path.exists():
        raise FileNotFoundError(
            f'Feature file not found: {feature_path}'
        )

    data = torch.load(
        feature_path,
        map_location='cpu'
    )

    print()
    print('Keys:')

    features = data['features']

    for name, feature in features.items():
        print(f'  {name:<15} {tuple(feature.shape)} {feature.dtype}')

    print(f"  image_path: {data['image_path']}")
    print(f"  relative_path: {data['relative_path']}")
    print(f"  timestep: {data['timestep']}")
    print(f"  ori_shape: {data['ori_shape']}")
    print(f"  input_size: {data['input_size']}")
    print(f"  feature_dtype: {data['feature_dtype']}")

    print()
    print('VERIFY: PASS')


def main():
    parser = argparse.ArgumentParser(
        description='Low-memory DDPM feature extraction for SF5-compatible LoveDA data'
    )

    parser.add_argument(
        '--json',
        type=str,
        default=str(JSON_PATH)
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        default=str(CHECKPOINT)
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(OUTPUT_DIR)
    )

    parser.add_argument(
        '--split',
        type=str,
        default='test'
    )

    parser.add_argument(
        '--domain',
        type=int,
        default=1
    )

    parser.add_argument(
        '--timesteps',
        type=int,
        nargs='+',
        default=[0]
    )

    parser.add_argument(
        '--max-samples',
        type=int,
        default=None
    )

    parser.add_argument(
        '--fp32',
        action='store_true'
    )

    args = parser.parse_args()

    register_all_modules()

    project_root = PROJECT_ROOT
    json_path = Path(args.json)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    if not json_path.is_absolute():
        json_path = project_root / json_path

    if not checkpoint_path.is_absolute():
        checkpoint_path = project_root / checkpoint_path

    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    print()
    print('=' * 100)
    print('DDPM-SegFormer LOW-MEMORY FEATURE EXTRACTION')
    print('=' * 100)
    print(f'Project root : {project_root}')
    print(f'JSON         : {json_path}')
    print(f'Checkpoint   : {checkpoint_path}')
    print(f'Output       : {output_dir}')
    print(f'Split        : {args.split}')
    print(f'Domain       : {args.domain}')
    print(f'Image size   : {IMAGE_SIZE}')
    print(f'Timesteps    : {args.timesteps}')
    print(f'Precision    : {"FP32" if args.fp32 else "FP16"}')

    dataset = build_dataset(
        json_path=json_path,
        split=args.split,
        domain_filter=args.domain,
    )

    if len(dataset) == 0:
        raise RuntimeError(
            f'No samples found for split={args.split}, domain={args.domain}'
        )

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for DDPM feature extraction.')

    device = torch.device('cuda')

    model = build_sr3_unet()
    model = load_checkpoint(
        model,
        checkpoint_path
    )

    model.eval()
    model.to(device)

    if not args.fp32:
        model.half()

    extractor = DDPMFeatureExtractor(
        model=model,
        device=device,
        fp16=not args.fp32,
    )

    try:
        extract(
            dataset=dataset,
            extractor=extractor,
            output_dir=output_dir,
            timesteps=args.timesteps,
            max_samples=args.max_samples,
        )
    finally:
        extractor.remove_hooks()

        del extractor
        del model

        gc.collect()
        torch.cuda.empty_cache()

    print()
    print('=' * 100)
    print('6. EXTRACTION FINISHED')
    print('=' * 100)
    print(f'Output directory:')
    print(f'  {output_dir}')

    verify_saved_feature(
        output_dir=output_dir,
        dataset=dataset,
        timestep=args.timesteps[0],
        index=0,
    )


if __name__ == '__main__':
    main()
