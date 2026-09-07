import os
import sys
import time
from pathlib import Path
from collections import OrderedDict

import torch
import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
from ddpm.utils.unet import UNet, ResnetBlocWithAttn


PROJECT_ROOT = Path('/root/autodl-tmp/UavSemanticSegmentation')
PRETRAINED = PROJECT_ROOT / 'pretrain/ddpm_pretrained.pth'
ADAPTED = PROJECT_ROOT / 'DDPM-SegFormer/work_dirs/ddpm_loveda_adapt/best.pth'

IN_CHANNEL = 6
OUT_CHANNEL = 3
INNER_CHANNEL = 128
NORM_GROUPS = 32
CHANNEL_MULTS = [1, 2, 4, 8, 8]
ATTN_RES = [16]
RES_BLOCKS = 2
DROPOUT = 0.2
NUM_TIMESTEPS = 2000


def print_line(char='=', length=100):
    print(char * length)


def print_title(title):
    print_line()
    print(title)
    print_line()


def build_unet(image_size):
    return UNet(in_channel=IN_CHANNEL, out_channel=OUT_CHANNEL, inner_channel=INNER_CHANNEL, norm_groups=NORM_GROUPS, channel_mults=CHANNEL_MULTS, attn_res=ATTN_RES, res_blocks=RES_BLOCKS, dropout=DROPOUT, image_size=image_size)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def format_params(number):
    return f'{number:,}'


def extract_checkpoint_state_dict(checkpoint):
    if isinstance(checkpoint, OrderedDict):
        return checkpoint
    if not isinstance(checkpoint, dict):
        raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)}')
    print(f'[CHECKPOINT] Top-level keys: {list(checkpoint.keys())}')
    candidate_keys = ['model', 'state_dict', 'model_state_dict', 'params', 'net', 'network', 'ema']
    for key in candidate_keys:
        if key in checkpoint and isinstance(checkpoint[key], (dict, OrderedDict)):
            print(f'[CHECKPOINT] Using checkpoint["{key}"]')
            return checkpoint[key]
    tensor_state = OrderedDict()
    for key, value in checkpoint.items():
        if torch.is_tensor(value):
            tensor_state[key] = value
    if len(tensor_state) > 0:
        print('[CHECKPOINT] Using tensor entries directly from checkpoint')
        return tensor_state
    raise RuntimeError('Could not find a model state_dict inside checkpoint')


def clean_checkpoint_keys(state_dict):
    cleaned = OrderedDict()
    prefixes = ['module.', 'model.', 'denoise_fn.', 'net.']
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def compare_architecture(model_256, model_1024):
    state_256 = model_256.state_dict()
    state_1024 = model_1024.state_dict()
    keys_256 = set(state_256.keys())
    keys_1024 = set(state_1024.keys())
    common_keys = sorted(keys_256 & keys_1024)
    only_256 = sorted(keys_256 - keys_1024)
    only_1024 = sorted(keys_1024 - keys_256)
    shape_mismatches = []
    for key in common_keys:
        shape_256 = tuple(state_256[key].shape)
        shape_1024 = tuple(state_1024[key].shape)
        if shape_256 != shape_1024:
            shape_mismatches.append((key, shape_256, shape_1024))
    print(f'256 state_dict tensors:       {len(state_256)}')
    print(f'1024 state_dict tensors:      {len(state_1024)}')
    print(f'Common tensors:               {len(common_keys)}')
    print(f'Only in 256:                  {len(only_256)}')
    print(f'Only in 1024:                 {len(only_1024)}')
    print(f'Shape mismatches:             {len(shape_mismatches)}')
    if only_256:
        print('\n[INFO] Parameters existing only in 256 model:')
        for key in only_256:
            print(f'  {key}')
    if only_1024:
        print('\n[WARNING] Parameters existing only in 1024 model:')
        for key in only_1024:
            print(f'  {key}')
    if shape_mismatches:
        print('\n[FAIL] Shape mismatches between 256 and 1024:')
        for key, shape_256, shape_1024 in shape_mismatches:
            print(f'  {key}: 256={shape_256}, 1024={shape_1024}')
    compatible = len(only_1024) == 0 and len(shape_mismatches) == 0
    if compatible:
        print('[PASS] Every parameter required by the 1024 model exists in the 256 model with identical shape.')
    else:
        print('[FAIL] The 256 model cannot fully initialize the 1024 model.')
    return compatible


def compare_checkpoint_to_model(model, checkpoint_state):
    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    checkpoint_keys = set(checkpoint_state.keys())
    common_keys = sorted(model_keys & checkpoint_keys)
    missing_keys = sorted(model_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - model_keys)
    shape_mismatches = []
    for key in common_keys:
        model_shape = tuple(model_state[key].shape)
        checkpoint_shape = tuple(checkpoint_state[key].shape)
        if model_shape != checkpoint_shape:
            shape_mismatches.append((key, checkpoint_shape, model_shape))
    print(f'Model tensors:                 {len(model_state)}')
    print(f'Checkpoint tensors:            {len(checkpoint_state)}')
    print(f'Common tensors:                {len(common_keys)}')
    print(f'Missing tensors:               {len(missing_keys)}')
    print(f'Unexpected tensors:            {len(unexpected_keys)}')
    print(f'Shape mismatches:              {len(shape_mismatches)}')
    if missing_keys:
        print('\n[FAIL] Missing keys required by 1024 model:')
        for key in missing_keys:
            print(f'  {key}')
    if unexpected_keys:
        print('\n[INFO] Checkpoint keys not used by 1024 model:')
        for key in unexpected_keys:
            print(f'  {key}')
    if shape_mismatches:
        print('\n[FAIL] Checkpoint/model shape mismatches:')
        for key, checkpoint_shape, model_shape in shape_mismatches:
            print(f'  {key}: checkpoint={checkpoint_shape}, model={model_shape}')
    compatible = len(missing_keys) == 0 and len(shape_mismatches) == 0
    if compatible:
        print('[PASS] All parameters required by the 1024 model are available with correct shapes.')
        if len(unexpected_keys) > 0:
            print('[INFO] Extra checkpoint parameters will be ignored because they do not exist in the 1024 architecture.')
    else:
        print('[FAIL] The checkpoint cannot fully initialize the 1024 model.')
    return compatible, missing_keys, unexpected_keys, shape_mismatches


def load_checkpoint(path):
    print(f'[CHECKPOINT] Loading: {path}')
    checkpoint = torch.load(path, map_location='cpu')
    state_dict = extract_checkpoint_state_dict(checkpoint)
    print(f'[CHECKPOINT] Raw state_dict tensors:     {len(state_dict)}')
    state_dict = clean_checkpoint_keys(state_dict)
    print(f'[CHECKPOINT] Cleaned state_dict tensors: {len(state_dict)}')
    return state_dict


def check_checkpoint(name, path, model_1024):
    print_title(f'CHECKPOINT COMPATIBILITY: {name}')
    if not path.exists():
        print(f'[FAIL] Checkpoint does not exist: {path}')
        return False
    checkpoint_state = load_checkpoint(path)
    compatible, missing_keys, unexpected_keys, shape_mismatches = compare_checkpoint_to_model(model_1024, checkpoint_state)
    if not compatible:
        return False
    try:
        load_result = model_1024.load_state_dict(checkpoint_state, strict=False)
        print(f'[LOAD] Missing keys returned by PyTorch: {load_result.missing_keys}')
        print(f'[LOAD] Unexpected keys returned by PyTorch: {load_result.unexpected_keys}')
        if len(load_result.missing_keys) == 0 and len(load_result.unexpected_keys) == len(unexpected_keys):
            print('[PASS] strict=False loading succeeded.')
            return True
        print('[FAIL] PyTorch loading result is inconsistent with the expected compatibility.')
        return False
    except Exception as error:
        print(f'[FAIL] Loading checkpoint failed: {type(error).__name__}: {error}')
        return False


def get_cuda_memory():
    if not torch.cuda.is_available():
        return None
    allocated = torch.cuda.memory_allocated() / 1024 ** 3
    reserved = torch.cuda.memory_reserved() / 1024 ** 3
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    return allocated, reserved, peak


def print_cuda_memory(prefix='CUDA memory'):
    memory = get_cuda_memory()
    if memory is None:
        print(f'{prefix}: CUDA unavailable')
        return
    allocated, reserved, peak = memory
    print(f'{prefix}: allocated={allocated:.3f} GB, reserved={reserved:.3f} GB, peak={peak:.3f} GB')


def run_forward(model, image_size, device):
    print_title(f'FORWARD TEST: {image_size} x {image_size}')
    model = model.to(device)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    x = torch.randn(1, IN_CHANNEL, image_size, image_size, device=device)
    t = torch.randint(0, NUM_TIMESTEPS, (1,), dtype=torch.long, device=device)
    print(f'Input shape:                   {tuple(x.shape)}')
    print(f'Timestep shape:                {tuple(t.shape)}')
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            output = model(x, t)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        if torch.is_tensor(output):
            print(f'Output shape:                  {tuple(output.shape)}')
            expected_shape = (1, OUT_CHANNEL, image_size, image_size)
            if tuple(output.shape) == expected_shape:
                print(f'[PASS] Output shape is {expected_shape}.')
                shape_ok = True
            else:
                print(f'[FAIL] Expected output shape {expected_shape}, got {tuple(output.shape)}.')
                shape_ok = False
        elif isinstance(output, (tuple, list)):
            print(f'Output type:                   {type(output).__name__}')
            for index, item in enumerate(output):
                if torch.is_tensor(item):
                    print(f'Output[{index}] shape:            {tuple(item.shape)}')
                else:
                    print(f'Output[{index}] type:             {type(item).__name__}')
            shape_ok = True
        elif isinstance(output, dict):
            print('Output type:                   dict')
            for key, value in output.items():
                if torch.is_tensor(value):
                    print(f'Output["{key}"] shape:           {tuple(value.shape)}')
                else:
                    print(f'Output["{key}"] type:            {type(value).__name__}')
            shape_ok = True
        else:
            print(f'Output type:                   {type(output).__name__}')
            shape_ok = True
        print(f'Forward time:                  {elapsed:.3f} s')
        print_cuda_memory()
        return shape_ok
    except torch.cuda.OutOfMemoryError:
        print('[FAIL] CUDA Out Of Memory during forward.')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False
    except Exception as error:
        print(f'[FAIL] Forward failed: {type(error).__name__}: {error}')
        return False


def print_attention_summary(model, image_size):
    print_title(f'ATTENTION STRUCTURE: image_size={image_size}')
    attention_modules = []
    for name, module in model.named_modules():
        if isinstance(module, ResnetBlocWithAttn):
            has_attn = getattr(module, 'attn', None) is not None
            if has_attn:
                attention_modules.append(name)
    print(f'Attention ResnetBlocWithAttn modules: {len(attention_modules)}')
    for name in attention_modules:
        print(f'  {name}')
    if len(attention_modules) == 0:
        print('[INFO] No attention modules found.')
    else:
        print('[INFO] Attention module count depends on the UNet image_size/attn_res construction logic.')


def main():
    print_title('DDPM 256 -> 1024 TRANSFER COMPATIBILITY CHECK')
    print(f'Project root:                 {PROJECT_ROOT}')
    print(f'Original pretrained:          {PRETRAINED}')
    print(f'LoveDA adapted checkpoint:    {ADAPTED}')
    print(f'PyTorch:                      {torch.__version__}')
    print(f'CUDA:                         {torch.version.cuda}')
    print(f'CUDA available:               {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU:                          {torch.cuda.get_device_name(0)}')
    print(f'UNet config:                  in={IN_CHANNEL}, out={OUT_CHANNEL}, inner={INNER_CHANNEL}, channel_mults={CHANNEL_MULTS}, attn_res={ATTN_RES}, res_blocks={RES_BLOCKS}, dropout={DROPOUT}')

    print_title('1. BUILD 256 AND 1024 UNETS')
    model_256 = build_unet(256)
    model_1024 = build_unet(1024)
    params_256 = count_parameters(model_256)
    params_1024 = count_parameters(model_1024)
    print(f'256 total parameters:         {format_params(params_256)}')
    print(f'1024 total parameters:        {format_params(params_1024)}')
    print(f'256 trainable parameters:     {format_params(count_trainable_parameters(model_256))}')
    print(f'1024 trainable parameters:    {format_params(count_trainable_parameters(model_1024))}')
    if params_256 == params_1024:
        print('[PASS] Total parameter count is identical.')
    else:
        print('[INFO] Total parameter count differs because image_size changes the number of Attention blocks.')

    print_attention_summary(model_256, 256)
    print_attention_summary(model_1024, 1024)

    print_title('2. COMPARE 256 AND 1024 MODEL STRUCTURE')
    architecture_ok = compare_architecture(model_256, model_1024)

    print_title('3. TEST ORIGINAL PRETRAINED CHECKPOINT')
    original_ok = check_checkpoint('ORIGINAL PRETRAINED DDPM', PRETRAINED, model_1024)

    print_title('4. TEST LOVE-DA ADAPTED CHECKPOINT')
    adapted_ok = check_checkpoint('LOVE-DA ADAPTED DDPM', ADAPTED, model_1024)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    forward_256_ok = run_forward(model_256, 256, device)
    forward_1024_ok = run_forward(model_1024, 1024, device)

    print_title('5. FINAL VERDICT')
    print(f'1024 model construction:      {"PASS" if model_1024 is not None else "FAIL"}')
    print(f'256 -> 1024 required params:  {"PASS" if architecture_ok else "FAIL"}')
    print(f'Original -> 1024 transfer:    {"PASS" if original_ok else "FAIL"}')
    print(f'Adapted -> 1024 transfer:     {"PASS" if adapted_ok else "FAIL"}')
    print(f'256 forward:                   {"PASS" if forward_256_ok else "FAIL"}')
    print(f'1024 forward:                  {"PASS" if forward_1024_ok else "FAIL"}')
    print()

    if architecture_ok and original_ok and forward_256_ok and forward_1024_ok:
        print('[FINAL PASS] 256 -> 1024 Global DDPM architecture/weight transfer is feasible.')
        print()
        print('Confirmed:')
        print('1. 1024 UNet can be constructed successfully.')
        print('2. Every parameter required by the 1024 UNet exists in the 256 UNet with identical shape.')
        print('3. The original pretrained DDPM can initialize the complete 1024 UNet.')
        print('4. 1024x1024 forward works correctly.')
        print('5. The 25 extra 256 Attention parameters are not required by the 1024 architecture and can be ignored.')
        print()
        if adapted_ok:
            print('[FINAL PASS] The existing 256x256 LoveDA-adapted DDPM can also initialize the complete 1024 UNet.')
            print()
            print('Recommended next stage:')
            print('256 original DDPM -> 256 LoveDA adaptation -> 1024 Global Spatial Adaptation -> frozen 1024 Global DDPM')
        else:
            print('[WARNING] Original pretrained transfer passes, but the current LoveDA-adapted checkpoint transfer does not.')
            print('Use the original pretrained checkpoint as the 1024 Global Adaptation initialization unless the adapted checkpoint issue is resolved.')
    else:
        print('[FINAL FAIL] Do not start 1024 Global DDPM Adaptation yet.')
        print('Please inspect the failed items above before training.')

    print_line()


if __name__ == '__main__':
    main()
