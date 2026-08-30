import os
import sys
import copy
import torch

import mmcv
mmcv.__version__ = '2.0.0'
sys.path.insert(0, 'DDPM-SegFormer')
import ddpm_sf5_train

from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.optim import OptimWrapper

from mmseg.utils import register_all_modules


def tensor_stats(name, x):
    if not isinstance(x, torch.Tensor):
        print(f'  {name:<30} type={type(x)}')
        return
    finite = torch.isfinite(x).all().item()
    print(f'  {name:<30} shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}, mean={x.float().mean().item():.6f}, std={x.float().std(unbiased=False).item():.6f}, min={x.float().min().item():.6f}, max={x.float().max().item():.6f}, finite={finite}')
    if not finite:
        raise RuntimeError(f'{name} contains NaN/Inf')


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


def check_ddpm_frozen(model):
    if not hasattr(model, 'ddpm_model'):
        raise RuntimeError('model.ddpm_model not found')
    bad = [name for name, p in model.ddpm_model.named_parameters() if p.requires_grad]
    if bad:
        print('  DDPM parameters with requires_grad=True:')
        for name in bad[:20]:
            print(f'    {name}')
        raise RuntimeError(f'DDPM is NOT frozen: {len(bad)} parameters')
    print('  DDPM frozen: PASS')


def get_parameter_snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}


def check_parameter_update(model, before):
    current = dict(model.named_parameters())
    changed = []
    unchanged = []

    for name, old in before.items():
        diff = (current[name].detach() - old).abs().max().item()
        if diff > 0:
            changed.append((name, diff))
        else:
            unchanged.append(name)

    print('\n  Parameter update check:')
    print(f'    Changed trainable parameters  : {len(changed):,}')
    print(f'    Unchanged trainable parameters: {len(unchanged):,}')

    if not changed:
        raise RuntimeError('No trainable parameter changed after optimizer update')

    changed.sort(key=lambda x: x[1], reverse=True)

    print('\n  Largest parameter updates:')
    for name, diff in changed[:10]:
        print(f'    {name:<70} max_delta={diff:.8e}')

    print('  Parameter update: PASS')


def check_raw_batch(data_batch):
    if not isinstance(data_batch, dict):
        raise RuntimeError(f'Expected DataLoader batch to be dict, got {type(data_batch)}')

    if 'inputs' not in data_batch or 'data_samples' not in data_batch:
        raise RuntimeError(f'Unexpected batch keys: {list(data_batch.keys())}')

    inputs = data_batch['inputs']
    data_samples = data_batch['data_samples']

    print('\n  Raw DataLoader batch:')
    print(f'    type          : {type(data_batch)}')
    print(f'    keys          : {list(data_batch.keys())}')
    print(f'    inputs type   : {type(inputs)}')

    if not isinstance(inputs, (list, tuple)):
        raise RuntimeError(f'Expected inputs to be list/tuple, got {type(inputs)}')

    print(f'    inputs length : {len(inputs)}')

    if len(inputs) != 1:
        raise RuntimeError(f'Expected batch size 1, got inputs length={len(inputs)}')

    image = inputs[0]

    if not isinstance(image, torch.Tensor):
        raise RuntimeError(f'Expected inputs[0] Tensor, got {type(image)}')

    print(f'    inputs[0]    : shape={tuple(image.shape)}, dtype={image.dtype}, device={image.device}')
    print(f'    data_samples  : {type(data_samples).__name__}, len={len(data_samples)}')

    if image.ndim != 3:
        raise RuntimeError(f'Expected inputs[0] shape [3,H,W], got {tuple(image.shape)}')

    if image.shape[0] != 3:
        raise RuntimeError(f'Expected 3 channels, got {image.shape[0]}')

    if len(data_samples) != 1:
        raise RuntimeError(f'Expected 1 data sample, got {len(data_samples)}')

    print('  Raw DataLoader batch structure: PASS')
    return image, data_samples


def check_gt(data_samples):
    print('\n  Ground-truth check:')

    for i, sample in enumerate(data_samples):
        gt = sample.gt_sem_seg.data
        unique = torch.unique(gt).cpu().tolist()

        print(f'    sample[{i}] GT: shape={tuple(gt.shape)}, dtype={gt.dtype}, unique={unique}')

        if gt.ndim != 3:
            raise RuntimeError(f'GT must be [1,H,W], got {tuple(gt.shape)}')

        if gt.shape[0] != 1:
            raise RuntimeError(f'GT channel must be 1, got {gt.shape[0]}')

        invalid = [int(x) for x in unique if int(x) not in range(9)]
        if invalid:
            raise RuntimeError(f'Invalid GT labels: {invalid}')

    print('  GT label range [0, 8]: PASS')


def print_loss_outputs(loss_outputs):
    print('\n  train_step outputs:')

    for name, value in loss_outputs.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                print(f'    {name:<30} {value.detach().item():.8f}')
            else:
                print(f'    {name:<30} shape={tuple(value.shape)}')
        else:
            print(f'    {name:<30} {value}')


def main():
    config_path = 'DDPM-SegFormer/ddpm_sf5_config.py'
    device = torch.device('cuda:0')

    print('=' * 90)
    print('DDPM-SegFormer-B5 TRUE TRAIN ITERATION SMOKE TEST')
    print('=' * 90)
    print(f'Config : {config_path}')
    print(f'Device : {device}')
    print('=' * 90)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this smoke test')

    print('\n[1/9] Environment')
    print(f'  PyTorch : {torch.__version__}')
    print(f'  CUDA    : {torch.version.cuda}')
    print(f'  GPU     : {torch.cuda.get_device_name(0)}')

    torch.backends.cudnn.benchmark = True

    print('\n[2/9] Registering modules...')

    register_all_modules()

    print('  mmseg modules registered')
    print('  Custom modules imported')

    print('\n[3/9] Loading config...')

    cfg = Config.fromfile(config_path)
    cfg.work_dir = 'DDPM-SegFormer/work_dirs/smoke_test'

    print(f'  Model type : {cfg.model.type}')
    print(f'  Batch size : {cfg.train_dataloader.batch_size}')
    print(f'  Workers    : {cfg.train_dataloader.num_workers}')

    cfg.default_hooks = copy.deepcopy(cfg.default_hooks)
    cfg.custom_hooks = []

    print('\n[4/9] Building Runner...')

    runner = Runner.from_cfg(cfg)
    model = runner.model.to(device)
    model.train()

    print('  Runner built successfully')
    print(f'  Model device: {next(model.parameters()).device}')

    total, trainable, frozen = count_parameters(model)

    print(f'  Total parameters    : {total:,}')
    print(f'  Trainable parameters: {trainable:,}')
    print(f'  Frozen parameters   : {frozen:,}')

    check_ddpm_frozen(model)

    print('\n[5/9] Building REAL OptimWrapper...')

    optim_wrapper = runner.build_optim_wrapper(copy.deepcopy(cfg.optim_wrapper))

    if not isinstance(optim_wrapper, OptimWrapper):
        raise RuntimeError(f'Failed to build real OptimWrapper: {type(optim_wrapper)}')

    optimizer = optim_wrapper.optimizer

    print(f'  OptimWrapper type: {type(optim_wrapper)}')
    print(f'  Optimizer type   : {type(optimizer)}')
    print(f'  Learning rate    : {optimizer.param_groups[0]["lr"]:.8f}')
    print('  OptimWrapper built successfully')

    print('\n[6/9] Fetching ONE REAL training batch...')

    train_loader = runner.train_dataloader

    print(f'  Dataset size : {len(train_loader.dataset)}')
    print(f'  Batch size   : {train_loader.batch_size}')
    print(f'  Num workers  : {train_loader.num_workers}')

    data_batch = next(iter(train_loader))

    print('  Real batch loaded successfully')

    image, data_samples = check_raw_batch(data_batch)
    check_gt(data_samples)

    print('\n  NOTE:')
    print('    Raw DataLoader spatial size is determined by the real pipeline.')
    print('    The raw batch is passed unchanged to model.train_step().')
    print('  Real batch preparation: PASS')

    print('\n[7/9] Running REAL model.train_step()...')

    before = get_parameter_snapshot(model)

    with optim_wrapper.optim_context(model):
        loss_outputs = model.train_step(data_batch, optim_wrapper)

    if not isinstance(loss_outputs, dict):
        raise RuntimeError(f'model.train_step() returned {type(loss_outputs)}, expected dict')

    print_loss_outputs(loss_outputs)

    if 'loss' not in loss_outputs:
        raise RuntimeError(f'model.train_step() output has no "loss": {list(loss_outputs.keys())}')

    loss = loss_outputs['loss']

    if not isinstance(loss, torch.Tensor):
        raise RuntimeError(f'Loss must be Tensor, got {type(loss)}')

    if loss.numel() != 1:
        raise RuntimeError(f'Loss must be scalar, got shape={tuple(loss.shape)}')

    if not torch.isfinite(loss).all():
        raise RuntimeError('train_step returned NaN/Inf loss')

    print('  REAL model.train_step(): PASS')
    print(f'  Final loss: {loss.detach().item():.8f}')

    print('\n[8/9] Verifying optimizer update...')

    check_parameter_update(model, before)
    check_ddpm_frozen(model)

    print('  Optimizer update: PASS')
    print('  DDPM frozen after update: PASS')

    print('\n[9/9] Final checks...')

    torch.cuda.synchronize()

    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f'  Peak CUDA memory: {peak_memory:.2f} GB')

    print('\n' + '=' * 90)
    print('                  TRAIN ITERATION SMOKE TEST PASS')
    print('=' * 90)
    print('✓ Real DataLoader                         PASS')
    print('✓ Real training batch                     PASS')
    print('✓ Raw inputs structure                    PASS')
    print('✓ Real GT labels                          PASS')
    print('✓ Real OptimWrapper                       PASS')
    print('✓ model.train_step()                      PASS')
    print('✓ Real loss                               PASS')
    print('✓ Backward                                PASS')
    print('✓ Optimizer update                        PASS')
    print('✓ Parameters actually changed             PASS')
    print('✓ DDPM remains frozen                     PASS')
    print('=' * 90)
    print('                 ONE REAL TRAIN ITERATION IS VALID')
    print('=' * 90)


if __name__ == '__main__':
    main()
