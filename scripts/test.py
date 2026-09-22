import torch
from pathlib import Path
from collections import Counter


CHECKPOINT = Path('submit/work_dirs/upernet_swin_uvdd/best_26.pth')


def inspect_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    print('=' * 80)
    print('Checkpoint inspection')
    print('=' * 80)
    print(f'Path: {checkpoint_path}')
    print(f'Type: {type(checkpoint)}')

    if not isinstance(checkpoint, dict):
        print('Checkpoint 不是 dict，无法按 state_dict 结构提取')
        return

    print(f'Top-level keys: {list(checkpoint.keys())}')

    state_dict = checkpoint.get('state_dict', None)

    if state_dict is None:
        print('\n没有 state_dict')

        tensor_keys = [k for k, v in checkpoint.items() if torch.is_tensor(v)]
        print(f'Top-level tensor keys: {len(tensor_keys)}')

        if tensor_keys:
            print('\nSample tensor keys:')
            for key in tensor_keys[:30]:
                print(f'  {key}')

        return

    print(f'\nstate_dict type: {type(state_dict)}')
    print(f'state_dict keys: {len(state_dict)}')

    tensor_items = [(k, v) for k, v in state_dict.items() if torch.is_tensor(v)]

    print(f'Tensor keys: {len(tensor_items)}')

    prefixes = Counter()

    for key, value in tensor_items:
        key = key.removeprefix('module.')
        prefixes[key.split('.')[0]] += 1

    print('\n' + '=' * 80)
    print('State dict prefixes')
    print('=' * 80)

    for prefix, count in prefixes.most_common():
        params = sum(v.numel() for k, v in tensor_items if k.removeprefix('module.').startswith(prefix + '.'))
        print(f'{prefix:<30} keys={count:>5} params={params:>15,}')

    print('\n' + '=' * 80)
    print('First 30 tensor keys')
    print('=' * 80)

    for key, value in tensor_items[:30]:
        print(f'{key:<80} shape={tuple(value.shape)} dtype={value.dtype}')

    total_params = sum(v.numel() for _, v in tensor_items)
    total_bytes = sum(v.numel() * v.element_size() for _, v in tensor_items)

    print('\n' + '=' * 80)
    print('Summary')
    print('=' * 80)
    print(f'Total params : {total_params:,}')
    print(f'Total size   : {total_bytes / 1024 ** 2:.2f} MB')
    print('=' * 80)


if __name__ == '__main__':
    inspect_checkpoint(CHECKPOINT)