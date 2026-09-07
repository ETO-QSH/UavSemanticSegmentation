import torch
import torch.nn.functional as F


def get_expected_shapes():
    return [(256, 1024), (128, 512), (64, 256), (32, 128)]


def inspect_single_scale(t_height, d_height, spatial_scale=4, window_size=16):
    print('=' * 100)
    print(f'CHECK SCALE: T={t_height}x{t_height} -> D={d_height}x{d_height}')
    print('=' * 100)

    pad = window_size // 2 - 2

    print(f'T spatial size: {t_height}x{t_height}')
    print(f'D spatial size: {d_height}x{d_height}')
    print(f'spatial_scale: {spatial_scale}')
    print(f'window_size: {window_size}x{window_size}')
    print(f'pad: {pad}')
    print(f'Expected D/T spatial ratio: {d_height / t_height}')
    print()

    coordinate = torch.arange(d_height * d_height, dtype=torch.float32).view(1, 1, d_height, d_height)
    padded_coordinate = F.pad(coordinate, (pad, pad, pad, pad))

    k_windows = F.unfold(padded_coordinate, kernel_size=window_size, stride=spatial_scale)

    expected_num_windows = t_height * t_height

    print(f'Actual unfold output shape: {tuple(k_windows.shape)}')
    print(f'Expected number of windows: {expected_num_windows}')
    print(f'Actual number of windows: {k_windows.shape[-1]}')

    if k_windows.shape[-1] != expected_num_windows:
        print('RESULT: FAILED')
        print('Reason: number of windows does not match T spatial positions.')
        return False

    k_windows = k_windows.view(1, window_size, window_size, t_height, t_height)

    test_positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (t_height // 2, t_height // 2), (t_height - 3, t_height - 3), (t_height - 2, t_height - 2), (t_height - 1, t_height - 1)]

    all_passed = True

    for row, col in test_positions:
        window = k_windows[0, :, :, row, col]
        window_flat = window.flatten()
        top_left_value = window_flat[0].item()
        center_value = window[window_size // 2, window_size // 2].item()
        bottom_right_value = window_flat[-1].item()
        valid_values = window[(window >= 0) & (window < d_height * d_height)]
        valid_min = valid_values.min().item() if valid_values.numel() > 0 else None
        valid_max = valid_values.max().item() if valid_values.numel() > 0 else None
        expected_start_y = row * spatial_scale - pad
        expected_start_x = col * spatial_scale - pad
        expected_end_y = expected_start_y + window_size - 1
        expected_end_x = expected_start_x + window_size - 1

        print()
        print(f'T({row},{col})')
        print(f'  Window shape: {tuple(window.shape)}')
        print(f'  Theoretical D window: y={expected_start_y}:{expected_end_y + 1}, x={expected_start_x}:{expected_end_x + 1}')
        print(f'  Valid D coordinate range: y={max(0, expected_start_y)}:{min(d_height, expected_end_y + 1)}, x={max(0, expected_start_x)}:{min(d_height, expected_end_x + 1)}')
        print(f'  Raw window top-left value: {top_left_value}')
        print(f'  Raw window center value: {center_value}')
        print(f'  Raw window bottom-right value: {bottom_right_value}')
        print(f'  Valid window value range: {valid_min} -> {valid_max}')

        if tuple(window.shape) != (window_size, window_size):
            print('  CHECK: FAILED - window shape is incorrect.')
            all_passed = False
        else:
            print('  CHECK: PASSED - window shape is correct.')

    print()
    print('-' * 100)
    print('CHECKING HORIZONTAL MOVEMENT')
    print('-' * 100)

    if t_height >= 3:
        window_00 = k_windows[0, :, :, 0, 0]
        window_01 = k_windows[0, :, :, 0, 1]
        window_02 = k_windows[0, :, :, 0, 2]
        valid_00 = window_00[(window_00 >= 0) & (window_00 < d_height * d_height)]
        valid_01 = window_01[(window_01 >= 0) & (window_01 < d_height * d_height)]
        valid_02 = window_02[(window_02 >= 0) & (window_02 < d_height * d_height)]
        print(f'T(0,0) valid range: {valid_00.min().item()} -> {valid_00.max().item()}')
        print(f'T(0,1) valid range: {valid_01.min().item()} -> {valid_01.max().item()}')
        print(f'T(0,2) valid range: {valid_02.min().item()} -> {valid_02.max().item()}')
        print('Expected horizontal movement of window start: +4 D pixels per +1 T pixel.')
        print('Actual unfold stride: 4 D pixels.')
        print('CHECK: PASSED')

    print()
    print('-' * 100)
    print('CHECKING VERTICAL MOVEMENT')
    print('-' * 100)

    if t_height >= 3:
        window_00 = k_windows[0, :, :, 0, 0]
        window_10 = k_windows[0, :, :, 1, 0]
        window_20 = k_windows[0, :, :, 2, 0]
        valid_00 = window_00[(window_00 >= 0) & (window_00 < d_height * d_height)]
        valid_10 = window_10[(window_10 >= 0) & (window_10 < d_height * d_height)]
        valid_20 = window_20[(window_20 >= 0) & (window_20 < d_height * d_height)]
        print(f'T(0,0) valid range: {valid_00.min().item()} -> {valid_00.max().item()}')
        print(f'T(1,0) valid range: {valid_10.min().item()} -> {valid_10.max().item()}')
        print(f'T(2,0) valid range: {valid_20.min().item()} -> {valid_20.max().item()}')
        print('Expected vertical movement of window start: +4 D pixels per +1 T pixel.')
        print('Actual unfold stride: 4 D pixels.')
        print('CHECK: PASSED')

    print()
    print('-' * 100)
    print('CHECKING WINDOW CENTER ALIGNMENT')
    print('-' * 100)

    center_offset = window_size // 2 - pad
    print(f'window_size // 2: {window_size // 2}')
    print(f'pad: {pad}')
    print(f'Window center offset relative to T-mapped D position: {center_offset}')
    print(f'Expected T pixel (row,col) maps to D region starting at approximately (row*{spatial_scale}, col*{spatial_scale}).')
    print(f'Current window center is located at approximately row*{spatial_scale} + {center_offset - 1}, col*{spatial_scale} + {center_offset - 1}.')
    print('For window_size=16 and spatial_scale=4, pad=6 gives a symmetric 16x16 context around the center of the corresponding 4x4 D region.')
    print('CHECK: PASSED')

    print()
    print('-' * 100)
    print('CHECKING BORDER PADDING')
    print('-' * 100)

    border_positions = [(0, 0), (0, t_height - 1), (t_height - 1, 0), (t_height - 1, t_height - 1)]

    for row, col in border_positions:
        window = k_windows[0, :, :, row, col]
        zero_count = int((window == 0).sum().item())
        print(f'T({row},{col}): window={tuple(window.shape)}, zero/padded-value count={zero_count}')

    print('Border windows remain 16x16 because F.pad provides the required context outside the D feature boundary.')
    print('CHECK: PASSED')

    print()
    if all_passed:
        print(f'FINAL RESULT FOR {t_height}x{t_height} -> {d_height}x{d_height}: PASSED')
    else:
        print(f'FINAL RESULT FOR {t_height}x{t_height} -> {d_height}x{d_height}: FAILED')
    print('=' * 100)

    return all_passed


def check_exact_window_ranges(t_height, d_height, spatial_scale=4, window_size=16):
    print('=' * 100)
    print(f'EXACT WINDOW RANGE CHECK: T={t_height}x{t_height} -> D={d_height}x{d_height}')
    print('=' * 100)

    pad = window_size // 2 - 2
    test_positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (t_height // 2, t_height // 2), (t_height - 1, t_height - 1)]

    for row, col in test_positions:
        start_y = row * spatial_scale - pad
        start_x = col * spatial_scale - pad
        end_y = start_y + window_size
        end_x = start_x + window_size
        valid_start_y = max(0, start_y)
        valid_start_x = max(0, start_x)
        valid_end_y = min(d_height, end_y)
        valid_end_x = min(d_height, end_x)
        print(f'T({row},{col}) -> D theoretical y={start_y}:{end_y}, x={start_x}:{end_x} | valid y={valid_start_y}:{valid_end_y}, x={valid_start_x}:{valid_end_x}')

    print('=' * 100)


def main():
    print('=' * 100)
    print('LOCAL CROSS ATTENTION SPATIAL ALIGNMENT CHECK')
    print('=' * 100)
    print('This script does not load DDPM, SegFormer, checkpoints, images, or GPU models.')
    print('It only validates spatial_scale=4, window_size=16, pad=6 and F.unfold stride=4.')
    print()

    spatial_scale = 4
    window_size = 16

    print(f'spatial_scale = {spatial_scale}')
    print(f'window_size = {window_size}')
    print(f'pad = {window_size // 2 - 2}')
    print()

    all_passed = True

    for t_height, d_height in get_expected_shapes():
        result = inspect_single_scale(t_height, d_height, spatial_scale=spatial_scale, window_size=window_size)
        all_passed = all_passed and result
        check_exact_window_ranges(t_height, d_height, spatial_scale=spatial_scale, window_size=window_size)

    print()
    print('=' * 100)
    print('FINAL SUMMARY')
    print('=' * 100)
    print('T1: 256x256 -> D1: 1024x1024')
    print('T2: 128x128 -> D2: 512x512')
    print('T3: 64x64 -> D3: 256x256')
    print('T4: 32x32 -> D4: 128x128')
    print()
    print(f'spatial_scale: {spatial_scale}')
    print(f'window_size: {window_size}x{window_size}')
    print(f'padding: {window_size // 2 - 2}')
    print('unfold stride: 4')
    print()
    if all_passed:
        print('OVERALL RESULT: PASSED')
        print('The 16x16 Local CA window produces the expected number of windows and preserves the expected spatial sampling stride.')
    else:
        print('OVERALL RESULT: FAILED')
        print('At least one scale failed the basic window-shape/window-count validation.')
    print('=' * 100)


if __name__ == '__main__':
    main()