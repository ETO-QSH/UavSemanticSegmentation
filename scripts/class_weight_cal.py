import json
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path


JSON_PATH = 'submit/domain_labels_test.json'

NUM_CLASSES = 9
IGNORE_INDEX = 0

CLASS_IDS = list(range(NUM_CLASSES))
CLASS_LABELS = {0: [0], 1: [1], 2: [2], 3: [3], 4: [4], 5: [5], 6: [6], 7: [7], 8: [8]}

INCLUDE_IGNORE_IN_FREQUENCY = False

DOMAIN = 'loveda'

SPLITS = ['train', 'val', 'test-1', 'test-2']

GT_MASK_DIR = Path('cheater/TestOrganized/masks')


def get_mask_path(sample, split):
    if split in ['train', 'val']:
        mask_path = sample.get('mask')

        if mask_path is None:
            return None

        return Path(mask_path)

    image_name = sample.get('name')

    if image_name is None:
        image_name = Path(sample['image']).name

    return GT_MASK_DIR / image_name


def calculate_split(samples, split):
    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    total_pixels = 0
    ignore_pixels = 0
    valid_images = 0
    skipped_images = 0

    for sample in tqdm(samples, desc=f'Counting {split}', ncols=100):
        mask_path = get_mask_path(sample, split)

        if mask_path is None or not mask_path.exists():
            skipped_images += 1
            continue

        mask = np.array(Image.open(mask_path))

        if mask.ndim > 2:
            mask = mask.squeeze()

        mask = mask.astype(np.int64)

        ignore_count = np.sum(mask == IGNORE_INDEX)
        ignore_pixels += ignore_count

        for class_id in CLASS_IDS:
            label_ids = CLASS_LABELS.get(class_id, [])

            if not label_ids:
                continue

            class_pixel_counts[class_id] += np.sum(np.isin(mask, label_ids))

        if INCLUDE_IGNORE_IN_FREQUENCY:
            total_pixels += mask.size
        else:
            total_pixels += mask.size - ignore_count

        valid_images += 1

    if total_pixels == 0:
        raise RuntimeError(f'{split}: no valid pixels found.')

    freq = np.zeros(NUM_CLASSES, dtype=np.float64)

    for class_id in CLASS_IDS:
        freq[class_id] = class_pixel_counts[class_id] / total_pixels

    valid_classes = [
        class_id
        for class_id in CLASS_IDS
        if class_id != IGNORE_INDEX and freq[class_id] > 0
    ]

    if not valid_classes:
        raise RuntimeError(f'{split}: no valid classes with non-zero frequency.')

    freq_sum = sum(freq[class_id] for class_id in valid_classes)

    weights = np.zeros(NUM_CLASSES, dtype=np.float64)

    for class_id in valid_classes:
        weights[class_id] = freq_sum / freq[class_id] / len(valid_classes)

    weights[IGNORE_INDEX] = 0.0

    return {
        'counts': class_pixel_counts,
        'freq': freq,
        'weights': weights,
        'total_pixels': total_pixels,
        'ignore_pixels': ignore_pixels,
        'valid_images': valid_images,
        'skipped_images': skipped_images
    }


def print_result(split, result):
    counts = result['counts']
    freq = result['freq']
    weights = result['weights']

    print()
    print('=' * 100)
    print(f'{split} | LoveDA')
    print('=' * 100)

    print(f'Images        : {result["valid_images"]}')
    print(f'Skipped       : {result["skipped_images"]}')
    print(f'Total pixels  : {result["total_pixels"]:,}')
    print(f'Ignore pixels : {result["ignore_pixels"]:,}')
    print()

    print(f'{"Class":<8}{"Label":<15}{"Pixels":>18}{"Frequency":>15}{"Weight":>15}')
    print('-' * 75)

    class_names = {
        0: 'ignore',
        1: 'background',
        2: 'building',
        3: 'road',
        4: 'water',
        5: 'barren',
        6: 'vegetation',
        7: 'agricultural',
        8: 'vehicle'
    }

    for class_id in CLASS_IDS:
        print(
            f'{class_id:<8}'
            f'{class_names[class_id]:<15}'
            f'{counts[class_id]:>18,}'
            f'{freq[class_id]:>14.8f}'
            f'{weights[class_id]:>14.8f}'
        )

    print('-' * 75)

    weight_string = ', '.join(
        f'{weights[class_id]:.4f}'
        for class_id in CLASS_IDS
    )

    print(f'class_weight = [{weight_string}]')


def print_comparison(results):
    class_names = {
        0: 'ignore',
        1: 'background',
        2: 'building',
        3: 'road',
        4: 'water',
        5: 'barren',
        6: 'vegetation',
        7: 'agricultural',
        8: 'vehicle'
    }

    print()
    print()
    print('=' * 120)
    print('LoveDA Class Frequency Comparison')
    print('=' * 120)

    print(
        f'{"Class":<15}'
        f'{"train":>18}'
        f'{"val":>18}'
        f'{"test-1":>18}'
        f'{"test-2":>18}'
    )

    print('-' * 95)

    for class_id in range(1, 9):
        values = []

        for split in SPLITS:
            values.append(results[split]['freq'][class_id] * 100)

        print(
            f'{class_names[class_id]:<15}'
            f'{values[0]:>17.4f}%'
            f'{values[1]:>17.4f}%'
            f'{values[2]:>17.4f}%'
            f'{values[3]:>17.4f}%'
        )

    print()
    print('=' * 120)
    print('Class Weight Comparison')
    print('=' * 120)

    print(
        f'{"Class":<15}'
        f'{"train":>18}'
        f'{"val":>18}'
        f'{"test-1":>18}'
        f'{"test-2":>18}'
    )

    print('-' * 95)

    for class_id in range(1, 9):
        values = []

        for split in SPLITS:
            values.append(results[split]['weights'][class_id])

        print(
            f'{class_names[class_id]:<15}'
            f'{values[0]:>18.4f}'
            f'{values[1]:>18.4f}'
            f'{values[2]:>18.4f}'
            f'{values[3]:>18.4f}'
        )

    print()
    print('=' * 120)
    print('Config Comparison')
    print('=' * 120)

    for split in SPLITS:
        weights = results[split]['weights']

        weight_string = ', '.join(
            f'{weights[class_id]:.4f}'
            for class_id in CLASS_IDS
        )

        print(f'{split:<10}: class_weight = [{weight_string}]')


def main():
    print('=' * 100)
    print('LoveDA Train / Val / Test-1 / Test-2 Class Distribution + Class Weight')
    print('=' * 100)
    print(f'JSON       : {JSON_PATH}')
    print(f'Domain     : {DOMAIN}')
    print(f'GT mask dir: {GT_MASK_DIR}')
    print()

    json_path = Path(JSON_PATH)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON not found: {json_path}')

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('samples', [])

    split_samples = {}

    for split in SPLITS:
        split_samples[split] = [
            sample
            for sample in samples
            if sample.get('split') == split
            and sample.get('domain') == DOMAIN
        ]

        print(
            f'[JSON] split={split:<6} '
            f'domain={DOMAIN:<6} '
            f'samples={len(split_samples[split])}'
        )

    results = {}

    for split in SPLITS:
        results[split] = calculate_split(
            split_samples[split],
            split
        )

        print_result(
            split,
            results[split]
        )

    print_comparison(results)


if __name__ == '__main__':
    main()