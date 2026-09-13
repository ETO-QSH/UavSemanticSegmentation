import json
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path


FILTER_DOMAIN = 1
FILTER_SPLIT = 'test'

NUM_CLASSES = 9
IGNORE_INDEX = 0

CLASS_IDS = list(range(NUM_CLASSES))
CLASS_LABELS = {0: [0], 1: [1], 2: [2], 3: [3], 4: [4], 5: [5], 6: [6], 7: [7], 8: [8]}

INCLUDE_IGNORE_IN_FREQUENCY = False
JSON_PATH = 'Domain/work_dirs/domain_labels.json'


def main():
    print('=' * 70)
    print('  General Class Weight Calculator')
    print('=' * 70)

    json_path = Path(JSON_PATH)

    if not json_path.exists():
        raise FileNotFoundError(f'JSON not found: {json_path}')

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    mask_paths = []

    for sample in data.get('samples', []):
        if sample.get('split') != FILTER_SPLIT:
            continue
        if FILTER_DOMAIN is not None and sample.get('domain') != FILTER_DOMAIN:
            continue
        mask_paths.append(sample['mask_path'])

    print(f'Filter split:  {FILTER_SPLIT}')
    print(f'Filter domain: {FILTER_DOMAIN}')
    print(f'Number of masks: {len(mask_paths)}')

    if len(mask_paths) == 0:
        raise RuntimeError('No matching masks found.')

    class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    total_pixels = 0
    ignore_pixels = 0

    for mask_path in tqdm(mask_paths, desc='Counting pixels'):
        mask = np.array(Image.open(mask_path))

        if mask.ndim > 2:
            mask = mask.squeeze()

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

    print('-' * 70)
    print('Pixel Statistics')
    print('-' * 70)

    for class_id in CLASS_IDS:
        print(f'Class {class_id:<3}: {class_pixel_counts[class_id]:>15,}')

    print(f'Ignore pixels: {ignore_pixels:,}')
    print(f'Valid pixels:  {total_pixels:,}')
    print(f'Counted pixels: {sum(class_pixel_counts):,}')

    if total_pixels == 0:
        raise RuntimeError('No valid pixels found.')

    freq = np.zeros(NUM_CLASSES, dtype=np.float64)

    for class_id in CLASS_IDS:
        freq[class_id] = class_pixel_counts[class_id] / total_pixels

    print('-' * 70)
    print('Class Frequency')
    print('-' * 70)

    for class_id in CLASS_IDS:
        print(f'Class {class_id:<3}: {freq[class_id]:.8f}')

    valid_classes = [class_id for class_id in CLASS_IDS if class_id != IGNORE_INDEX and freq[class_id] > 0]

    if not valid_classes:
        raise RuntimeError('No valid classes with non-zero frequency.')

    freq_sum = sum(freq[class_id] for class_id in valid_classes)

    weights = np.zeros(NUM_CLASSES, dtype=np.float64)

    for class_id in valid_classes:
        weights[class_id] = freq_sum / freq[class_id] / len(valid_classes)

    weights[IGNORE_INDEX] = 0.0

    print('-' * 70)
    print('Class Weight')
    print('-' * 70)

    for class_id in CLASS_IDS:
        print(f'Class {class_id:<3}: {weights[class_id]:.8f}')

    print('-' * 70)
    print('Config')
    print('-' * 70)

    weight_string = ', '.join(f'{weights[class_id]:.4f}' for class_id in CLASS_IDS)

    print(f'class_weight = [{weight_string}]')


if __name__ == '__main__':
    main()
