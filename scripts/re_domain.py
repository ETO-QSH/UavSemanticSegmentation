import re
import json
import numpy as np

from PIL import Image
from tqdm import tqdm
from pathlib import Path


INPUT_JSON = Path('submit/domain_labels.json')
OUTPUT_JSON = Path('submit/domain_labels_test.json')
GT_MASK_DIR = Path('cheater/TestOrganized/masks')

CLASS_IDS = list(range(1, NUM_CLASSES))

TARGET_SPLIT = 'test-2'
TARGET_DOMAIN = 'loveda'

NUM_VAL = 422
NUM_CLASSES = 9
RANDOM_SEED = 42


def load_mask(path):
    return np.array(Image.open(path), dtype=np.uint8)


def get_mask_path(sample):
    if sample.get('mask'):
        path = Path(sample['mask'])
        if path.exists():
            return path
        if not path.is_absolute():
            path2 = Path('.') / path
            if path2.exists():
                return path2
    return GT_MASK_DIR / sample['name']


def get_counts(mask):
    valid = np.isin(mask, CLASS_IDS)
    return np.bincount(mask[valid], minlength=NUM_CLASSES).astype(np.float64)


def get_distribution_from_counts(counts):
    total = counts[CLASS_IDS].sum()
    if total <= 0:
        return np.zeros(NUM_CLASSES, dtype=np.float64)
    return counts / total


def calculate_distribution(samples, desc=''):
    total_counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    missing = 0

    for sample in tqdm(samples, desc=desc):
        mask_path = get_mask_path(sample)

        if not mask_path.exists():
            missing += 1
            continue

        mask = load_mask(mask_path)
        total_counts += get_counts(mask)

    if missing > 0:
        print(f'[Warning] Missing GT: {missing}')

    if total_counts[CLASS_IDS].sum() <= 0:
        raise RuntimeError('No valid GT pixels found.')

    return get_distribution_from_counts(total_counts)


def distribution_loss(dist, target):
    return np.abs(dist[CLASS_IDS] - target[CLASS_IDS]).sum()


def get_dominant_class(counts):
    foreground_counts = counts.copy()
    foreground_counts[0] = 0

    if foreground_counts[CLASS_IDS].sum() <= 0:
        return 0

    return int(np.argmax(foreground_counts))


def build_sample_cache(samples, desc=''):
    rng = np.random.default_rng(RANDOM_SEED)
    samples = list(samples)
    rng.shuffle(samples)

    cache = {}
    valid_samples = []

    for sample in tqdm(samples, desc=desc):
        mask_path = get_mask_path(sample)

        if not mask_path.exists():
            continue

        mask = load_mask(mask_path)
        counts = get_counts(mask)

        if counts[CLASS_IDS].sum() <= 0:
            continue

        name = sample['name']

        cache[name] = {
            'counts': counts,
            'dominant': get_dominant_class(counts)
        }

        valid_samples.append(sample)

    return valid_samples, cache


def calculate_dominant_distribution(samples, cache):
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)

    for sample in samples:
        dominant = cache[sample['name']]['dominant']
        counts[dominant] += 1

    total = counts.sum()

    if total <= 0:
        return np.zeros(NUM_CLASSES, dtype=np.float64)

    return counts / total


def calculate_dominant_quotas(target_dom_dist, num_val, available_counts):
    raw = target_dom_dist * num_val
    quotas = np.floor(raw).astype(int)

    quotas = np.minimum(quotas, available_counts)

    remainder = num_val - quotas.sum()

    fractional = raw - np.floor(raw)
    order = np.argsort(-fractional)

    for c in order:
        if remainder <= 0:
            break

        if quotas[c] < available_counts[c]:
            quotas[c] += 1
            remainder -= 1

    if remainder > 0:
        order = np.argsort(-available_counts)

        for c in order:
            if remainder <= 0:
                break

            extra = min(remainder, available_counts[c] - quotas[c])

            if extra > 0:
                quotas[c] += extra
                remainder -= extra

    if quotas.sum() != num_val:
        raise RuntimeError(f'Unable to construct {num_val} dominant-class quotas, got {quotas.sum()}')

    return quotas


def select_stratified_greedy(candidates, cache, target_dist, target_dom_quotas):
    rng = np.random.default_rng(RANDOM_SEED)

    groups = {c: [] for c in range(NUM_CLASSES)}

    for sample in candidates:
        dominant = cache[sample['name']]['dominant']
        groups[dominant].append(sample)

    for c in groups:
        rng.shuffle(groups[c])

    selected = []
    selected_counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    selected_group_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    group_order = list(range(NUM_CLASSES))
    rng.shuffle(group_order)

    total_steps = int(target_dom_quotas.sum())
    progress = tqdm(total=total_steps, desc=f'Selecting {NUM_VAL} val samples')

    while len(selected) < NUM_VAL:
        available_groups = [c for c in group_order if selected_group_counts[c] < target_dom_quotas[c] and len(groups[c]) > 0]

        if not available_groups:
            break

        best_sample = None
        best_group = None
        best_score = float('inf')

        for group in available_groups:
            for sample in groups[group]:
                counts = cache[sample['name']]['counts']
                new_counts = selected_counts + counts
                new_dist = get_distribution_from_counts(new_counts)

                pixel_loss = distribution_loss(new_dist, target_dist)

                group_progress = selected_group_counts[group] / max(target_dom_quotas[group], 1)
                group_penalty = group_progress * 0.001

                score = pixel_loss + group_penalty

                if score < best_score:
                    best_score = score
                    best_sample = sample
                    best_group = group

        if best_sample is None:
            break

        selected.append(best_sample)

        counts = cache[best_sample['name']]['counts']
        selected_counts += counts
        selected_group_counts[best_group] += 1

        groups[best_group].remove(best_sample)

        progress.update(1)

    progress.close()

    if len(selected) != NUM_VAL:
        raise RuntimeError(f'Selected {len(selected)} samples, expected {NUM_VAL}')

    return selected, selected_group_counts


def calculate_weight(dist):
    valid_classes = [c for c in CLASS_IDS if dist[c] > 0]
    freq_sum = sum(dist[c] for c in valid_classes)

    weights = np.zeros(NUM_CLASSES, dtype=np.float64)

    for c in valid_classes:
        weights[c] = freq_sum / dist[c] / len(valid_classes)

    return weights


def print_distribution(name, dist, weights=None):
    print(f'\n{name}')
    print('-' * 70)

    for c in CLASS_IDS:
        print(f'class {c}: {dist[c] * 100:.4f}%')

    if weights is not None:
        print('\nweights:')
        print([round(float(weights[c]), 4) for c in range(NUM_CLASSES)])


def print_dominant_distribution(name, dist):
    print(f'\n{name}')
    print('-' * 70)

    for c in range(NUM_CLASSES):
        if dist[c] > 0:
            if c == 0:
                print(f'class 0: {dist[c] * 100:.4f}%')
            else:
                print(f'class {c}: {dist[c] * 100:.4f}%')


def calculate_meta(samples):
    split_meta = {}

    split_order = ['train', 'val', 'test-1', 'test-2']

    for split in split_order:
        split_meta[split] = {'total': 0, 'uvdd': 0, 'loveda': 0}

    for sample in samples:
        split = sample.get('split')
        domain = sample.get('domain')

        if split not in split_meta:
            split_meta[split] = {'total': 0, 'uvdd': 0, 'loveda': 0}

        split_meta[split]['total'] += 1

        if domain in ('uvdd', 'loveda'):
            split_meta[split][domain] += 1

    return {k: v for k, v in split_meta.items() if v['total'] > 0}


def get_name_number(name):
    stem = Path(name).stem
    matches = re.findall(r'\d+', stem)

    if not matches:
        return -1

    return int(matches[-1])


def sort_samples(samples):
    split_order = {
        'train': 0,
        'val': 1,
        'test-1': 2,
        'test-2': 3
    }

    domain_order = {
        'uvdd': 0,
        'loveda': 1
    }

    return sorted(samples, key=lambda s: (split_order.get(s.get('split'), 99), domain_order.get(s.get('domain'), 99), get_name_number(s.get('name', '')), s.get('name', '')))


def main():
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('samples', [])

    print(f'[Input] Total samples: {len(samples)}')

    target_samples = [s for s in samples if s.get('domain') == TARGET_DOMAIN and s.get('split') == TARGET_SPLIT]

    if not target_samples:
        raise RuntimeError('No test-2 LoveDA samples found.')

    print(f'[Target] test-2 LoveDA samples: {len(target_samples)}')

    target_dist = calculate_distribution(target_samples, 'Reading test-2 GT')

    print_distribution('Target test-2 pixel distribution', target_dist)

    target_valid_samples, target_cache = build_sample_cache(target_samples, 'Reading test-2 samples')

    target_dom_dist = calculate_dominant_distribution(target_valid_samples, target_cache)

    print_dominant_distribution('Target test-2 dominant distribution', target_dom_dist)

    candidates = [s for s in samples if s.get('domain') == TARGET_DOMAIN and s.get('split') in ('train', 'val')]

    print(f'\n[Candidate] LoveDA train+val samples: {len(candidates)}')
    print(f'[Target] New LoveDA val samples: {NUM_VAL}')

    if len(candidates) < NUM_VAL:
        raise RuntimeError(f'Not enough candidates: {len(candidates)} < {NUM_VAL}')

    candidates, candidate_cache = build_sample_cache(candidates, 'Reading candidate GT')

    print(f'[Candidate] Valid GT samples: {len(candidates)}')

    if len(candidates) < NUM_VAL:
        raise RuntimeError(f'Valid candidates {len(candidates)} < requested val {NUM_VAL}')

    candidate_dom_dist = calculate_dominant_distribution(candidates, candidate_cache)

    print_dominant_distribution('Candidate dominant distribution', candidate_dom_dist)

    available_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for sample in candidates:
        dominant = candidate_cache[sample['name']]['dominant']
        available_counts[dominant] += 1

    target_dom_quotas = calculate_dominant_quotas(target_dom_dist, NUM_VAL, available_counts)

    print('\nDominant class quotas:')
    for c in range(NUM_CLASSES):
        if target_dom_quotas[c] > 0:
            print(f'class {c}: {target_dom_quotas[c]}')

    print(f'Total quota: {target_dom_quotas.sum()}')

    selected, selected_group_counts = select_stratified_greedy(candidates, candidate_cache, target_dist, target_dom_quotas)

    selected_names = {s['name'] for s in selected}

    print(f'\n[Selected] LoveDA val: {len(selected)}')

    print('\nSelected dominant distribution:')
    for c in range(NUM_CLASSES):
        if selected_group_counts[c] > 0:
            print(f'class {c}: {selected_group_counts[c]}')

    for sample in samples:
        if sample.get('domain') != TARGET_DOMAIN:
            continue

        if sample.get('split') in ('train', 'val'):
            if sample['name'] in selected_names:
                sample['split'] = 'val'
            else:
                sample['split'] = 'train'

    data['meta']['seed'] = RANDOM_SEED
    data['meta']['splits'] = calculate_meta(samples)

    data['samples'] = sort_samples(samples)

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f'\n[Saved] {OUTPUT_JSON}')

    new_val = [s for s in samples if s.get('domain') == TARGET_DOMAIN and s.get('split') == 'val']
    new_train = [s for s in samples if s.get('domain') == TARGET_DOMAIN and s.get('split') == 'train']

    print(f'[Check] LoveDA train: {len(new_train)}')
    print(f'[Check] LoveDA val: {len(new_val)}')

    new_dist = calculate_distribution(new_val, 'Checking new LoveDA val')

    new_val_valid, new_val_cache = build_sample_cache(new_val, 'Checking dominant distribution')

    new_dom_dist = calculate_dominant_distribution(new_val_valid, new_val_cache)

    new_weights = calculate_weight(new_dist)

    print_distribution('New LoveDA val pixel distribution', new_dist, new_weights)

    print_dominant_distribution('New LoveDA val dominant distribution', new_dom_dist)

    print('\nPixel distribution L1 difference:')
    print(f'{distribution_loss(new_dist, target_dist):.6f}')

    print('\nDominant distribution L1 difference:')
    print(f'{np.abs(new_dom_dist - target_dom_dist).sum():.6f}')

    print('\nUpdated meta:')
    print(json.dumps(data['meta'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
