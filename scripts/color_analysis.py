import os
import json
import argparse
import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(description='Domain Image Color Space Analysis')
    parser.add_argument('--json', type=str, default='submit/domain_labels_test.json')
    parser.add_argument('--output-dir', type=str, default='QuadHead/color_analysis')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--bins', type=int, default=80)
    parser.add_argument('--no-cache', action='store_true', help='Disable image-level cache')
    return parser.parse_args()


def normalize_domain(name):
    s = str(name).strip().lower().replace('_', '').replace('-', '').replace('+', '')
    if 'love' in s:
        return 'LoveDA'
    if 'udd' in s or 'uvdd' in s or 'vdd' in s:
        return 'UDD+VDD'
    return str(name)


def analyze_image(img_path):
    try:
        img = Image.open(img_path).convert('RGB')
        img_np = np.asarray(img, dtype=np.float32)
    except Exception as e:
        print(f"[SKIP] {img_path}: {e}")
        return None

    R, G, B = img_np[:, :, 0], img_np[:, :, 1], img_np[:, :, 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    brightness_mean = float(np.mean(gray))
    brightness_std = float(np.std(gray))
    contrast = brightness_std

    max_c = np.max(img_np, axis=2)
    min_c = np.min(img_np, axis=2)
    delta = max_c - min_c + 1e-8

    saturation = np.where(max_c > 0, delta / (max_c + 1e-8), 0)
    sat_mean = float(np.mean(saturation))
    sat_std = float(np.std(saturation))

    hue = np.zeros_like(max_c)
    mask_r = (max_c == R) & (delta > 1e-3)
    mask_g = (max_c == G) & (delta > 1e-3)
    mask_b = (max_c == B) & (delta > 1e-3)
    hue[mask_r] = ((G[mask_r] - B[mask_r]) / delta[mask_r]) % 6
    hue[mask_g] = ((B[mask_g] - R[mask_g]) / delta[mask_g] + 2) % 6
    hue[mask_b] = ((R[mask_b] - G[mask_b]) / delta[mask_b] + 4) % 6
    hue = hue / 6.0 * 360.0

    meaningful_hue = hue[delta > 5.0]
    hue_mean = float(np.mean(meaningful_hue)) if len(meaningful_hue) else 0.0
    hue_std = float(np.std(meaningful_hue)) if len(meaningful_hue) else 0.0

    luminance = 0.2126 * R + 0.7152 * G + 0.0722 * B
    lum_mean = float(np.mean(luminance))

    return {
        'brightness_mean': brightness_mean,
        'brightness_std': brightness_std,
        'contrast': contrast,
        'saturation_mean': sat_mean,
        'saturation_std': sat_std,
        'hue_mean': hue_mean,
        'hue_std': hue_std,
        'luminance_mean': lum_mean,
    }


def load_cache(cache_path):
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARNING] Cache load failed: {e}")
        return {}


def save_cache(cache, cache_path):
    tmp = cache_path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, separators=(',', ':'))
    os.replace(tmp, cache_path)


def get_cached_result(img_path, cache):
    try:
        p = os.path.abspath(img_path)
        st = os.stat(p)
        item = cache.get(p)
        if item and item.get('mtime_ns') == st.st_mtime_ns and item.get('size') == st.st_size:
            return item['stats']
    except Exception:
        pass
    return None


def update_cache(img_path, result, cache):
    try:
        p = os.path.abspath(img_path)
        st = os.stat(p)
        cache[p] = {'mtime_ns': st.st_mtime_ns, 'size': st.st_size, 'stats': result}
    except Exception:
        pass


def compute_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {'count': 0}
    return {
        'count': int(len(arr)), 'mean': float(np.mean(arr)), 'std': float(np.std(arr)),
        'min': float(np.min(arr)), 'max': float(np.max(arr)),
        'p1': float(np.percentile(arr, 1)), 'p5': float(np.percentile(arr, 5)),
        'p10': float(np.percentile(arr, 10)), 'p25': float(np.percentile(arr, 25)),
        'p50': float(np.percentile(arr, 50)), 'p75': float(np.percentile(arr, 75)),
        'p90': float(np.percentile(arr, 90)), 'p95': float(np.percentile(arr, 95)),
        'p99': float(np.percentile(arr, 99))
    }


def plot_histogram(data_dict, output_dir, bins=80):
    os.makedirs(output_dir, exist_ok=True)
    metrics = [
        ('brightness_mean', 'Brightness Mean (0-255)', 'brightness_hist.png', [0, 255]),
        ('contrast', 'Contrast (Gray Std)', 'contrast_hist.png', None),
        ('saturation_mean', 'Saturation Mean (0-1)', 'saturation_hist.png', [0, 1]),
        ('hue_mean', 'Hue Mean (degrees)', 'hue_hist.png', [0, 360])
    ]
    colors = {'UDD+VDD': '#E74C3C', 'LoveDA': '#3498DB'}
    for key, title, fname, xlim in metrics:
        fig, ax = plt.subplots(figsize=(10, 6))
        for domain_name, values in data_dict[key].items():
            if not values:
                continue
            ax.hist(values, bins=bins, alpha=0.6, label=f'{domain_name} (n={len(values)})',
                    color=colors.get(domain_name, '#2ECC71'), density=True)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(title.split('(')[0].strip(), fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        if xlim:
            ax.set_xlim(xlim)
        plt.tight_layout()
        path = os.path.join(output_dir, fname)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {path}")


def plot_correlation_scatter(data_dict, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = {'UDD+VDD': '#E74C3C', 'LoveDA': '#3498DB'}
    for domain_name in data_dict['brightness_mean'].keys():
        x = np.asarray(data_dict['brightness_mean'][domain_name])
        y = np.asarray(data_dict['saturation_mean'][domain_name])
        axes[0].scatter(x, y, alpha=0.3, s=8, label=domain_name, color=colors.get(domain_name, '#2ECC71'))
    axes[0].set_xlabel('Brightness Mean')
    axes[0].set_ylabel('Saturation Mean')
    axes[0].set_title('Brightness vs Saturation')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for domain_name in data_dict['brightness_mean'].keys():
        x = np.asarray(data_dict['brightness_mean'][domain_name])
        y = np.asarray(data_dict['contrast'][domain_name])
        axes[1].scatter(x, y, alpha=0.3, s=8, label=domain_name, color=colors.get(domain_name, '#2ECC71'))
    axes[1].set_xlabel('Brightness Mean')
    axes[1].set_ylabel('Contrast (Gray Std)')
    axes[1].set_title('Brightness vs Contrast')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'correlation_scatter.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def safe_domain_recommendation(s):
    b = s['brightness_mean']
    c = s['contrast']
    sat = s['saturation_mean']
    h = s['hue_mean']

    b_delta = int(np.clip((b['p75'] - b['p25']) * 0.20, 4, 16))

    cv_c = c['std'] / max(c['mean'], 1e-8)
    c_low = round(float(np.clip(1.0 - cv_c * 0.20, 0.90, 0.98)), 2)
    c_high = round(float(np.clip(1.0 + cv_c * 0.20, 1.02, 1.10)), 2)

    cv_s = sat['std'] / max(sat['mean'], 1e-8)
    s_low = round(float(np.clip(1.0 - cv_s * 0.15, 0.90, 0.97)), 2)
    s_high = round(float(np.clip(1.0 + cv_s * 0.15, 1.03, 1.10)), 2)

    h_delta = int(np.clip(h['std'] * 0.10, 3, 9))

    return {
        'brightness_delta': b_delta,
        'contrast_range': (c_low, c_high),
        'saturation_range': (s_low, s_high),
        'hue_delta': h_delta
    }


def recommend_domain(s):
    b, c, sat, h = s['brightness_mean'], s['contrast'], s['saturation_mean'], s['hue_mean']

    brightness_delta = int(np.clip((b['p75'] - b['p25']) * 0.40, 2, 32))

    cv_c = c['std'] / (c['mean'] + 1e-8)
    contrast_alpha = 0.50
    contrast_range = (
        round(max(0.80, 1.0 - contrast_alpha * cv_c), 2),
        round(min(1.20, 1.0 + contrast_alpha * cv_c), 2)
    )

    cv_s = sat['std'] / (sat['mean'] + 1e-8)
    saturation_alpha = 0.50
    saturation_range = (
        round(max(0.75, 1.0 - saturation_alpha * cv_s), 2),
        round(min(1.25, 1.0 + saturation_alpha * cv_s), 2)
    )

    hue_delta = int(np.clip(h['std'] * 0.20, 2, 20))

    return {
        'brightness_delta': brightness_delta,
        'contrast_range': contrast_range,
        'saturation_range': saturation_range,
        'hue_delta': hue_delta,
    }


def recommend_unified(domain_recs, stats, balance=0.5):
    l, u = domain_recs['LoveDA'], domain_recs['UDD+VDD']

    lb = stats['brightness_mean']['LoveDA']
    ub = stats['brightness_mean']['UDD+VDD']
    natural_min = min(l['brightness_delta'], u['brightness_delta'])
    natural_max = max(l['brightness_delta'], u['brightness_delta'])

    gap = max(0.0, ub['p25'] - lb['p75'])
    gap_limit = gap * 0.5

    upper = min(natural_max, max(natural_min, gap_limit))
    brightness_delta = int(round(natural_min + balance * (upper - natural_min)))
    brightness_delta = max(natural_min, min(natural_max, brightness_delta))

    lh = stats['hue_mean']['LoveDA']
    uh = stats['hue_mean']['UDD+VDD']
    hue_natural_min = min(l['hue_delta'], u['hue_delta'])
    hue_natural_max = max(l['hue_delta'], u['hue_delta'])
    hue_gap = abs(lh['p50'] - uh['p50'])
    hue_gap_limit = hue_gap * 0.25
    hue_upper = min(hue_natural_max, max(hue_natural_min, hue_gap_limit))
    hue_delta = int(round(hue_natural_min + balance * (hue_upper - hue_natural_min)))
    hue_delta = max(hue_natural_min, min(hue_natural_max, hue_delta))

    c_low = max(l['contrast_range'][0], u['contrast_range'][0])
    c_high = min(l['contrast_range'][1], u['contrast_range'][1])
    if c_low > c_high:
        c_low = min(l['contrast_range'][0], u['contrast_range'][0])
        c_high = max(l['contrast_range'][1], u['contrast_range'][1])
    contrast_range = (round(c_low, 2), round(c_high, 2))

    s_low = max(l['saturation_range'][0], u['saturation_range'][0])
    s_high = min(l['saturation_range'][1], u['saturation_range'][1])
    if s_low > s_high:
        s_low = min(l['saturation_range'][0], u['saturation_range'][0])
        s_high = max(l['saturation_range'][1], u['saturation_range'][1])
    saturation_range = (round(s_low, 2), round(s_high, 2))

    return {
        'brightness_delta': brightness_delta,
        'contrast_range': contrast_range,
        'saturation_range': saturation_range,
        'hue_delta': hue_delta,
    }


def print_config(title, rec):
    print(f"\n【{title}】")
    print("dict(type='PhotoMetricDistortion',")
    print(f"     brightness_delta={rec['brightness_delta']},")
    print(f"     contrast_range={rec['contrast_range']},")
    print(f"     saturation_range={rec['saturation_range']},")
    print(f"     hue_delta={rec['hue_delta']})")


def print_domain_difference(stats):
    print("\n" + "=" * 72)
    print("Domain 色域差异")
    print("=" * 72)
    metrics = ['brightness_mean', 'contrast', 'saturation_mean', 'hue_mean']
    for metric in metrics:
        l = stats.get(metric, {}).get('LoveDA')
        u = stats.get(metric, {}).get('UDD+VDD')
        if not l or not u:
            continue
        diff = abs(l['mean'] - u['mean'])
        pooled = np.sqrt((l['std'] ** 2 + u['std'] ** 2) / 2)
        d = diff / max(pooled, 1e-8)
        print(f"{metric:20s}: LoveDA={l['mean']:.3f}, UDD+VDD={u['mean']:.3f}, diff={diff:.3f}, standardized={d:.2f}")


def print_recommendations(stats):
    print("\n" + "=" * 72)
    print("Domain 内部自然变化 → PhotoMetricDistortion 参数")
    print("=" * 72)

    domain_stats = {
        'LoveDA': {k: v['LoveDA'] for k, v in stats.items() if 'LoveDA' in v},
        'UDD+VDD': {k: v['UDD+VDD'] for k, v in stats.items() if 'UDD+VDD' in v}
    }

    domain_recs = {}
    for domain in ['LoveDA', 'UDD+VDD']:
        domain_recs[domain] = recommend_domain(domain_stats[domain])

    unified = recommend_unified(domain_recs, stats)

    for domain in ['LoveDA', 'UDD+VDD']:
        r = domain_recs[domain]
        print(f"\n【{domain} 独立增强】")
        print(f"""dict(
    type='PhotoMetricDistortion',
    brightness_delta={r['brightness_delta']},
    contrast_range={r['contrast_range']},
    saturation_range={r['saturation_range']},
    hue_delta={r['hue_delta']},
)""")

    print("\n【Unified 统一增强】")
    print(f"""dict(
    type='PhotoMetricDistortion',
    brightness_delta={unified['brightness_delta']},
    contrast_range={unified['contrast_range']},
    saturation_range={unified['saturation_range']},
    hue_delta={unified['hue_delta']},
)""")

    print("\n【计算原则】")
    print("  独立Domain：只使用自身IQR / CV / STD，模拟自身内部自然变化。")
    print("  Unified：先计算两个Domain的独立增强尺度，再取共同的保守范围。")
    print("  Brightness/Hue：取两Domain较小的自然变化尺度。")
    print("  Contrast/Saturation：取两Domain范围的交集。")
    print("  不使用Domain之间的P25/P75间隔限制独立增强。")
    print("=" * 72 + "\n")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[INFO] Loading {args.json} ...")
    with open(args.json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = data.get('samples', [])
    if args.max_samples:
        samples = samples[:args.max_samples]
    print(f"[INFO] Total samples: {len(samples)}")

    cache_path = os.path.join(args.output_dir, 'image_stats_cache.json')
    cache = {} if args.no_cache else load_cache(cache_path)
    if not args.no_cache:
        print(f"[INFO] Cache entries: {len(cache)}")

    data_dict = defaultdict(lambda: defaultdict(list))
    failed = 0
    cache_hit = 0
    cache_miss = 0

    for i, sample in enumerate(tqdm(samples, desc='Analyzing images')):
        img_path = sample['image']
        domain_name = normalize_domain(sample.get('domain', sample.get('domain_name', 'Unknown')))

        result = None if args.no_cache else get_cached_result(img_path, cache)
        if result is not None:
            cache_hit += 1
        else:
            cache_miss += 1
            result = analyze_image(img_path)
            if result is None:
                failed += 1
                continue
            if not args.no_cache:
                update_cache(img_path, result, cache)

        for key, val in result.items():
            data_dict[key][domain_name].append(val)

        if not args.no_cache and (i + 1) % 500 == 0:
            save_cache(cache, cache_path)

    if not args.no_cache:
        save_cache(cache, cache_path)
        print(f"[INFO] Cache hit={cache_hit}, miss={cache_miss}, total={cache_hit + cache_miss}")
        print(f"[INFO] Cache saved: {cache_path}")
    if failed:
        print(f"[WARNING] {failed}/{len(samples)} images failed")

    stats = {}
    for key, domain_dict in data_dict.items():
        stats[key] = {domain: compute_stats(values) for domain, values in domain_dict.items()}

    stats_path = os.path.join(args.output_dir, 'stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=4, ensure_ascii=False)
    print(f"[INFO] Stats saved: {stats_path}")

    print("\n[INFO] Generating plots ...")
    plot_histogram(data_dict, args.output_dir, args.bins)
    plot_correlation_scatter(data_dict, args.output_dir)

    print_domain_difference(stats)
    print_recommendations(stats)
    print(f"\n[DONE] Results: {os.path.abspath(args.output_dir)}/")


if __name__ == '__main__':
    main()
