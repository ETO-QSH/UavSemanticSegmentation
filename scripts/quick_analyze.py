"""快速采样分析 — 抽样 500 张统计类别分布"""
import os, sys, random, numpy as np
from PIL import Image
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MASK_DIR = ROOT / "dataset" / "train" / "masks"

LABEL_NAMES = {0:"Ignore",1:"Background",2:"Building",3:"Road",4:"Water",5:"Barren",6:"Vegetation",7:"Agricultural",8:"Vehicle"}
N = 9

mask_files = sorted(os.listdir(MASK_DIR))
sample = random.Random(42).sample(mask_files, min(500, len(mask_files)))

pix = np.zeros(N, dtype=np.int64)
img_cls = defaultdict(int)
total = 0

for i, f in enumerate(sample):
    m = np.array(Image.open(os.path.join(MASK_DIR, f)))
    total += m.size
    for c in range(N):
        cnt = (m==c).sum()
        pix[c] += cnt
    for c in np.unique(m):
        if c > 0: img_cls[c] += 1

print("="*55)
print("  采样分析 (500/6996 张)")
print("="*55)
print(f"\n{'ID':<4} {'类别':<14} {'像素占比':>9} {'图像占比':>9} {'权重':>9}")
print("-"*47)
freq = pix/total
freq_sum = np.sum(freq[1:])
for c in range(N):
    pr = pix[c]/total*100
    ir = img_cls.get(c,0)/len(sample)*100
    w = freq_sum/freq[c]/(N-1) if c>0 and freq[c]>0 else 0
    print(f"{c:<4} {LABEL_NAMES[c]:<14} {pr:>8.2f}% {ir:>8.2f}% {w:>8.4f}")
print(f"\n  采样像素: {total:,}")
