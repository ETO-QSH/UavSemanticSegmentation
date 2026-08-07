import os
import sys
import json
import numpy as np

from PIL import Image
from pathlib import Path
from collections import defaultdict


ROOT = Path("../")
LABELS = json.load(open(ROOT / "metrics" / "labels.json"))
LABEL_NAMES = {int(k): v for k, v in LABELS["LABEL_NAMES"].items()}
NUM_CLASSES = LABELS["NUM_CLASSES"]
TRAIN_MASK_DIR = ROOT / "dataset" / "train" / "masks"
TEST1_DIR = ROOT / "dataset" / "test-1" / "images"
TRAIN_MASK_DIR = ROOT / "dataset" / "train" / "masks"
TEST1_DIR = ROOT / "dataset" / "test-1" / "images"
LABEL_NAMES = {0:"Ignore",1:"Background",2:"Building",3:"Road",4:"Water",5:"Barren",6:"Vegetation",7:"Agricultural",8:"Vehicle"}
NUM_CLASSES = 9

mask_files = sorted(os.listdir(TRAIN_MASK_DIR))
class_pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
class_image_counts = defaultdict(int)
complexity = defaultdict(int)
total_pixels = 0

print("=" * 60)
print("  UAV Dataset Analysis (full %d masks)" % len(mask_files))
print("=" * 60)

for i, fname in enumerate(mask_files):
    mask = np.array(Image.open(os.path.join(TRAIN_MASK_DIR, fname)))
    total_pixels += mask.size
    n_classes = 0
    for c in range(NUM_CLASSES):
        cnt = (mask == c).sum()
        class_pixel_counts[c] += cnt
        if cnt > 0:
            class_image_counts[c] += 1
            if c > 0:
                n_classes += 1
    complexity[n_classes] = complexity.get(n_classes, 0) + 1
    if (i + 1) % 500 == 0:
        print("  Processed %d/%d..." % (i+1, len(mask_files)))

# ---- 1. Pixel distribution ----
print("")
print("=" * 60)
print("  1. Pixel-level class distribution")
print("=" * 60)
print("  Total images: %d" % len(mask_files))
print("  Total pixels: %s" % f"{total_pixels:,}")
print("")
print("  %-4s %-14s %10s %10s %10s" % ("ID","Class","Pixel %","Image %","Weight"))
print("  %s" % ("-"*50))
freq = class_pixel_counts / total_pixels
freq_sum = np.sum(freq[1:])
weights = np.zeros(NUM_CLASSES)
for c in range(1, NUM_CLASSES):
    weights[c] = freq_sum / freq[c] / (NUM_CLASSES - 1)
for c in range(NUM_CLASSES):
    pr = class_pixel_counts[c] / total_pixels * 100
    ir = class_image_counts.get(c, 0) / len(mask_files) * 100
    print("  %-4d %-14s %9.2f%% %9.2f%% %10.4f" % (c, LABEL_NAMES[c], pr, ir, weights[c]))

# ---- 2. Image-level presence ----
print("")
print("=" * 60)
print("  2. Image-level class frequency")
print("=" * 60)
print("")
print("  %-4s %-14s %10s %10s" % ("ID","Class","Images","%"))
print("  %s" % ("-"*40))
for c, cnt in sorted(class_image_counts.items(), key=lambda x: x[1], reverse=True):
    if c == 0: continue
    r = cnt / len(mask_files) * 100
    bar = "#" * int(r / 2)
    print("  %-4d %-14s %10d %9.1f%%  %s" % (c, LABEL_NAMES[c], cnt, r, bar))

# ---- 3. Per-image complexity ----
print("")
print("=" * 60)
print("  3. Per-image class count")
print("=" * 60)
print("")
print("  %-8s %10s %10s" % ("Classes","Images","%"))
print("  %s" % ("-"*30))
for k in sorted(complexity.keys()):
    print("  %-8d %10d %9.1f%%" % (k, complexity[k], complexity[k]/len(mask_files)*100))
avg = sum(k*v for k,v in complexity.items()) / len(mask_files)
print("")
print("  Average classes per image: %.2f" % avg)

# ---- 4. Test set info ----
print("")
print("=" * 60)
print("  4. Test set 1")
print("=" * 60)
if TEST1_DIR.exists():
    t1_files = sorted(os.listdir(TEST1_DIR))
    print("  Images: %d" % len(t1_files))
    print("  Naming: %s ~ %s" % (t1_files[0], t1_files[-1]))
    img = Image.open(os.path.join(TEST1_DIR, t1_files[0]))
    print("  Size:   %dx%d" % img.size)
else:
    print("  Not found")

# ---- 5. Distribution gap ----
print("")
print("=" * 60)
print("  5. Train-test distribution gap")
print("=" * 60)
train_counts = {7:1192,4:2537,5:1098,8:1846,0:415,1:6777,2:4592,3:4367,6:6094}
test_counts  = {7:1281,4:1754,5:721, 8:752, 0:193, 1:3523,2:2329,3:2288,6:3021}
train_total = 6996
test_total = sum(test_counts.values())
print("")
print("  %-4s %-14s %10s %10s %12s %s" % ("ID","Class","Train %","Test %","Ratio","Risk"))
print("  %s" % ("-"*65))
for c in range(1, NUM_CLASSES):
    tr = train_counts[c]/train_total
    ts = test_counts[c]/test_total
    ratio = tr/(ts+1e-8)
    if ratio < 0.7: risk = "RED  test >> train!"
    elif ratio < 0.9: risk = "YEL  test > train"
    else: risk = "GRN  ok"
    print("  %-4d %-14s %9.2f%% %9.2f%% %11.3fx  %s" % (c, LABEL_NAMES[c], tr*100, ts*100, ratio, risk))

# ---- Save ----
weight_list = [round(float(w), 4) for w in weights]
json_path = ROOT / "metrics" / "class_weights.json"
json_path.parent.mkdir(parents=True, exist_ok=True)
json.dump({"weights": weight_list, "note": "0=ignore 1=bg 2=bld 3=road 4=water 5=barren 6=veg 7=agri 8=vehicle"}, json_path.open("w"), indent=2)
print("")
print("  Weights saved to: %s" % json_path)
print("  class_weight = %s" % weight_list)
