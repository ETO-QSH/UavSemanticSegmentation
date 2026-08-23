import csv
import shutil
import hashlib
import numpy as np

from PIL import Image
from pathlib import Path
from collections import defaultdict


CONFIG = {
    "loveda_images": [
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Train\Rural\images_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Train\Urban\images_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Val\Rural\images_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Val\Urban\images_png",
    ],
    "loveda_masks": [
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Train\Rural\masks_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Train\Urban\masks_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Val\Rural\masks_png",
        r"D:\Desktop\Desktop\AIC\Resource\LoveDA\res\Val\Urban\masks_png",
    ],
    "aic_train_images": r"D:\Desktop\Desktop\AIC\UavSemanticSegmentation\dataset\train\images",
    "aic_train_masks":  r"D:\Desktop\Desktop\AIC\UavSemanticSegmentation\dataset\train\masks",
    "aic_tests": [
        r"D:\Desktop\Desktop\AIC\UavSemanticSegmentation\dataset\test-1\images",
    ],
    "output": r".\output",
    "phash_threshold": 8,
}

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def gather(*roots):
    out = []
    for r in roots:
        r = Path(r)
        if not r.exists():
            print(f"[WARN] 不存在: {r}")
            continue
        if r.is_file() and r.suffix.lower() in EXTS:
            out.append(r)
            continue
        out += [p for p in r.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def phash(p, size=32):
    with Image.open(p) as im:
        pix = np.asarray(im.convert("L").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
    n = size
    x, y = np.arange(n), np.arange(n)
    c = np.cos(np.pi / n * (x[:, None] + 0.5) * y[None, :])
    a = np.ones(n); a[0] = 1 / np.sqrt(2)
    dct = a[:, None] * a[None, :] * c.T @ pix @ c
    v = dct[:16, :16].flatten()
    bits = v > np.median(v[1:])
    return "".join("1" if b else "0" for b in bits)


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def analyze(p):
    with Image.open(p) as im:
        w, h = im.size
    return {"path": str(p), "name": p.name, "stem": p.stem, "w": w, "h": h,
            "sha256": sha256(p), "phash": phash(p)}


def build_db(images, label):
    print(f"\n[{label}] {len(images)} 张，提取特征...")
    db = []
    for i, p in enumerate(images, 1):
        if i % 100 == 0 or i == len(images):
            print(f"\r  {i}/{len(images)} ({i/len(images)*100:.1f}%)", end="", flush=True)
        db.append(analyze(p))
    print()
    return db


def find_mask(stem, mask_dirs):
    for d in mask_dirs:
        for ext in (".png", ".PNG", ".jpg", ".tif"):
            p = Path(d) / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def read_mask(p):
    with Image.open(p) as im:
        arr = np.asarray(im)
    return arr[:, :, 0] if arr.ndim == 3 else arr


def match(db_loveda, db_aic, threshold):
    print("\n[精确匹配] sha256 ...")
    idx = defaultdict(list)
    for item in db_loveda:
        idx[item["sha256"]].append(item)
    exact = []
    for b in db_aic:
        for a in idx.get(b["sha256"], []):
            exact.append((b, a))
    print(f"  记录: {len(exact)}")

    print(f"\n[pHash 匹配] threshold={threshold} ...")
    matched_b = {m[0]["path"] for m in exact}
    unmatched_b = [x for x in db_aic if x["path"] not in matched_b]
    a_valid = [x for x in db_loveda if x["phash"]]
    phash_m = []
    total = len(unmatched_b)
    for i, b in enumerate(unmatched_b, 1):
        if i % 50 == 0 or i == total:
            print(f"\r  {i}/{total} ({i/total*100:.1f}%)", end="", flush=True)
        if not b["phash"]:
            continue
        best_d, best_a = 999, []
        for a in a_valid:
            d = hamming(b["phash"], a["phash"])
            if d < best_d:
                best_d, best_a = d, [a]
            elif d == best_d:
                best_a.append(a)
        if best_d <= threshold:
            for a in best_a:
                phash_m.append((best_d, b, a))
    print(f"\n  记录: {len(phash_m)}")
    return exact, phash_m


def mask_confusion(train_exact, loveda_mask_dirs, aic_mask_dir, out_dir):
    if not aic_mask_dir:
        print("\n[Mask 分析] 跳过：未配置 aic_train_masks")
        return

    print("\n[Mask 分析] 开始...")
    confusion = defaultdict(lambda: defaultdict(int))
    per_image = []
    ok = skip = 0

    for i, (b, a) in enumerate(train_exact, 1):
        ma = find_mask(a["stem"], loveda_mask_dirs)
        mb = find_mask(b["stem"], [aic_mask_dir])
        if ma is None or mb is None:
            skip += 1
            continue

        try:
            a_mask = read_mask(ma)
            b_mask = read_mask(mb)
            if a_mask.shape != b_mask.shape:
                skip += 1
                continue

            combo = a_mask.astype(np.int64) * 100 + b_mask.astype(np.int64)
            for idx, cnt in enumerate(np.bincount(combo.ravel())):
                if cnt:
                    confusion[idx // 100][idx % 100] += int(cnt)

            eq = int(np.sum(a_mask == b_mask))
            tot = a_mask.size
            per_image.append({
                "aic_file": b["path"], 
                "loveda_file": a["path"],
                "aic_mask": str(mb), 
                "loveda_mask": str(ma),
                "equal": eq, 
                "total": tot, 
                "acc": eq / tot * 100,
            })
            ok += 1

        except Exception as e:
            print(f"  错误: {e}")
            skip += 1

        if i % 100 == 0 or i == len(train_exact):
            print(f"\r  {i}/{len(train_exact)} 成功={ok} 跳过={skip}", end="", flush=True)
    print()

    max_b = max((max(v.keys()) for v in confusion.values()), default=0)
    csv_path = out_dir / "mask_confusion.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["LoveDA_ID"] + [f"AIC_{i}" for i in range(max_b + 1)] + ["TOTAL"])
        for a_id in sorted(confusion):
            row = confusion[a_id]
            total = sum(row.values())
            w.writerow([a_id] + [row.get(i, 0) for i in range(max_b + 1)] + [total])
    print(f"  共现矩阵 -> {csv_path}")

    print("\n  LoveDA -> AIC 最佳映射:")
    print(f"  {'L_ID':>6} {'A_BEST':>8} {'MATCH':>12} {'TOTAL':>12} {'RATIO':>10}")
    for a_id in sorted(confusion):
        row = confusion[a_id]
        total = sum(row.values())
        if not total:
            continue
        best_b = max(row, key=row.get)
        ratio = row[best_b] / total * 100
        print(f"  {a_id:>6} {best_b:>8} {row[best_b]:>12,} {total:>12,} {ratio:>9.2f}%")

    acc_path = out_dir / "per_image_mask_acc.csv"
    with open(acc_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "loveda_file", "aic_mask", "loveda_mask", "equal", "total", "acc"
        ])
        w.writeheader()
        w.writerows(per_image)
    print(f"  逐图精度 -> {acc_path}")


def organize_test(test_dir, exact_matches, loveda_mask_dirs, out_dir):
    test_name = Path(test_dir).name
    print(f"\n[整理 {test_name}] 开始...")

    img_out = out_dir / f"test_organized" / "images"
    msk_out = out_dir / f"test_organized" / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    test_prefix = str(Path(test_dir).resolve()).lower()
    test_matches = [(b, a) for b, a in exact_matches if str(Path(b["path"]).resolve()).lower().startswith(test_prefix)]

    seen = set()
    rows = []
    success = failed = 0

    for b, a in test_matches:
        key = b["path"]
        if key in seen:
            continue
        seen.add(key)

        a_img = Path(a["path"])
        a_mask = find_mask(a["stem"], loveda_mask_dirs)

        if not a_img.exists():
            failed += 1
            rows.append({
                "aic_file": b["path"], 
                "loveda_file": a["path"], 
                "loveda_mask": "", 
                "out_image": "", 
                "out_mask": "", 
                "status": "LoveDA image missing"
            })
            continue
        if a_mask is None:
            failed += 1
            rows.append({
                "aic_file": b["path"], 
                "loveda_file": a["path"], 
                "loveda_mask": "",
                "out_image": "", 
                "out_mask": "", 
                "status": "LoveDA mask missing"
            })
            continue

        out_img = img_out / b["name"]
        out_mask = msk_out / b["name"]
        shutil.copy2(a_img, out_img)
        shutil.copy2(a_mask, out_mask)
        success += 1

        rows.append({
            "aic_file": b["path"], 
            "loveda_file": a["path"], 
            "loveda_mask": str(a_mask),
            "out_image": str(out_img), 
            "out_mask": str(out_mask), 
            "status": "OK"
        })

    map_path = out_dir / f"{test_name}_organized_mapping.csv"
    with open(map_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "loveda_file", "loveda_mask", "out_image", "out_mask", "status"
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"  匹配: {len(test_matches)}  成功={success} 失败={failed}")
    print(f"  图片 -> {img_out}")
    print(f"  Mask -> {msk_out}")
    print(f"  映射 -> {map_path}")


def main():
    cfg = CONFIG
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    loveda_imgs = gather(*cfg["loveda_images"])
    train_imgs = gather(cfg["aic_train_images"])
    test_imgs = []
    for t in cfg["aic_tests"]:
        test_imgs += gather(t)
    all_aic = train_imgs + test_imgs

    print(f"\nLoveDA:  {len(loveda_imgs)} 张")
    print(f"AIC train: {len(train_imgs)} 张")
    print(f"AIC test:  {len(test_imgs)} 张")
    print(f"AIC 总计:  {len(all_aic)} 张")

    db_loveda = build_db(loveda_imgs, "LoveDA")
    db_aic = build_db(all_aic, "AIC")

    exact, phash_m = match(db_loveda, db_aic, cfg["phash_threshold"])

    with open(out / "exact_matches.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["aic_file", "loveda_file", "aic_w", "aic_h", "loveda_w", "loveda_h", "aic_sha256", "loveda_sha256"])
        for b, a in exact:
            w.writerow([b["path"], a["path"], b["w"], b["h"], a["w"], a["h"], b["sha256"], a["sha256"]])

    with open(out / "phash_matches.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["distance", "aic_file", "loveda_file", "aic_w", "aic_h", "loveda_w", "loveda_h"])
        for dist, b, a in phash_m:
            w.writerow([dist, b["path"], a["path"], b["w"], b["h"], a["w"], a["h"]])

    train_prefix = str(Path(cfg["aic_train_images"]).resolve()).lower()
    train_exact = [(b, a) for b, a in exact if str(Path(b["path"]).resolve()).lower().startswith(train_prefix)]
    print(f"\nTrain 精确匹配: {len(train_exact)} 条")

    mask_confusion(train_exact, cfg["loveda_masks"], cfg.get("aic_train_masks"), out)

    for test_dir in cfg["aic_tests"]:
        organize_test(test_dir, exact, cfg["loveda_masks"], out)

    all_matched = {m[0]["path"] for m in exact} | {m[1]["path"] for m in phash_m}
    unmatched = [x for x in db_aic if x["path"] not in all_matched]
    
    with open(out / "unmatched.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["aic_file"])
        for x in unmatched:
            w.writerow([x["path"]])

    print(f"\n{'='*60}")
    print(f"LoveDA:     {len(db_loveda)} 张")
    print(f"AIC 总计:   {len(db_aic)} 张")
    print(f"精确匹配:   {len(exact)} 条")
    print(f"pHash 匹配: {len(phash_m)} 条")
    print(f"未匹配:     {len(unmatched)} 张")
    print(f"结果:       {out.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
