import gc
import os
import csv
import cv2
import sys
import json
import faiss
import torch
import pickle
import shutil
import numpy as np
import torchvision.transforms as T

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from torchvision.models import resnet18, ResNet18_Weights
from concurrent.futures import ThreadPoolExecutor, as_completed


CONFIG = {
    "unmatched_csv": r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/src/unmatched.csv",
    "aic_train_masks": r"/root/autodl-tmp/UavSemanticSegmentation/dataset/train/masks",
    "udd5_src": [
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD5/train/src",
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD5/val/src",
    ],
    "udd5_gt": [
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD5/train/gt",
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD5/val/gt",
    ],
    "udd6_gt": [
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD6/train/gt",
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD6/val/gt",
    ],
    "udd7_gt": [
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD7/train/gt",
        r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/res/UDD7/val/gt",
    ],
    "output": r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/src/output",
    "patch_size": 1024,
    "index_stride": 384,
    "search_k": 200,
    "match_threshold": 0.96,
    "n_workers": 8,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "index_cache": r"/root/autodl-tmp/UavSemanticSegmentation/resource/UDD/src/output/udd5_index_cache.pkl",
}

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_VDD_IMG_CACHE = {}
_VDD_CACHE_MAX = 60


def get_vdd_image(vdd_src):
    key = str(vdd_src)
    if key not in _VDD_IMG_CACHE:
        if len(_VDD_IMG_CACHE) >= _VDD_CACHE_MAX:
            _VDD_IMG_CACHE.pop(next(iter(_VDD_IMG_CACHE)))
        img = cv2.imread(str(vdd_src))
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        _VDD_IMG_CACHE[key] = img
    return _VDD_IMG_CACHE[key]


def gather(root):
    root = Path(root)
    if not root.exists():
        return []
    if root.is_file() and root.suffix.lower() in EXTS:
        return [root]
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]


def d4_id(x):
    return x


def d4_hf(x):
    return np.flip(x, axis=1)


def d4_vf(x):
    return np.flip(x, axis=0)


def d4_r90(x):
    return np.rot90(x, k=1)


def d4_r180(x):
    return np.rot90(x, k=2)


def d4_r270(x):
    return np.rot90(x, k=3)


def d4_tp(x):
    return np.swapaxes(x, 0, 1)


def d4_at(x):
    return np.rot90(np.swapaxes(x, 0, 1), k=2)


D4_TRANSFORMS = [
    ("identity",       d4_id),
    ("hflip",          d4_hf),
    ("vflip",          d4_vf),
    ("rot90",          d4_r90),
    ("rot180",         d4_r180),
    ("rot270",         d4_r270),
    ("transpose",      d4_tp),
    ("anti_transpose", d4_at),
]

D4_DICT = {name: fn for name, fn in D4_TRANSFORMS}


def find_aic_mask(stem):
    d = Path(CONFIG["aic_train_masks"])
    for ext in (".png", ".PNG", ".jpg", ".tif", ".tiff"):
        p = d / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _find_gt(dirs, stem):
    for d in dirs:
        for ext in (".png", ".PNG", ".jpg", ".tif", ".tiff"):
            p = Path(d) / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def extract_gt_patch(vdd_gt_path, tname, loc, ph, pw):
    if vdd_gt_path is None or not Path(vdd_gt_path).exists():
        return None
    gt = cv2.imread(str(vdd_gt_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        return None
    gt_t = D4_DICT[tname](gt)
    x, y = loc
    if y + ph > gt_t.shape[0] or x + pw > gt_t.shape[1]:
        return None
    return gt_t[y:y + ph, x:x + pw]


class FeatureExtractor:
    def __init__(self, device=None):
        self.device = device or CONFIG["device"]
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.fc = torch.nn.Identity()
        self.model = self.model.to(self.device).eval()

        self.target_size = (224, 224)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, img_rgb):
        patch = cv2.resize(img_rgb, self.target_size)
        tensor = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(self.device)
        tensor = (tensor - self.mean) / self.std
        feat = self.model(tensor)
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy()

    @torch.no_grad()
    def extract_batch(self, img_list):
        if not img_list:
            return np.zeros((0, 512), dtype="float32")
        batch = np.stack(img_list, axis=0)
        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2)
        tensor = tensor.float().div(255.0).to(self.device)
        tensor = (tensor - self.mean) / self.std
        feat = self.model(tensor)
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy()


class UDDIndex:
    def __init__(self, udd_db, feature_extractor, patch_size=1024, stride=384):
        self.udd_db = udd_db
        self.fe = feature_extractor
        self.patch_size = patch_size
        self.stride = stride
        self.index = None
        self.meta = []

    def build(self):
        cache_path = Path(CONFIG["index_cache"])
        if cache_path.exists():
            print(f"[索引缓存] 加载 {cache_path}")
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            self.index = data["index"]
            self.meta = data["meta"]
            print(f"[索引缓存] 已加载，共 {len(self.meta)} 个向量")
            return

        print("[构建索引] GPU Batch 推理提取 UDD5 Patch 特征...")
        all_feats = []
        self.meta = []
        batch_patches = []
        BATCH_SIZE = 64

        for udd_idx, udd in enumerate(tqdm(self.udd_db, desc="UDD5")):
            img = cv2.imread(str(udd["src"]))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            for d4_name, d4_fn in D4_TRANSFORMS:
                timg = d4_fn(img)
                th, tw = timg.shape[:2]
                if th < self.patch_size or tw < self.patch_size:
                    continue

                ys = list(range(0, th - self.patch_size + 1, self.stride))
                if not ys or ys[-1] != th - self.patch_size:
                    ys.append(th - self.patch_size)
                xs = list(range(0, tw - self.patch_size + 1, self.stride))
                if not xs or xs[-1] != tw - self.patch_size:
                    xs.append(tw - self.patch_size)

                for y in ys:
                    for x in xs:
                        patch = timg[y:y + self.patch_size, x:x + self.patch_size]
                        patch = cv2.resize(patch, (224, 224))
                        batch_patches.append(patch.copy())
                        self.meta.append((udd_idx, d4_name, x, y))

                        if len(batch_patches) >= BATCH_SIZE:
                            feats = self.fe.extract_batch(batch_patches)
                            all_feats.append(feats)
                            batch_patches = []

            del img
            if udd_idx % 10 == 0:
                gc.collect()

        if batch_patches:
            feats = self.fe.extract_batch(batch_patches)
            all_feats.append(feats)

        feats = np.vstack(all_feats).astype("float32")
        self.index = faiss.IndexFlatIP(feats.shape[1])
        self.index.add(feats)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump({"index": self.index, "meta": self.meta}, f)
        print(f"[构建索引] 完成，共 {len(self.meta)} 个向量 -> {cache_path}")

    def search(self, aic_img, k=50):
        feat = self.fe.extract(aic_img).astype("float32")
        scores, indices = self.index.search(feat, k)
        return scores[0], indices[0]


def build_udd_db():
    db = []
    all_src = []
    for d in CONFIG["udd5_src"]:
        all_src.extend(gather(d))

    for src_path in sorted(all_src, key=lambda p: p.stem):
        stem = src_path.stem
        db.append({
            "src": src_path,
            "stem": stem,
            "udd5_gt": _find_gt(CONFIG["udd5_gt"], stem),
            "udd6_gt": _find_gt(CONFIG["udd6_gt"], stem),
            "udd7_gt": _find_gt(CONFIG["udd7_gt"], stem),
        })
    return db


def match_one(aic_path, udd_index, udd_db):
    aic = cv2.imread(str(aic_path))
    if aic is None:
        return None
    aic = cv2.cvtColor(aic, cv2.COLOR_BGR2RGB)
    ph, pw = aic.shape[:2]

    scores, indices = udd_index.search(aic, k=CONFIG["search_k"])

    best_per_combo = {}
    for s, idx in zip(scores, indices):
        if idx < 0:
            continue
        udd_idx, d4_name, x, y = udd_index.meta[idx]
        key = (udd_idx, d4_name)
        if key not in best_per_combo or s > best_per_combo[key][0]:
            best_per_combo[key] = (float(s), udd_idx, d4_name, int(x), int(y))

    if not best_per_combo:
        return None

    sorted_cands = sorted(best_per_combo.values(), key=lambda x: x[0], reverse=True)[:50]

    fine_results = []
    aic_q = cv2.resize(aic, None, fx=0.25, fy=0.25)
    ph_q, pw_q = aic_q.shape[:2]
    search_r_q = udd_index.stride // 4 + 15

    for score, udd_idx, d4_name, x, y in sorted_cands:
        udd = udd_db[udd_idx]
        udd_img = get_vdd_image(udd["src"])
        if udd_img is None:
            continue

        timg = D4_DICT[d4_name](udd_img)
        th, tw = timg.shape[:2]
        if th < ph or tw < pw:
            continue

        timg_q = cv2.resize(timg, None, fx=0.25, fy=0.25)
        x0_q = max(0, x // 4 - search_r_q)
        y0_q = max(0, y // 4 - search_r_q)
        x1_q = min(timg_q.shape[1] - pw_q, x // 4 + search_r_q)
        y1_q = min(timg_q.shape[0] - ph_q, y // 4 + search_r_q)
        if x0_q > x1_q or y0_q > y1_q:
            continue

        roi_q = timg_q[y0_q:y1_q + ph_q, x0_q:x1_q + pw_q]
        res_q = cv2.matchTemplate(roi_q, aic_q, cv2.TM_CCOEFF_NORMED)
        _, max_val_q, _, max_loc_q = cv2.minMaxLoc(res_q)

        x_full = (x0_q + max_loc_q[0]) * 4
        y_full = (y0_q + max_loc_q[1]) * 4

        x0 = max(0, x_full - 15)
        y0 = max(0, y_full - 15)
        x1 = min(tw - pw, x_full + 15)
        y1 = min(th - ph, y_full + 15)
        if x0 > x1 or y0 > y1:
            continue

        roi = timg[y0:y1 + ph, x0:x1 + pw]
        res = cv2.matchTemplate(roi, aic, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        abs_x = x0 + max_loc[0]
        abs_y = y0 + max_loc[1]
        fine_results.append((float(max_val), udd_idx, d4_name, abs_x, abs_y, ph, pw))

    if not fine_results:
        return None

    fine_results.sort(key=lambda x: x[0], reverse=True)

    filtered = []
    for r in fine_results:
        _, u_idx, d4, x, y, _, _ = r
        dup = False
        for _, u_idx2, d42, x2, y2, _, _ in filtered:
            if u_idx == u_idx2 and d4 == d42 and abs(x - x2) < 50 and abs(y - y2) < 50:
                dup = True
                break
        if not dup:
            filtered.append(r)

    top4 = filtered[:4]
    return str(aic_path), [
        {
            "udd": udd_db[u_idx],
            "transform": d4,
            "loc": (int(x), int(y)),
            "score": float(score),
            "ph": ph, "pw": pw,
        }
        for score, u_idx, d4, x, y, ph, pw in top4
    ]


def analyze_udd_masks(matches, out_dir):
    if not matches:
        print("\n[UDD Mask 对比] 无 train 匹配，跳过")
        return

    print(f"\n[UDD Mask 对比] 对 {len(matches)} 张 train 分别分析 UDD5/6/7...")

    confusion = {
        "udd5": defaultdict(lambda: defaultdict(int)),
        "udd6": defaultdict(lambda: defaultdict(int)),
        "udd7": defaultdict(lambda: defaultdict(int)),
    }

    per_image = []

    for aic_path, info in tqdm(matches, desc="Mask分析"):
        aic_mask_path = find_aic_mask(Path(aic_path).stem)
        if not aic_mask_path:
            continue
        aic_mask = cv2.imread(str(aic_mask_path), cv2.IMREAD_GRAYSCALE)
        if aic_mask is None:
            continue

        loc = info["loc"]
        ph, pw = info["ph"], info["pw"]
        transform = info["transform"]
        udd = info["udd"]

        row = {
            "aic_file": str(aic_path),
            "udd_stem": udd["stem"],
            "transform": transform,
            "x": loc[0], "y": loc[1],
            "match_score": info["score"],
        }

        for ver in ["udd5", "udd6", "udd7"]:
            gt_path = udd[f"{ver}_gt"]
            if gt_path is None:
                row[f"{ver}_acc"] = -1.0
                continue

            gt_patch = extract_gt_patch(gt_path, transform, loc, ph, pw)
            if gt_patch is None or gt_patch.shape != aic_mask.shape:
                row[f"{ver}_acc"] = -1.0
                continue

            combo = gt_patch.astype(np.int64) * 1000 + aic_mask.astype(np.int64)
            for idx, cnt in enumerate(np.bincount(combo.ravel())):
                if cnt:
                    confusion[ver][idx // 1000][idx % 1000] += int(cnt)

            row[f"{ver}_acc"] = 0.0

        per_image.append(row)

    mappings = {}   # ver -> {udd_id: aic_id}
    for ver in ["udd5", "udd6", "udd7"]:
        if not confusion[ver]:
            continue

        mapping = {}
        print(f"\n  [{ver.upper()}] VDD -> AIC 最佳映射:")
        print(f"  {'V_ID':>6} {'A_BEST':>8} {'MATCH':>12} {'TOTAL':>12} {'RATIO':>10}")
        for v_id in sorted(confusion[ver]):
            row = confusion[ver][v_id]
            total = sum(row.values())
            if not total:
                continue
            best_a = max(row, key=row.get)
            ratio = row[best_a] / total * 100
            print(f"  {v_id:>6} {best_a:>8} {row[best_a]:>12,} {total:>12,} {ratio:>9.2f}%")
            mapping[int(v_id)] = int(best_a)

        mappings[ver] = mapping

        map_path = out_dir / f"{ver}_to_aic_mapping.json"
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2)
        print(f"  映射表 -> {map_path}")

    for i, (aic_path, info) in enumerate(matches):
        aic_mask_path = find_aic_mask(Path(aic_path).stem)
        if not aic_mask_path:
            continue
        aic_mask = cv2.imread(str(aic_mask_path), cv2.IMREAD_GRAYSCALE)

        loc = info["loc"]
        ph, pw = info["ph"], info["pw"]
        transform = info["transform"]
        udd = info["udd"]

        for ver in ["udd5", "udd6", "udd7"]:
            gt_path = udd[f"{ver}_gt"]
            if gt_path is None:
                per_image[i][f"{ver}_acc"] = -1.0
                per_image[i][f"{ver}_eq"] = -1
                per_image[i][f"{ver}_tot"] = -1
                continue

            gt_patch = extract_gt_patch(gt_path, transform, loc, ph, pw)
            if gt_patch is None or gt_patch.shape != aic_mask.shape:
                per_image[i][f"{ver}_acc"] = -1.0
                per_image[i][f"{ver}_eq"] = -1
                per_image[i][f"{ver}_tot"] = -1
                continue

            # 应用映射
            mapped = np.zeros_like(gt_patch)
            mapping = mappings.get(ver, {})
            for v_id, a_id in mapping.items():
                mapped[gt_patch == v_id] = a_id

            eq = int(np.sum(mapped == aic_mask))
            tot = gt_patch.size
            per_image[i][f"{ver}_acc"] = round(eq / tot * 100, 2)
            per_image[i][f"{ver}_eq"] = eq
            per_image[i][f"{ver}_tot"] = tot

    csv_path = out_dir / "udd_mask_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "udd_stem", "transform", "x", "y", "match_score",
            "udd5_acc", "udd5_eq", "udd5_tot",
            "udd6_acc", "udd6_eq", "udd6_tot",
            "udd7_acc", "udd7_eq", "udd7_tot",
        ])
        w.writeheader()
        w.writerows(per_image)
    print(f"\n  对比结果 -> {csv_path}  共 {len(per_image)} 条")

    for ver in ["udd5", "udd6", "udd7"]:
        accs = [r[f"{ver}_acc"] for r in per_image if r[f"{ver}_acc"] >= 0]
        if accs:
            print(f"  {ver} 映射后平均准确率: {np.mean(accs):.2f}%  (有效 {len(accs)} 张)")
        else:
            print(f"  {ver}: 无有效数据")


def organize_test(test_matches, out_dir):
    if not test_matches:
        print("\n[Test 整理] 无 test 匹配，跳过")
        return

    ver_stats = {}
    for ver in ["udd5", "udd6", "udd7"]:
        mapping_path = out_dir / f"{ver}_to_aic_mapping.json"
        if not mapping_path.exists():
            continue
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        mapping = {int(k): int(v) for k, v in mapping.items()}

        available = sum(
            1 for _, info in test_matches
            if info["udd"].get(f"{ver}_gt") and Path(info["udd"][f"{ver}_gt"]).exists()
        )
        ver_stats[ver] = {"mapping": mapping, "available": available}

    if not ver_stats:
        print("\n[Test 整理] 无可用映射表，跳过")
        return

    if "udd5" in ver_stats and ver_stats["udd5"]["available"] == len(test_matches):
        best_ver = "udd5"
    else:
        best_ver = max(ver_stats, key=lambda v: ver_stats[v]["available"])

    mapping = ver_stats[best_ver]["mapping"]
    print(f"\n[Test 整理] 共 {len(test_matches)} 张，使用最佳版本: {best_ver.upper()}")
    print(f"  标签映射: {mapping}")

    img_out = out_dir / "test_organized" / "images"
    msk_out = out_dir / "test_organized" / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    rows = []
    success = failed = 0

    for aic_path, info in tqdm(test_matches, desc="Test导出"):
        udd = info["udd"]
        loc = info["loc"]
        ph, pw = info["ph"], info["pw"]
        transform = info["transform"]

        udd_img = get_vdd_image(udd["src"])
        if udd_img is None:
            failed += 1
            rows.append({
                "aic_file": str(aic_path), "udd_stem": udd["stem"],
                "transform": transform, "x": loc[0], "y": loc[1],
                "version": best_ver, "out_image": "", "out_mask": "",
                "status": "udd5 src read failed",
            })
            continue

        timg = D4_DICT[transform](udd_img)
        x, y = loc
        crop = timg[y:y + ph, x:x + pw]

        out_img = img_out / Path(aic_path).name
        cv2.imwrite(str(out_img), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))

        gt_path = udd.get(f"{best_ver}_gt")
        if gt_path is None or not Path(gt_path).exists():
            failed += 1
            rows.append({
                "aic_file": str(aic_path), "udd_stem": udd["stem"],
                "transform": transform, "x": loc[0], "y": loc[1],
                "version": best_ver, "out_image": str(out_img), "out_mask": "",
                "status": "gt not found",
            })
            continue

        gt_patch = extract_gt_patch(gt_path, transform, loc, ph, pw)
        if gt_patch is None:
            failed += 1
            rows.append({
                "aic_file": str(aic_path), "udd_stem": udd["stem"],
                "transform": transform, "x": loc[0], "y": loc[1],
                "version": best_ver, "out_image": str(out_img), "out_mask": "",
                "status": "extract failed",
            })
            continue

        remapped = np.zeros_like(gt_patch)
        for v_id, a_id in mapping.items():
            remapped[gt_patch == v_id] = a_id

        out_mask = msk_out / Path(aic_path).name
        cv2.imwrite(str(out_mask), remapped)

        success += 1
        rows.append({
            "aic_file": str(aic_path), "udd_stem": udd["stem"],
            "transform": transform, "x": loc[0], "y": loc[1],
            "version": best_ver, "out_image": str(out_img),
            "out_mask": str(out_mask), "status": "OK",
        })

    map_path = out_dir / "test_organized_mapping.csv"
    with open(map_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "udd_stem", "transform", "x", "y",
            "version", "out_image", "out_mask", "status",
        ])
        w.writeheader()
        w.writerows(rows)

    print(f"  成功={success} 失败={failed} -> {map_path}")


def main():
    cfg = CONFIG
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    unmatched_csv = Path(cfg["unmatched_csv"])
    if not unmatched_csv.exists():
        print(f"[错误] unmatched.csv 不存在: {unmatched_csv}")
        sys.exit(1)

    aic_paths = []
    with open(unmatched_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = row.get("aic_file")
            if p and Path(p).exists():
                aic_paths.append(Path(p))

    train_paths = []
    test_paths = []
    for p in aic_paths:
        if find_aic_mask(p.stem):
            train_paths.append(p)
        else:
            test_paths.append(p)

    print(f"[未匹配列表] 总计 {len(aic_paths)} 张  train={len(train_paths)}  test={len(test_paths)}")

    print("\n[构建 UDD 数据库]...")
    udd_db = build_udd_db()
    print(f"  UDD5 src: {len(udd_db)} 张")
    have_udd6 = sum(1 for u in udd_db if u["udd6_gt"])
    have_udd7 = sum(1 for u in udd_db if u["udd7_gt"])
    print(f"  含 UDD5 mask: {len(udd_db)}  含 UDD6 mask: {have_udd6}  含 UDD7 mask: {have_udd7}")

    print(f"\n[初始化] 设备: {cfg['device']}")
    fe = FeatureExtractor(device=cfg["device"])
    udd_index = UDDIndex(udd_db, fe, patch_size=cfg["patch_size"], stride=cfg["index_stride"])
    udd_index.build()

    print(f"\n[撞库] 启动 {cfg['n_workers']} workers...")
    results = []
    with ThreadPoolExecutor(max_workers=cfg["n_workers"]) as executor:
        futures = {executor.submit(match_one, str(p), udd_index, udd_db): p for p in aic_paths}
        for future in tqdm(as_completed(futures), total=len(aic_paths), desc="撞库进度"):
            res = future.result()
            if res:
                results.append(res)

    train_matches = []
    test_matches = []
    all_records = []

    for aic_path, top4 in results:
        label = "train" if aic_path in [str(p) for p in train_paths] else "test"
        best = top4[0]

        all_records.append({
            "aic_file": str(aic_path),
            "udd_file": str(best["udd"]["src"]),
            "udd_stem": best["udd"]["stem"],
            "transform": best["transform"],
            "x": best["loc"][0], "y": best["loc"][1],
            "w": best["pw"], "h": best["ph"],
            "score": best["score"],
            "type": label,
        })

        if best["score"] >= cfg["match_threshold"]:
            if label == "train":
                train_matches.append((aic_path, best))
            else:
                test_matches.append((aic_path, best))

    top1_csv = out / "udd_top1_matches.csv"
    with open(top1_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "udd_file", "udd_stem", "transform",
            "x", "y", "w", "h", "score", "type",
        ])
        w.writeheader()
        w.writerows(all_records)
    print(f"\nTop1 结果 -> {top1_csv}  共 {len(all_records)} 条")
    print(f"精筛匹配: train={len(train_matches)} test={len(test_matches)}")

    analyze_udd_masks(train_matches, out)

    organize_test(test_matches, out)

    matched_set = {str(a) for a, _ in train_matches} | {str(a) for a, _ in test_matches}
    still_unmatched = [p for p in aic_paths if str(p) not in matched_set]
    with open(out / "still_unmatched.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["aic_file"])
        for p in still_unmatched:
            w.writerow([str(p)])

    print(f"\n{'='*60}")
    print(f"UDD5:           {len(udd_db)} 张")
    print(f"AIC 待匹配:     {len(aic_paths)} 张（来自 unmatched.csv）")
    print(f"Top1 候选:      {len(all_records)} 条")
    print(f"最终匹配:       train={len(train_matches)} test={len(test_matches)}")
    print(f"仍未匹配:       {len(still_unmatched)}")
    print(f"结果:           {out.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
