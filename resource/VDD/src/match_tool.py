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
    "loveda_exact_csv": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/src/exact_matches.csv",
    "vdd": [
        {"src": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/test/src",
         "gt":  r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/test/gt"},
        {"src": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/train/src",
         "gt":  r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/train/gt"},
        {"src": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/val/src",
         "gt":  r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/res/val/gt"},
    ],
    "aic_train_images": r"/root/autodl-tmp/UavSemanticSegmentation/dataset/train/images",
    "aic_train_masks":  r"/root/autodl-tmp/UavSemanticSegmentation/dataset/train/masks",
    "aic_tests": [
        r"/root/autodl-tmp/UavSemanticSegmentation/dataset/test-1/images",
    ],
    "output": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/src/output",
    "patch_size": 1024,
    "index_stride": 384,
    "search_k": 200,
    "match_threshold": 0.96,
    "n_workers": 8,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "index_cache": r"/root/autodl-tmp/UavSemanticSegmentation/resource/VDD/src/output/vdd_index_cache.pkl",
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


def norm(p):
    return str(Path(p).resolve()).lower()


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


def load_loveda_matched(csv_path):
    matched = set()
    if not Path(csv_path).exists():
        print(f"[WARN] LoveDA CSV 不存在: {csv_path}")
        return matched
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            aic = row.get("contest_file") or row.get("aic_file")
            if aic:
                matched.add(Path(aic.replace("\\", "/")).stem)
    print(f"[LoveDA 排除] 已匹配 AIC: {len(matched)} 张")
    return matched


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


class VDDIndex:
    def __init__(self, vdd_db, feature_extractor, patch_size=1024, stride=512):
        self.vdd_db = vdd_db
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

        print("[构建索引] GPU Batch 推理提取 VDD Patch 特征...")

        all_feats = []
        self.meta = []
        batch_patches = []
        BATCH_SIZE = 64   

        for vdd_idx, vdd in enumerate(tqdm(self.vdd_db, desc="VDD")):
            img = cv2.imread(str(vdd["src"]))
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
                        self.meta.append((vdd_idx, d4_name, x, y))

                        if len(batch_patches) >= BATCH_SIZE:
                            feats = self.fe.extract_batch(batch_patches)
                            all_feats.append(feats)
                            batch_patches = []

            del img
            if vdd_idx % 10 == 0:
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

    def search(self, aic_img, k=150):
        feat = self.fe.extract(aic_img).astype("float32") 
        scores, indices = self.index.search(feat, k)
        return scores[0], indices[0]


def build_vdd_db():
    db = []
    for item in CONFIG["vdd"]:
        src_dir = Path(item["src"])
        gt_dir = Path(item["gt"])
        for src_path in gather(src_dir):
            gt_path = gt_dir / src_path.name
            if not gt_path.exists():
                for ext in (".png", ".PNG", ".jpg", ".tif", ".tiff"):
                    gt_path = gt_dir / f"{src_path.stem}{ext}"
                    if gt_path.exists():
                        break
                else:
                    gt_path = None
            db.append({
                "src": src_path,
                "gt": gt_path,
                "stem": src_path.stem,
            })
    return db


def match_one(aic_path, vdd_index, vdd_db):
    aic = cv2.imread(str(aic_path))
    if aic is None:
        return None
    aic = cv2.cvtColor(aic, cv2.COLOR_BGR2RGB)
    ph, pw = aic.shape[:2]

    scores, indices = vdd_index.search(aic, k=CONFIG["search_k"])

    best_per_combo = {}
    for s, idx in zip(scores, indices):
        if idx < 0:
            continue
        vdd_idx, d4_name, x, y = vdd_index.meta[idx]
        key = (vdd_idx, d4_name)
        if key not in best_per_combo or s > best_per_combo[key][0]:
            best_per_combo[key] = (float(s), vdd_idx, d4_name, int(x), int(y))

    if not best_per_combo:
        return None

    sorted_cands = sorted(best_per_combo.values(), key=lambda x: x[0], reverse=True)[:50]

    fine_results = []
    aic_q = cv2.resize(aic, None, fx=0.25, fy=0.25)
    ph_q, pw_q = aic_q.shape[:2]
    search_r_q = vdd_index.stride // 4 + 15 

    for score, vdd_idx, d4_name, x, y in sorted_cands:
        vdd = vdd_db[vdd_idx]
        vdd_img = get_vdd_image(vdd["src"])
        if vdd_img is None:
            continue

        timg = D4_DICT[d4_name](vdd_img)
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
        fine_results.append((float(max_val), vdd_idx, d4_name, abs_x, abs_y, ph, pw))

    if not fine_results:
        return None

    fine_results.sort(key=lambda x: x[0], reverse=True)

    filtered = []
    for r in fine_results:
        _, v_idx, d4, x, y, _, _ = r
        dup = False
        for _, v_idx2, d42, x2, y2, _, _ in filtered:
            if v_idx == v_idx2 and d4 == d42 and abs(x - x2) < 50 and abs(y - y2) < 50:
                dup = True
                break
        if not dup:
            filtered.append(r)

    top4 = filtered[:4]
    return str(aic_path), [
        {
            "vdd": vdd_db[v_idx],
            "transform": d4,
            "loc": (int(x), int(y)),
            "score": float(score),
            "ph": ph, "pw": pw,
        }
        for score, v_idx, d4, x, y, ph, pw in top4
    ]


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


def compute_vdd_bboxes(top4_records, out_dir):
    print("\n[第二步 空间聚合] 计算 VDD 最大外接矩形...")
    rank1 = [r for r in top4_records if r["rank"] == 1]
    groups = defaultdict(list)
    for r in rank1:
        groups[r["vdd_file"]].append((r["x"], r["y"], r["w"], r["h"]))

    bboxes = []
    for vdd_file, rects in groups.items():
        xs, ys, ws, hs = zip(*rects)
        min_x = min(xs)
        min_y = min(ys)
        max_x = max(x + w for x, w in zip(xs, ws))
        max_y = max(y + h for y, h in zip(ys, hs))
        bboxes.append({
            "vdd_file": vdd_file, "num_aic": len(rects),
            "min_x": min_x, "min_y": min_y,
            "max_x": max_x, "max_y": max_y,
            "width": max_x - min_x, "height": max_y - min_y,
        })

    csv_path = out_dir / "vdd_bboxes.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "vdd_file", "num_aic", "min_x", "min_y", "max_x", "max_y", "width", "height"
        ])
        w.writeheader()
        w.writerows(bboxes)
    print(f"  涉及 VDD: {len(bboxes)} 张 -> {csv_path}")
    return bboxes


def analyze_train(matches, out_dir):
    if not matches:
        print("\n[Train Mask 分析] 无匹配，跳过")
        return
    print("\n[Train Mask 分析] 开始...")
    confusion = defaultdict(lambda: defaultdict(int))
    per_image = []
    ok = skip = 0

    for i, (aic_path, info) in enumerate(matches, 1):
        if i % 10 == 0 or i == len(matches):
            print(f"\r  {i}/{len(matches)} 成功={ok} 跳过={skip}", end="", flush=True)
        aic_mask_path = find_aic_mask(Path(aic_path).stem)
        gt_patch = extract_gt_patch(info["vdd"]["gt"], info["transform"], info["loc"], info["ph"], info["pw"])
        if aic_mask_path is None or gt_patch is None:
            skip += 1
            continue
        aic_mask = cv2.imread(str(aic_mask_path), cv2.IMREAD_GRAYSCALE)
        if gt_patch.shape != aic_mask.shape:
            skip += 1
            continue

        combo = gt_patch.astype(np.int64) * 100 + aic_mask.astype(np.int64)
        for idx, cnt in enumerate(np.bincount(combo.ravel())):
            if cnt:
                confusion[idx // 100][idx % 100] += int(cnt)

        eq = int(np.sum(gt_patch == aic_mask))
        tot = gt_patch.size
        per_image.append({
            "aic_file": str(aic_path), "vdd_file": str(info["vdd"]["src"]),
            "vdd_gt": str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
            "transform": info["transform"], "x": info["loc"][0], "y": info["loc"][1],
            "equal": eq, "total": tot, "acc": eq / tot * 100,
        })
        ok += 1
    print()

    max_aic = max((max(v.keys()) for v in confusion.values()), default=0)
    csv_path = out_dir / "mask_confusion.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["VDD_ID"] + [f"AIC_{i}" for i in range(max_aic + 1)] + ["TOTAL"])
        for v_id in sorted(confusion):
            row = confusion[v_id]
            total = sum(row.values())
            w.writerow([v_id] + [row.get(i, 0) for i in range(max_aic + 1)] + [total])
    print(f"  共现矩阵 -> {csv_path}")

    print("\n  VDD -> AIC 最佳映射:")
    print(f"  {'V_ID':>6} {'A_BEST':>8} {'MATCH':>12} {'TOTAL':>12} {'RATIO':>10}")
    for v_id in sorted(confusion):
        row = confusion[v_id]
        total = sum(row.values())
        if not total:
            continue
        best_a = max(row, key=row.get)
        ratio = row[best_a] / total * 100
        print(f"  {v_id:>6} {best_a:>8} {row[best_a]:>12,} {total:>12,} {ratio:>9.2f}%")

    mapping = {}
    for v_id in sorted(confusion):
        row = confusion[v_id]
        total = sum(row.values())
        if not total:
            continue
        best_a = max(row, key=row.get)
        mapping[int(v_id)] = int(best_a)
    
    map_path = out_dir / "mask_mapping.json"
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    print(f"  标签映射表 -> {map_path}")

    acc_path = out_dir / "per_image_mask_acc.csv"
    with open(acc_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "vdd_file", "vdd_gt", "transform",
            "x", "y", "equal", "total", "acc",
        ])
        w.writeheader()
        w.writerows(per_image)
    print(f"  逐图精度 -> {acc_path}")


def organize_test(test_dir, matches, out_dir):
    name = Path(test_dir).name
    print(f"\n[整理 {name}] 开始...")
    
    mapping = {}
    mapping_path = out_dir / "mask_mapping.json"
    if mapping_path.exists():
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        mapping = {int(k): int(v) for k, v in mapping.items()}
        print(f"  标签映射: {mapping}")
    else:
        print(f"  警告: 未找到 mask_mapping.json，直接保存原始标签")

    img_out = out_dir / f"test_organized" / "images"
    msk_out = out_dir / f"test_organized" / "masks"
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)

    prefix = str(Path(test_dir).resolve()).lower()
    test_matches = [(aic, info) for aic, info in matches if str(Path(aic).resolve()).lower().startswith(prefix)]

    rows = []
    success = failed = 0
    seen = set()
    for aic_path, info in test_matches:
        key = str(aic_path)
        if key in seen:
            continue
        seen.add(key)

        gt_patch = extract_gt_patch(info["vdd"]["gt"], info["transform"], info["loc"], info["ph"], info["pw"])
        if gt_patch is None:
            failed += 1
            rows.append({
                "aic_file": str(aic_path), "vdd_file": str(info["vdd"]["src"]),
                "vdd_gt": str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                "transform": info["transform"], "x": info["loc"][0], "y": info["loc"][1],
                "out_image": "", "out_mask": "", "status": "extract failed",
            })
            continue
        
        if gt_patch is not None and mapping:
            remapped = np.copy(gt_patch)
            for v_id, a_id in mapping.items():
                remapped[gt_patch == v_id] = a_id
            gt_patch = remapped

        out_mask = msk_out / Path(aic_path).name
        cv2.imwrite(str(out_mask), gt_patch)

        vdd_img = cv2.imread(str(info["vdd"]["src"]))
        if vdd_img is not None:
            vdd_img = cv2.cvtColor(vdd_img, cv2.COLOR_BGR2RGB)
            timg = D4_DICT[info["transform"]](vdd_img)
            x, y = info["loc"]
            crop = timg[y:y + info["ph"], x:x + info["pw"]]
            out_img = img_out / Path(aic_path).name
            cv2.imwrite(str(out_img), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            success += 1
            rows.append({
                "aic_file": str(aic_path), "vdd_file": str(info["vdd"]["src"]),
                "vdd_gt": str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                "transform": info["transform"], "x": info["loc"][0], "y": info["loc"][1],
                "out_image": str(out_img), "out_mask": str(out_mask), "status": "OK",
            })
        else:
            failed += 1
            rows.append({
                "aic_file": str(aic_path), "vdd_file": str(info["vdd"]["src"]),
                "vdd_gt": str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                "transform": info["transform"], "x": info["loc"][0], "y": info["loc"][1],
                "out_image": "", "out_mask": str(out_mask), "status": "vdd read failed",
            })

    map_path = out_dir / f"{name}_organized_mapping.csv"
    with open(map_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "vdd_file", "vdd_gt", "transform",
            "x", "y", "out_image", "out_mask", "status",
        ])
        w.writeheader()
        w.writerows(rows)
    print(f"  匹配: {len(test_matches)}  成功={success} 失败={failed}")
    print(f"  图片 -> {img_out}\n  Mask -> {msk_out}\n  映射 -> {map_path}")


def main():
    cfg = CONFIG
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)

    loveda_matched = load_loveda_matched(cfg["loveda_exact_csv"])

    print("\n[构建 VDD 数据库]...")
    vdd_db = build_vdd_db()
    print(f"  VDD: {len(vdd_db)} 张")

    train_all = gather(cfg["aic_train_images"])
    test_all = []
    for t in cfg["aic_tests"]:
        test_all += gather(t)

    def _stem(p):
        return Path(str(p).replace("\\", "/")).stem

    train_imgs = [p for p in train_all if _stem(p) not in loveda_matched]
    test_imgs  = [p for p in test_all  if _stem(p) not in loveda_matched]
    all_aic = train_imgs + test_imgs

    print(f"\nAIC 原始: train={len(train_all)} test={len(test_all)} 总计={len(train_all)+len(test_all)}")
    print(f"排除后:   train={len(train_imgs)} test={len(test_imgs)} 总计={len(all_aic)}")

    print(f"\n[初始化] 设备: {cfg['device']}")
    fe = FeatureExtractor(device=cfg["device"])
    vdd_index = VDDIndex(vdd_db, fe, patch_size=cfg["patch_size"], stride=cfg["index_stride"])
    vdd_index.build()

    print(f"\n[撞库] 启动 {cfg['n_workers']} workers，FAISS 候选 k={cfg['search_k']}...")
    results = []
    with ThreadPoolExecutor(max_workers=cfg["n_workers"]) as executor:
        futures = {executor.submit(match_one, str(p), vdd_index, vdd_db): p for p in all_aic}
        for future in tqdm(as_completed(futures), total=len(all_aic), desc="撞库进度"):
            res = future.result()
            if res:
                results.append(res)

    top4_records = []
    train_top4 = []
    test_top4 = []
    for aic_path, top4 in results:
        label = "train" if str(aic_path) in [str(p) for p in train_imgs] else "test"
        for rank, info in enumerate(top4, 1):
            top4_records.append({
                "aic_file": str(aic_path),
                "vdd_file": str(info["vdd"]["src"]),
                "vdd_gt": str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                "transform": info["transform"],
                "x": info["loc"][0], "y": info["loc"][1],
                "w": info["pw"], "h": info["ph"],
                "score": info["score"],
                "rank": rank,
                "type": label,
            })
        if label == "train":
            train_top4.append((aic_path, top4))
        else:
            test_top4.append((aic_path, top4))

    top4_csv = out / "top4_matches.csv"
    with open(top4_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "aic_file", "vdd_file", "vdd_gt", "transform", "x", "y", "w", "h",
            "score", "rank", "type",
        ])
        w.writeheader()
        w.writerows(top4_records)
    print(f"\nTop 4 候选 -> {top4_csv}  共 {len(top4_records)} 条")

    compute_vdd_bboxes(top4_records, out)

    train_matches = []
    test_matches = []
    for aic_path, top4 in train_top4:
        best = top4[0]
        if best["score"] >= cfg["match_threshold"]:
            train_matches.append((aic_path, best))
    for aic_path, top4 in test_top4:
        best = top4[0]
        if best["score"] >= cfg["match_threshold"]:
            test_matches.append((aic_path, best))

    with open(out / "final_matches.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["aic_file", "vdd_file", "vdd_gt", "transform", "x", "y", "score", "type"])
        for aic, info in train_matches:
            w.writerow([str(aic), str(info["vdd"]["src"]),
                        str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                        info["transform"], info["loc"][0], info["loc"][1],
                        info["score"], "train"])
        for aic, info in test_matches:
            w.writerow([str(aic), str(info["vdd"]["src"]),
                        str(info["vdd"]["gt"]) if info["vdd"]["gt"] else "",
                        info["transform"], info["loc"][0], info["loc"][1],
                        info["score"], "test"])

    print(f"\n精筛最终匹配: train={len(train_matches)} test={len(test_matches)}")

    analyze_train(train_matches, out)

    for test_dir in cfg["aic_tests"]:
        organize_test(test_dir, test_matches, out)

    matched_paths = {str(a) for a, _ in train_matches} | {str(a) for a, _ in test_matches}
    unmatched = [p for p in all_aic if str(p) not in matched_paths]
    with open(out / "unmatched.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["aic_file"])
        for p in unmatched:
            w.writerow([str(p)])

    print(f"\n{'='*60}")
    print(f"VDD:        {len(vdd_db)} 张")
    print(f"AIC 总计:   {len(all_aic)} 张（已排除 LoveDA）")
    print(f"Top4 候选:  {len(top4_records)} 条")
    print(f"最终匹配:   train={len(train_matches)} test={len(test_matches)}")
    print(f"未匹配:     {len(unmatched)}")
    print(f"结果:       {out.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
    