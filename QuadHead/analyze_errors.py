import os
import cv2
import sys
import json
import torch
import argparse
import numpy as np

import mmcv
mmcv.__version__ = "2.0.0"

from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.evaluator import BaseMetric

from mmseg.registry import METRICS
from mmseg.utils import register_all_modules


CLASS_NAMES = [
    "ignore",
    "background",
    "building",
    "road",
    "water",
    "barren",
    "vegetation",
    "agricultural",
    "vehicle",
]

IGNORE_INDEX = 0
NUM_CLASSES = 9
VALID_CLASSES = list(range(1, NUM_CLASSES))

sys.path.insert(0, os.path.abspath("."))

try:
    import QuadHead.sf5_loveda_train

    print("[OK] Imported QuadHead.sf5_loveda_train")
except Exception as e:
    print(f"[WARNING] sf5_loveda_train import failed: {e}")

try:
    import QuadHead.unb_loveda_train

    print("[OK] Imported QuadHead.unb_loveda_train")
except Exception as e:
    print(f"[WARNING] unb_loveda_train import failed: {e}")


class ErrorAnalyzer:
    def __init__(self, num_classes=9, ignore_index=0, boundary_width=3, class_names=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.boundary_width = boundary_width

        self.class_names = class_names or CLASS_NAMES
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

        self.boundary_total = np.zeros(num_classes, dtype=np.int64)
        self.boundary_error = np.zeros(num_classes, dtype=np.int64)
        self.interior_total = np.zeros(num_classes, dtype=np.int64)
        self.interior_error = np.zeros(num_classes, dtype=np.int64)

        self.class_gt = np.zeros(num_classes, dtype=np.int64)
        self.class_correct = np.zeros(num_classes, dtype=np.int64)
        self.num_images = 0

    def _get_boundary(self, gt, cls):
        mask = (gt == cls).astype(np.uint8)
        if mask.sum() == 0:
            return np.zeros_like(mask, dtype=bool)

        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        boundary = mask - eroded

        if self.boundary_width > 1:
            boundary = cv2.dilate(boundary, kernel, iterations=self.boundary_width - 1)

        return boundary.astype(bool)

    def update(self, pred, gt):
        pred = np.asarray(pred).astype(np.int64)
        gt = np.asarray(gt).astype(np.int64)

        if pred.shape != gt.shape:
            raise RuntimeError(f"Prediction / GT shape mismatch: " f"pred={pred.shape}, gt={gt.shape}")

        valid = gt != self.ignore_index
        pred_valid = pred[valid]
        gt_valid = gt[valid]

        if gt_valid.size == 0:
            return

        self.num_images += 1
        index = self.num_classes * gt_valid + pred_valid

        cm = np.bincount(index, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)
        self.cm += cm

        for cls in VALID_CLASSES:
            gt_cls = gt == cls
            if not gt_cls.any():
                continue

            boundary = self._get_boundary(gt, cls)
            boundary_pixels = boundary & gt_cls
            interior_pixels = gt_cls & (~boundary)

            b_total = int(boundary_pixels.sum())
            i_total = int(interior_pixels.sum())

            b_error = int(np.logical_and(boundary_pixels, pred != cls).sum())
            i_error = int(np.logical_and(interior_pixels, pred != cls).sum())

            self.boundary_total[cls] += b_total
            self.boundary_error[cls] += b_error

            self.interior_total[cls] += i_total
            self.interior_error[cls] += i_error

            gt_count = int(gt_cls.sum())
            correct = int(np.logical_and(gt_cls, pred == cls).sum())

            self.class_gt[cls] += gt_count
            self.class_correct[cls] += correct

    def report(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        print("\n" + "=" * 100)
        print("LOVE DA ERROR ANALYSIS")
        print("=" * 100)

        print(f"Images analyzed : {self.num_images}")
        print(f"Boundary width  : {self.boundary_width} pixels")

        print("\n" + "=" * 100)
        print("1. CLASS-WISE IoU")
        print("=" * 100)

        ious = []
        classwise_iou = {}

        for cls in VALID_CLASSES:
            tp = self.cm[cls, cls]
            gt_count = self.cm[cls, :].sum()
            pred_count = self.cm[:, cls].sum()
            union = gt_count + pred_count - tp

            iou = tp / max(union, 1)
            ious.append(iou)

            classwise_iou[self.class_names[cls]] = float(iou)
            print(f"{self.class_names[cls]:<18}" f" IoU = {iou * 100:7.2f}%")

        miou = float(np.mean(ious))

        print("-" * 100)
        print(f'{"mIoU":<18}' f" = {miou * 100:.2f}%")

        print("\n" + "=" * 100)
        print("2. BOUNDARY vs INTERIOR ERROR")
        print("=" * 100)

        print(
            f'{"Class":<18}'
            f'{"Boundary Err":>16}'
            f'{"Interior Err":>16}'
            f'{"Ratio":>12}'
            f'{"Diagnosis":>25}'
        )

        print("-" * 100)

        boundary_info = {}

        for cls in VALID_CLASSES:
            bt = self.boundary_total[cls]
            be = self.boundary_error[cls]

            it = self.interior_total[cls]
            ie = self.interior_error[cls]

            b_err = be / bt if bt > 0 else 0.0
            i_err = ie / it if it > 0 else 0.0
            ratio = b_err / max(i_err, 1e-8)

            if ratio >= 1.5 and b_err >= 0.15:
                diagnosis = "BOUNDARY DOMINATED"
            elif ratio >= 1.2:
                diagnosis = "boundary tendency"
            else:
                diagnosis = "not boundary-dominated"

            boundary_info[self.class_names[cls]] = {
                "boundary_error": float(b_err),
                "interior_error": float(i_err),
                "ratio": float(ratio),
                "diagnosis": diagnosis,
            }

            print(
                f"{self.class_names[cls]:<18}"
                f"{b_err * 100:>15.2f}%"
                f"{i_err * 100:>15.2f}%"
                f"{ratio:>11.2f}x"
                f"{diagnosis:>25}"
            )

        print("\n" + "=" * 100)
        print("3. CONFUSION MATRIX")
        print("   Row = GT / Column = Prediction")
        print("   Values = percentage of each GT class")
        print("=" * 100)

        valid_names = [self.class_names[c] for c in VALID_CLASSES]

        for name in valid_names:
            print(f"{name[:10]:>12}", end="")

        print("\n" + "-" * 115)

        for gt_cls in VALID_CLASSES:
            print(f"{self.class_names[gt_cls]:<18}", end="")
            row_total = self.cm[gt_cls, VALID_CLASSES].sum()

            for pred_cls in VALID_CLASSES:
                value = self.cm[gt_cls, pred_cls]
                pct = value / row_total * 100 if row_total > 0 else 0.0
                print(f"{pct:>10.2f}%", end="  ")

            print()

        print("\n" + "=" * 100)
        print("4. TOP CLASS CONFUSION PAIRS")
        print("=" * 100)

        pairs = []

        for gt_cls in VALID_CLASSES:
            row_total = self.cm[gt_cls, VALID_CLASSES].sum()

            if row_total == 0:
                continue

            for pred_cls in VALID_CLASSES:
                if pred_cls == gt_cls:
                    continue

                count = self.cm[gt_cls, pred_cls]
                if count == 0:
                    continue

                pct = count / row_total * 100
                pairs.append((float(pct), int(count), self.class_names[gt_cls], self.class_names[pred_cls]))

        pairs.sort(key=lambda x: x[0], reverse=True)

        print(f'{"GT":<18}' f'{"Pred":<18}' f'{"Pixels":>15}' f'{"GT Error %":>15}')
        print("-" * 100)

        for pct, count, gt_name, pred_name in pairs[:20]:
            print(f"{gt_name:<18}" f"{pred_name:<18}" f"{count:>15,}" f"{pct:>14.2f}%")

        print("\n" + "=" * 100)
        print("5. AUTOMATIC DIAGNOSIS")
        print("=" * 100)

        b_errors = []
        i_errors = []

        for cls in VALID_CLASSES:
            if self.boundary_total[cls] > 0:
                b_errors.append(self.boundary_error[cls] / self.boundary_total[cls])
            if self.interior_total[cls] > 0:
                i_errors.append(self.interior_error[cls] / self.interior_total[cls])

        avg_b = float(np.mean(b_errors)) if b_errors else 0.0
        avg_i = float(np.mean(i_errors)) if i_errors else 0.0
        global_boundary_ratio = avg_b / max(avg_i, 1e-8)

        print(f"Average boundary error : " f"{avg_b * 100:.2f}%")
        print(f"Average interior error : " f"{avg_i * 100:.2f}%")
        print(f"Boundary / Interior    : " f"{global_boundary_ratio:.2f}x")

        boundary_classes = []

        for cls in VALID_CLASSES:
            bt = self.boundary_total[cls]
            if bt == 0:
                continue
            b_err = self.boundary_error[cls] / bt
            it = self.interior_total[cls]
            if it > 0:
                i_err = self.interior_error[cls] / it
            else:
                i_err = 0.0
            ratio = b_err / max(i_err, 1e-8)
            if ratio >= 1.5 and b_err >= 0.15:
                boundary_classes.append((ratio, cls, b_err))

        boundary_classes.sort(reverse=True)

        strong_confusions = [x for x in pairs if x[0] >= 10.0]

        if boundary_classes:
            print(">>> Boundary problem detected.")
            print("\nMost affected classes:")

            for ratio, cls, b_err in boundary_classes[:5]:
                print(
                    f"    "
                    f"{self.class_names[cls]:<18}"
                    f"boundary error="
                    f"{b_err * 100:.2f}% "
                    f"ratio={ratio:.2f}x"
                )
            print("\nRECOMMENDATION: " "Boundary-aware Loss is worth testing.\n")
        else:
            print(">>> No strong " "boundary-dominated error detected.\n")

        if strong_confusions:
            print(">>> Strong class confusion detected.")
            print("\nImportant confusion pairs:")

            for pct, count, gt_name, pred_name in strong_confusions[:10]:
                print(f"    " f"{gt_name:<18}" f" -> " f"{pred_name:<18}" f"{pct:.2f}%")

            print("\nRECOMMENDATION: " + "Contrastive / metric-style " + "feature separation is worth testing.")

        else:
            print(">>> No extremely strong " "class-pair confusion detected.")

        if boundary_classes and strong_confusions:
            print("\n>>> Both boundary and " "class confusion are present.")
            print("    Test Boundary Loss FIRST, " "then Contrastive.")

        np.save(os.path.join(output_dir, "confusion_matrix.npy"), self.cm)
        np.save(os.path.join(output_dir, "boundary_error.npy"), self.boundary_error)
        np.save(os.path.join(output_dir, "boundary_total.npy"), self.boundary_total)
        np.save(os.path.join(output_dir, "interior_error.npy"), self.interior_error)
        np.save(os.path.join(output_dir, "interior_total.npy"), self.interior_total)

        summary = {
            "num_images": int(self.num_images),
            "boundary_width": int(self.boundary_width),
            "mIoU": miou,
            "classwise_iou": classwise_iou,
            "average_boundary_error": avg_b,
            "average_interior_error": avg_i,
            "boundary_interior_ratio": global_boundary_ratio,
            "boundary_analysis": boundary_info,
            "top_confusions": [
                {"gt": x[2], "pred": x[3], "pixels": x[1], "percentage": x[0]} for x in pairs[:20]
            ]
        }

        with open(os.path.join(output_dir, "error_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)

        print("\n" + "=" * 100)
        print("Analysis files saved to:")
        print(output_dir)
        print("=" * 100)

        return miou


@METRICS.register_module()
class ErrorAnalysisMetric(BaseMetric):
    default_prefix = "error_analysis"

    def __init__(
        self,
        ignore_index=0,
        num_classes=NUM_CLASSES,
        class_names=None,
        output_dir="error_analysis",
        boundary_width=3,
        collect_device="cpu",
        prefix=None,
        **kwargs,
    ):
        super().__init__(collect_device=collect_device, prefix=prefix)

        self.ignore_index = ignore_index
        self.num_classes = num_classes

        self.class_names = class_names if class_names is not None else CLASS_NAMES

        self.output_dir = output_dir
        self.boundary_width = boundary_width

        self.results = []

        self.analyzer = ErrorAnalyzer(
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            boundary_width=self.boundary_width,
            class_names=self.class_names,
        )

        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _extract_data(obj):
        if isinstance(obj, dict):
            if "data" in obj:
                obj = obj["data"]
            elif len(obj) == 1:
                obj = next(iter(obj.values()))

        if hasattr(obj, "data"):
            data = obj.data
            if isinstance(data, dict):
                if "data" in data:
                    obj = data["data"]
                elif len(data) == 1:
                    obj = next(iter(data.values()))
                else:
                    raise RuntimeError(
                        f"Cannot determine Tensor "
                        f"from PixelData.data keys: "
                        f"{list(data.keys())}"
                    )
            else:
                obj = data

        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy()

        if isinstance(obj, np.ndarray):
            return obj

        raise RuntimeError(f"Unsupported segmentation object type: " f"{type(obj)}")

    def process(self, data_batch, data_samples):
        for ds in data_samples:
            if isinstance(ds, dict):
                if "pred_sem_seg" not in ds:
                    raise RuntimeError(
                        "data_sample does not contain "
                        '"pred_sem_seg". '
                        f"Available keys: {list(ds.keys())}"
                    )
                if "gt_sem_seg" not in ds:
                    raise RuntimeError(
                        "data_sample does not contain "
                        '"gt_sem_seg". '
                        f"Available keys: {list(ds.keys())}"
                    )
                pred_obj = ds["pred_sem_seg"]
                gt_obj = ds["gt_sem_seg"]
            else:
                pred_obj = ds.pred_sem_seg
                gt_obj = ds.gt_sem_seg

            pred = self._extract_data(pred_obj)
            gt = self._extract_data(gt_obj)

            pred = np.asarray(pred).squeeze()
            gt = np.asarray(gt).squeeze()

            if pred.ndim != 2:
                raise RuntimeError(f"Prediction must be 2D after squeeze, " f"got shape={pred.shape}")

            if gt.ndim != 2:
                raise RuntimeError(f"GT must be 2D after squeeze, " f"got shape={gt.shape}")

            if pred.shape != gt.shape:
                raise RuntimeError(f"[ErrorAnalysis] Shape mismatch: " f"pred={pred.shape}, " f"gt={gt.shape}")

            self.analyzer.update(pred.astype(np.int64), gt.astype(np.int64))

    def compute_metrics(self, results):
        miou = self.analyzer.report(self.output_dir)
        return {"mIoU": float(miou)}

def main():
    parser = argparse.ArgumentParser(description="LoveDA Segmentation Error Analysis")
    parser.add_argument('--work-dir', type=str, default='QuadHead/work_dirs/analyze_errors')
    parser.add_argument("--config", type=str, default="QuadHead/sf5_loveda_config.py")
    parser.add_argument("--output-dir", type=str, default="QuadHead/error_analysis")
    parser.add_argument("--boundary-width", type=int, default=1)
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    register_all_modules()

    cfg = Config.fromfile(args.config)

    cfg.work_dir = args.work_dir
    cfg.load_from = args.checkpoint
    cfg.test_dataloader = cfg.val_dataloader

    cfg.test_evaluator = dict(
        type="ErrorAnalysisMetric",
        output_dir=args.output_dir,
        ignore_index=IGNORE_INDEX,
        num_classes=NUM_CLASSES,
        class_names=CLASS_NAMES,
        boundary_width=args.boundary_width,
    )


    print("\n" + "=" * 90)
    print("LoveDA Error Analysis")
    print("=" * 90)
    print(f"Config          : {args.config}")
    print(f"Checkpoint      : {args.checkpoint}")
    print(f"Output          : {args.output_dir}")
    print(f"Boundary width  : " f"{args.boundary_width} px")
    print(f"Ignore index    : " f"{IGNORE_INDEX}")
    print(f"Num classes     : " f"{NUM_CLASSES}")
    print(f"Valid classes   : " f"{CLASS_NAMES[1:]}")
    print("=" * 90)

    runner = Runner.from_cfg(cfg)
    runner.test()

if __name__ == "__main__":
    main()
