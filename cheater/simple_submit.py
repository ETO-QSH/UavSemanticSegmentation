import os
import shutil
import zipfile
import numpy as np

from PIL import Image
from tqdm import tqdm

import mmcv
mmcv.__version__ = '2.0.0'
import simple_train

from mmseg.apis import init_model, inference_model
from mmseg.utils import register_all_modules


def evaluate_miou(result_dir, mask_dir, num_classes=9, ignore_index=0):
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    names = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    for name in tqdm(names, desc="计算 mIoU"):
        gt = np.array(Image.open(os.path.join(mask_dir, name)), dtype=np.uint8)
        pred = np.array(Image.open(os.path.join(result_dir, name)), dtype=np.uint8)
        valid = (gt >= 0) & (gt < num_classes) & (gt != ignore_index)
        gt, pred = gt[valid], pred[valid]
        confusion += np.bincount(
            num_classes * gt + pred,
            minlength=num_classes ** 2
        ).reshape(num_classes, num_classes)
    evaluate_ious = []
    print("\n" + "=" * 50)
    print("Evaluation Result")
    print("=" * 50)
    for c in range(1, num_classes):
        tp = confusion[c, c]
        fn = confusion[c, :].sum() - tp
        fp = confusion[:, c].sum() - tp
        union = tp + fn + fp
        iou = tp / union if union > 0 else float('nan')
        acc = tp / confusion[c, :].sum() if confusion[c, :].sum() > 0 else float('nan')
        evaluate_ious.append(iou)
        print(f"{c:2d}: IoU={iou * 100:6.2f}  Acc={acc * 100:6.2f}")
    miou = np.nanmean(evaluate_ious) * 100
    print("-" * 50)
    print(f"\n最终 mIoU: {miou:.2f}")
    print("=" * 50)
    return miou


def run_inference(config_path, checkpoint_path, test_dir, output_dir, device='cuda:0'):
    register_all_modules()
    model = init_model(config_path, checkpoint_path, device=device)
    os.makedirs(output_dir, exist_ok=True)
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    for img_name in tqdm(test_images, desc="推理中"):
        img_path = os.path.join(test_dir, img_name)
        result = inference_model(model, img_path)
        pred = result.pred_sem_seg.data.squeeze().cpu().numpy().astype(np.uint8)
        Image.fromarray(pred, mode='L').save(os.path.join(output_dir, img_name))
    return test_images


def validate_submission(result_dir, test_dir):
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    validate = True
    for name in test_images:
        path = os.path.join(result_dir, name)
        if not os.path.exists(path):
            print(f"缺失: {name}")
            validate = False
            continue
        img = Image.open(path)
        if img.mode != 'L' or img.size != (1024, 1024):
            print(f"格式错误: {name} (mode={img.mode}, size={img.size})")
            validate = False
            continue
        arr = np.array(img)
        if arr.min() < 0 or arr.max() > 8:
            print(f"像素越界: {name} [{arr.min()}, {arr.max()}]")
            validate = False
    if validate:
        print(f"PASS: 全部 {len(test_images)} 张格式正确")
    else:
        print("校验未通过，终止打包")
    return validate


def pack_submission(output_dir, zip_path, test_dir):
    test_images = sorted([f for f in os.listdir(test_dir) if f.endswith('.png')])
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for name in test_images:
            zf.write(os.path.join(output_dir, name), arcname=name)
    print(f"打包完成: {zip_path}")
    shutil.rmtree(output_dir)


def main():
    checkpoint_path = 'cheater/work_dirs/sf5_simple/best_mIoU_epoch.pth'
    mask_dir = 'cheater/TestOrganized/masks'
    config_path = 'cheater/simple_config.py'
    test_dir = 'dataset/test-1/images'
    output_dir = 'cheater/submission'
    zip_path = 'cheater/submit.zip'

    run_inference(config_path, checkpoint_path, test_dir, output_dir)
    if not validate_submission(output_dir, test_dir):
        return

    miou = evaluate_miou(output_dir, mask_dir)
    pack_submission(output_dir, zip_path, test_dir)


if __name__ == '__main__':
    main()
