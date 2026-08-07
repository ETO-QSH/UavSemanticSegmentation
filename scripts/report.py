import re

from pathlib import Path


ROOT = Path("../")
MODELS = [
    ("SegFormer-B5/work_dirs/segformer_b5/train.log", "SF5"),
    ("Mask2Former/work_dirs/mask2former/train.log", "M2F"),
]


def parse(log_path):
    epochs = {}
    best = None
    if not log_path.exists():
        return {}, None
    for line in open(log_path, encoding="utf-8", errors="ignore"):
        m = re.search(r"Epoch\(train\).*\[(\d+)\].*?loss:\s*(\S+)", line)
        if m:
            ep = int(m.group(1))
            epochs[ep] = {"loss": float(m.group(2))}
        m = re.search(r"Epoch\(val\).*?mIoU:\s*(\S+)", line)
        if m:
            # assign to most recent epoch
            for ep in sorted(epochs.keys(), reverse=True):
                if "miou" not in epochs[ep]:
                    epochs[ep]["miou"] = float(m.group(1))
                    break
        m = re.search(r"best checkpoint.*?(\S+)\s+mIoU.*?epoch\s+(\d+)", line)
        if m:
            best = (float(m.group(1)), int(m.group(2)))
    return epochs, best

print(f"{'Model':<6} {'Ep':>3} {'Loss':>8} {'mIoU':>8}")
print("-" * 32)
best_all = {}

for log_rel, name in MODELS:
    log_path = ROOT / log_rel
    epochs, best = parse(log_path)
    if not epochs:
        print(f"{name:<6} {'--':>3} {'--':>8} {'--':>8}")
        continue
    model_best = 0
    for ep in sorted(epochs):
        e = epochs[ep]
        loss = e["loss"]
        miou = e.get("miou", 0) * 100  # convert to percentage
        print(f"{name:<6} {ep:>3} {loss:>8.4f} {miou:>7.2f}%")
        if miou > model_best:
            model_best = miou
    if best:
        print(f"{'Best':<6} {best[1]:>3} {'':>8} {best[0]*100:>7.2f}%")
    print("-" * 32)
    best_all[name] = model_best

leader = max(best_all, key=best_all.get, default=None)
if leader:
    print(f"Leader: {leader} (mIoU={best_all[leader]:.2f}%)")
