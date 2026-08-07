import re, json, sys
from pathlib import Path
log = Path(sys.argv[1]) if len(sys.argv)>1 else Path("work_dirs/segformer_b5/train.log")
out = Path(sys.argv[2]) if len(sys.argv)>2 else Path("work_dirs/segformer_b5/metrics.json")
train_rx = re.compile(r"Epoch\(train\).*?\[(\d+)\]\s*\[\s*(\d+)/(\d+)\].*?lr:\s*(\S+).*?loss:\s*(\S+)")
val_rx   = re.compile(r"Epoch\(val\).*?mIoU:\s*(\S+)")
ckpt_rx  = re.compile(r"best checkpoint.*?(\S+)\s+mIoU.*?epoch\s+(\d+)")
metrics = {"train": [], "val": [], "best_mIoU": None, "best_epoch": None}
with open(log, encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = train_rx.search(line)
        if m: metrics["train"].append({"epoch": int(m[1]), "iter": int(m[2]), "lr": float(m[4]), "loss": float(m[5])})
        m = val_rx.search(line)
        if m: metrics["val"].append({"mIoU": float(m[1])})
        m = ckpt_rx.search(line)
        if m: metrics["best_mIoU"] = float(m[1]); metrics["best_epoch"] = int(m[2])
if metrics["train"]:
    metrics["summary"] = {"total_iters": len(metrics["train"]), "loss_start": metrics["train"][0]["loss"], "loss_latest": metrics["train"][-1]["loss"]}
    if metrics["val"]: metrics["summary"]["best_val_mIoU"] = max(x["mIoU"] for x in metrics["val"])
json.dump(metrics, open(out, "w"), indent=2, ensure_ascii=False)
print(f"Parsed {len(metrics['train'])} train, {len(metrics['val'])} val -> {out}")
