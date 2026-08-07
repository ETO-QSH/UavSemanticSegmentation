import os
import re
import sys
import json
import time
import shutil
import subprocess

from pathlib import Path
from datetime import datetime


ROOT = Path("../")
LOGS_DIR = ROOT / "logs"
STATE_FILE = ROOT / "metrics" / "state.json"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    {"name": "SegFormer-B5", "cfg": "SegFormer-B5/configs/segformer_b5_uav.py",
     "wd": "SegFormer-B5/work_dirs/segformer_b5", "short": "SF5"},
    {"name": "Mask2Former",  "cfg": "Mask2Former/configs/mask2former_swin_l_uav.py",
     "wd": "Mask2Former/work_dirs/mask2former", "short": "M2F"},
]

def load_state():
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {m["short"]: {"epochs": {}, "checkpoints": {"last": None, "top3": []}} for m in MODELS}

def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

def log(msg):
    line = f"[{datetime.now().strftime('%m/%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGS_DIR / "rotate.log", "a") as f:
        f.write(line + "\n")

def get_done_epochs(state, short):
    return max((int(k) for k, v in state[short]["epochs"].items() if v.get("status") == "done"), default=0)

def parse_log(log_path):
    train_rx = re.compile(r"Epoch\(train\).*?\[(\d+)\]\s*\[\s*(\d+)/(\d+)\].*?loss:\s*(\S+)")
    val_rx   = re.compile(r"Epoch\(val\).*?mIoU:\s*(\S+)")
    best_rx  = re.compile(r"best checkpoint.*?(\S+)\s+mIoU.*?epoch\s+(\d+)")
    epoch_loss = {}
    val_ious = []
    best = None
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        for m in train_rx.finditer(text):
            epoch_loss[int(m.group(1))] = float(m.group(4))
        for m in val_rx.finditer(text):
            val_ious.append(float(m.group(1)))
        for m in best_rx.finditer(text):
            best = (float(m.group(1)), int(m.group(2)))
    return epoch_loss, val_ious, best

def update_state_from_log(state, short, log_path):
    epoch_loss, val_ious, best = parse_log(log_path)
    for ep, loss in sorted(epoch_loss.items()):
        e = state[short]["epochs"].setdefault(str(ep), {})
        e["loss"] = round(loss, 4)
        e["status"] = "done"
    for i, miou in enumerate(val_ious):
        ep = 4 * (i + 1)
        key = str(ep)
        if key in state[short]["epochs"]:
            state[short]["epochs"][key]["miou"] = round(miou * 100, 2)
    if best:
        state[short]["best"] = {"mIoU": round(best[0] * 100, 2), "epoch": best[1]}

def update_checkpoints(state, short, wd):
    ckpts = []
    for p in wd.glob("epoch_*.pth"):
        m = re.search(r"epoch_(\d+)", p.name)
        if m:
            ckpts.append((int(m.group(1)), str(p), None))
    for p in wd.glob("best_mIoU_epoch_*.pth"):
        m = re.search(r"epoch_(\d+)", p.name)
        if m:
            ep = int(m.group(1))
            miou = state[short]["epochs"].get(str(ep), {}).get("miou")
            ckpts.append((ep, str(p), miou))
    ckpts.sort(key=lambda x: x[0])
    if ckpts:
        state[short]["checkpoints"]["last"] = {"epoch": ckpts[-1][0], "path": ckpts[-1][1]}
    ranked = sorted([c for c in ckpts if c[2] is not None], key=lambda x: x[2], reverse=True)
    state[short]["checkpoints"]["top3"] = [
        {"epoch": ep, "mIoU": miou, "path": path} for ep, path, miou in ranked[:3]
    ]

env = os.environ.copy()
env["PATH"] = "/root/miniconda3/bin:" + env.get("PATH", "")

while True:
    state = load_state()
    for m in MODELS:
        short = m["short"]
        wd = ROOT / m["wd"]
        wd.mkdir(parents=True, exist_ok=True)
        if short not in state:
            state[short] = {"epochs": {}, "checkpoints": {"last": None, "top3": []}}
        current = get_done_epochs(state, short)

        if current >= 16:
            log(f"SKIP {short} (epoch {current}/16 done)")
            continue

        log(f"\n{'='*50}")
        log(f"  {short} | epoch {current+1} -> 16")
        log(f"{'='*50}")

        cfg_path = str(ROOT / m["cfg"])
        work_dir = str(wd)
        log_path = wd / "train.log"
        cwd = str((ROOT / m["cfg"]).parent)

        cmd = ["python", "scripts/train.py", "--config", cfg_path, "--work-dir", work_dir, "--amp"]
        if current > 0 and state[short]["checkpoints"]["last"]:
            cmd.append("--resume")
            log(f"Resume from epoch {current}")
        else:
            log("Fresh start")

        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                if any(kw in line for kw in ["Epoch(train)", "Epoch(val)", "best check"]):
                    ts = datetime.now().strftime("%H:%M:%S")
                    with open(LOGS_DIR / "rotate.log", "a") as rf:
                        rf.write(f"[{ts}] {short} | {line.strip()}\n")
            proc.wait()
        rc = proc.returncode

        update_state_from_log(state, short, log_path)
        update_checkpoints(state, short, wd)
        
        os.system(f"cp {wd}/best_mIoU_epoch_*.pth {ROOT}/checkpoints/{short}/ 2>/dev/null")
        os.system(f"cp {wd}/epoch_*.pth {ROOT}/checkpoints/{short}/ 2>/dev/null")
        save_state(state)

        arch_dir = LOGS_DIR / short
        arch_dir.mkdir(parents=True, exist_ok=True)
        new_ep = get_done_epochs(state, short)
        arch_name = f"train-epoch-{current+1}-to-{new_ep}.log"
        shutil.copy(log_path, arch_dir / arch_name)
        log(f">>> {short} done (exit={rc}), at epoch {new_ep}")
        log(f"    Log archived: logs/{short}/{arch_name}")
        if "best" in state[short]:
            b = state[short]["best"]
            log(f"    Best: epoch {b['epoch']}, mIoU={b['mIoU']}%")
