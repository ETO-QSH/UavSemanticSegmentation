import os
import re
import json
import shutil
import argparse
import subprocess

from pathlib import Path
from datetime import datetime


ROOT = Path.cwd()
LOGS_DIR = ROOT / "logs"
CHECKPOINTS = ROOT / "checkpoints"
STATE_FILE = ROOT / "metrics" / "state.json"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

MODELS = {
    "SF5": {
        "name": "SegFormer-B5", 
        "cfg": "SegFormer-B5/configs/segformer_b5_uav.py",
        "wd": "SegFormer-B5/work_dirs/segformer_b5", 
        "cwd": "SegFormer-B5"
    },
    "M2F": {
        "name": "Mask2Former", 
        "cfg": "Mask2Former/configs/mask2former_swin_l_uav.py",
        "wd": "Mask2Former/work_dirs/mask2former", 
        "cwd": "Mask2Former"
    }
}

STAGES = ["A", "B", "C1", "C2", "C3"]
EPOCHS_PER_STAGE = {"A": 32, "B": 16, "C1": 16, "C2": 16, "C3": 16}
TEST = {"C1": "test-1", "C2": None, "C3": None} 


def load_state():
    if STATE_FILE.exists():
        return json.load(open(STATE_FILE))
    return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(state, open(STATE_FILE, "w"), indent=4, ensure_ascii=False)


def init_model_state(state, model):
    if model not in state:
        state[model] = {}
    for s in STAGES:
        if s not in state[model]:
            state[model][s] = {
                "Status": {
                    "split": False, 
                    "weight": False, 
                    "train": False
                },
                "Epochs": {},
                "Models": {},
            }


def stage_done(state, model, stage):
    if model not in state or stage not in state[model]:
        return False
    return state[model][stage]["Status"].get("train", False)


def get_stage_checkpoint(model, stage):
    files = list((CHECKPOINTS / model).glob(f"stage_{stage}_*.pth"))
    if not files:
        return None
    files.sort(key=lambda p: int(re.search(r"_(\d+)_", p.name).group(1)))
    return str(files[-1])


def log(msg):
    line = f"[{datetime.now().strftime('%m/%d %H:%M:%S')}] {msg}"
    with open(LOGS_DIR / "rotate.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def parse_log(wd):
    train_rx = re.compile(r"Epoch\(train\).*?\[(\d+)\]\s*\[\s*(\d+)/(\d+)\].*?loss:\s*(\S+)")
    val_rx = re.compile(r"Epoch\(val\).*?\[(\d+)\].*?mIoU:\s*(\S+)")
    best_rx = re.compile(r"best checkpoint.*?(\S+)\s+mIoU.*?epoch\s+(\d+)")

    epoch_loss = {}
    val_ious = {}
    best = None

    ts_logs = sorted(wd.glob("2*/*.log"))

    if ts_logs:
        text = ts_logs[-1].read_text(encoding="utf-8", errors="ignore")
        for m in train_rx.finditer(text):
            epoch_loss[int(m.group(1))] = float(m.group(4))
        for m in val_rx.finditer(text):
            val_ious[int(m.group(1))] = float(m.group(2))
        for m in best_rx.finditer(text):
            best = (float(m.group(1)), int(m.group(2)))

    return epoch_loss, val_ious, best


def update_state_after_stage(state, model, stage, wd):
    epoch_loss, val_ious, best = parse_log(wd)

    for epoch, miou in val_ious.items():
        entry = state[model][stage]["Epochs"].setdefault(str(epoch), {})
        entry["miou"] = round(miou, 2)
        if epoch in epoch_loss:
            entry["loss"] = round(epoch_loss[epoch], 4)

    max_epoch = max((int(e) for e in val_ious.keys()), default=0)
    if max_epoch == 0:
        return

    total = EPOCHS_PER_STAGE[stage]
    model_epoch = str(total // 2 if max_epoch <= total // 2 else total)
    if model_epoch not in state[model][stage]["Epochs"]:
        return

    miou = state[model][stage]["Epochs"][model_epoch].get("miou", 0)
    loss = state[model][stage]["Epochs"][model_epoch].get("loss", 0)
    ckpt_path = get_stage_checkpoint(model, stage)

    state[model][stage]["Models"][model_epoch] = {
        "loss": loss,
        "miou": miou,
        "path": ckpt_path or "",
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def archive_log(model, stage, wd, epoch_start, epoch_end):
    ts_logs = sorted(wd.glob("2*/*.log"))
    if not ts_logs:
        return

    dst_dir = LOGS_DIR / model
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"stage_{stage}_{epoch_start}_{epoch_end}.log"

    src = ts_logs[-1]
    shutil.copy2(src, dst)
    log(f"  Log archived: {dst}")


def save_best_checkpoint(model, stage, epoch_start, epoch_end):
    m = MODELS[model]
    wd = ROOT / m["wd"]

    best_files = sorted(wd.glob("best_mIoU_epoch_*.pth"))
    if not best_files:
        return

    dst_dir = CHECKPOINTS / model
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"stage_{stage}_{epoch_start}_{epoch_end}.pth"

    shutil.copy2(best_files[-1], dst)
    log(f"  Checkpoint saved: {dst}")


def ensure_stage_ready(model, stage):
    state = load_state()
    init_model_state(state, model)
    st = state[model][stage]["Status"]
    cfg = str(ROOT / MODELS[model]["cfg"])

    if st["split"] and st["weight"]:
        return state

    if stage == "A":
        if not st["split"]:
            subprocess.run(["python", "scripts/split_data.py", "--stage", "a"])
            st["split"] = True
        if not st["weight"]:
            subprocess.run(["python", "scripts/analyze_data.py", "--stage", "a"])
            st["weight"] = True

    elif stage == "B":
        a_ckpt = get_stage_checkpoint(model, "A")
        if not a_ckpt:
            log("ERROR: A checkpoint missing")
            return None
        if not st["split"]:
            subprocess.run(["python", "scripts/split_data.py", "--stage", "b", "--checkpoint", a_ckpt, "--config", cfg])
            st["split"] = True
        if not st["weight"]:
            subprocess.run(["python", "scripts/analyze_data.py", "--stage", "b"])
            st["weight"] = True

    elif stage in ["C1", "C2", "C3"]:
        test_name = TEST.get(stage) 
        b_ckpt = get_stage_checkpoint(model, "B")
        if not b_ckpt:
            log("ERROR: B checkpoint missing")
            return None
        if not st["weight"]:
            subprocess.run(["python", "scripts/analyze_data.py", "--stage", "c", "--checkpoint", b_ckpt, "--config", cfg, "--test", test_name])
            st["weight"] = True
        if not st["split"]:
            subprocess.run(["python", "scripts/split_data.py", "--stage", "c"])
            st["split"] = True

    save_state(state)
    return state


def run_stage(model, stage):
    m = MODELS[model]
    short = model

    state = load_state()
    init_model_state(state, model)

    if stage_done(state, model, stage):
        log(f"SKIP {short} Stage {stage} (already done)")
        return

    state = ensure_stage_ready(model, stage)
    if state is None:
        log(f"STOP {short} Stage {stage}: dependency not ready")
        return

    wd = ROOT / m["wd"]
    cfg_path = str(ROOT / m["cfg"])
    work_dir = str(wd)
    cwd = str(ROOT / m["cwd"])

    if stage == "A":
        total = EPOCHS_PER_STAGE[stage]
        half = total // 2 
        if str(half) in state[model][stage]["Models"]:
            epoch_start, epoch_end = half + 1, total
            resume_flag, load_from = True, None
        elif (wd / "last_checkpoint").exists():
            epoch_start, epoch_end = 1, half
            resume_flag, load_from = True, None
        else:
            epoch_start, epoch_end = 1, half
            resume_flag, load_from = False, None

    elif stage == "B":
        total = EPOCHS_PER_STAGE[stage]
        if (wd / "last_checkpoint").exists():
            epoch_start, epoch_end = 1, total
            resume_flag, load_from = True, None
        else:
            epoch_start, epoch_end = 1, total
            load_from = get_stage_checkpoint(model, "A")
            if not load_from:
                log(f"ERROR: Stage A checkpoint not found for {short}")
                return
            resume_flag = False

    elif stage in ["C1", "C2", "C3"]:
        if TEST.get(stage) is None:
            log(f"SKIP {short} Stage {stage}: test data not available")
            return
        total = EPOCHS_PER_STAGE[stage]
        epoch_start, epoch_end = 1, total
        load_from = get_stage_checkpoint(model, "B")
        if not load_from:
            log(f"ERROR: Stage B checkpoint not found for {short}")
            return
        resume_flag = False

    log(f"\n{'='*60}")
    log(f"  {short} | Stage {stage} | epoch {epoch_start} -> {epoch_end}")
    log(f"{'='*60}")

    cmd = ["python", "scripts/train.py", "--config", cfg_path, "--work-dir", work_dir, "--max-epochs", str(epoch_end), "--amp"]

    if load_from:
        cmd.extend(["--load-from", load_from])
        log(f"Loading weights from: {load_from}")
    if resume_flag:
        cmd.append("--resume")
        log("Resuming optimizer state")

    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    for line in proc.stdout:
        if any(kw in line for kw in ["Epoch(train)", "Epoch(val)", "best check"]):
            ts = datetime.now().strftime("%H:%M:%S")
            with open(LOGS_DIR / "rotate.log", "a") as rf:
                rf.write(f"[{ts}] {short}-{stage} | {line.strip()}\n")
            if "best check" in line or "Epoch(val)" in line:
                state = load_state()
                init_model_state(state, model)
                update_state_after_stage(state, model, stage, wd)
                save_state(state)

    proc.wait()
    rc = proc.returncode

    save_best_checkpoint(model, stage, epoch_start, epoch_end)

    state = load_state()
    init_model_state(state, model)
    update_state_after_stage(state, model, stage, wd)

    if str(EPOCHS_PER_STAGE[stage]) in state[model][stage]["Models"]:
        state[model][stage]["Status"]["train"] = True
        lc = wd / "last_checkpoint"
        if lc.exists():
            lc.unlink()

    save_state(state)

    archive_log(model, stage, wd, epoch_start, epoch_end)

    log(f">>> {short} Stage {stage} done (exit={rc})")
    best = state[model][stage]["Models"].get(str(EPOCHS_PER_STAGE[stage]), {})
    if best:
        log(f"    Best mIoU: {best.get('miou', '?')}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["SF5", "M2F"], required=True)
    args = p.parse_args()

    model = args.model
    log(f"rotate_train starting: {model}")

    while True:
        all_done = True
        for stage in STAGES:
            if TEST.get(stage) is None and stage.startswith("C"):
                state = load_state()
                init_model_state(state, model)
                state[model][stage]["Status"]["train"] = True
                save_state(state)
                continue
            if not stage_done(load_state(), model, stage):
                run_stage(model, stage)
                all_done = False
                break
        if all_done:
            break

    log(f"rotate_train finished: {model} — all stages done")
