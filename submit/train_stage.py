import os
import sys
import json
import glob
import subprocess
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
STAGE_JSON = BASE_DIR / 'train_stage.json'
LOG_DIR = BASE_DIR / 'logs'

DOMAIN_TRAIN = BASE_DIR / 'Domain' / 'domain_train.py'
DOMAIN_WORK_DIR = BASE_DIR / 'Domain' / 'work_dirs' / 'domain_resnet18'
DOMAIN_LOG = LOG_DIR / 'domain_train.log'


def load_stage():
    if not STAGE_JSON.exists():
        data = {
            'Stage': 1,
            'Tasks': [
                {
                    'Name': 'domain',
                    'Path': '',
                    'mIoU': 0.0,
                    'Done': False
                }
            ]
        }
        save_stage(data)
        return data

    with open(STAGE_JSON, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_stage(data):
    with open(STAGE_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def find_best_checkpoint():
    if not DOMAIN_WORK_DIR.exists():
        return None

    candidates = []

    for pattern in ['best*.pth', '*.pth']:
        candidates.extend(DOMAIN_WORK_DIR.glob(pattern))

    if not candidates:
        return None

    best_candidates = [p for p in candidates if 'best' in p.name.lower()]

    if best_candidates:
        candidates = best_candidates

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    return candidates[0]


def get_best_score():
    metrics_file = DOMAIN_WORK_DIR / 'domain_metrics.json'

    if not metrics_file.exists():
        return 0.0

    try:
        with open(metrics_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        best_score = 0.0

        if isinstance(data, dict):
            for key in ['best_score', 'score', 'accuracy', 'best_accuracy']:
                value = data.get(key)
                if isinstance(value, (int, float)):
                    best_score = max(best_score, float(value))

            if 'history' in data and isinstance(data['history'], list):
                for item in data['history']:
                    if not isinstance(item, dict):
                        continue

                    for key in ['score', 'accuracy', 'domain/score']:
                        value = item.get(key)
                        if isinstance(value, (int, float)):
                            best_score = max(best_score, float(value))

        return best_score

    except Exception as e:
        print(f'[WARNING] Failed to read metrics: {e}')
        return 0.0


def run_domain_stage():
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    command = [ sys.executable, '-u', str(DOMAIN_TRAIN), '--resume']

    print('=' * 80)
    print('Stage 1: domain')
    print('=' * 80)
    print('Command:')
    print(' '.join(command))
    print(f'Log: {DOMAIN_LOG}')
    print()

    with open(DOMAIN_LOG, 'a', encoding='utf-8') as log_file:
        process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=str(BASE_DIR.parent)
        )

        return_code = process.wait()

    if return_code != 0:
        print()
        print('[ERROR] Stage 1 training failed.')
        print(f'[ERROR] Return code: {return_code}')
        return False

    print()
    print('[INFO] Stage 1 training finished.')

    checkpoint = find_best_checkpoint()

    if checkpoint is None:
        print('[ERROR] Best checkpoint not found.')
        return False

    score = get_best_score()

    data = load_stage()
    data['Stage'] = 1

    data['Tasks'][0]['Path'] = str(checkpoint)
    data['Tasks'][0]['mIoU'] = score
    data['Tasks'][0]['Done'] = True

    save_stage(data)

    print(f'[INFO] Best model: {checkpoint}')
    print(f'[INFO] Best score: {score}')
    print('[INFO] Stage 1 marked as Done.')

    return True


def main():
    print('=' * 80)
    print('UAV Semantic Segmentation Training Pipeline')
    print('=' * 80)

    data = load_stage()

    current_stage = data.get('Stage', 1)

    if current_stage == 1:
        task = data['Tasks'][0]

        if task.get('Done', False):
            print('[INFO] Stage 1 is already Done.')
            print(f"[INFO] Model: {task.get('Path', '')}")
            print(f"[INFO] Score: {task.get('mIoU', 0.0)}")
            return

        success = run_domain_stage()

        if not success:
            sys.exit(1)

        return

    print(f'[ERROR] Unsupported Stage: {current_stage}')
    sys.exit(1)


if __name__ == '__main__':
    main()
