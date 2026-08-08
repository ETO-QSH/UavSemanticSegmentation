#!/bin/bash
cd "$(dirname "$0")"
source /root/miniconda3/bin/activate uav
nohup python scripts/rotate_train.py > /dev/null 2>&1 &
echo "Training started (PID: $!)"
echo "Monitor: tail -f logs/rotate.log"

