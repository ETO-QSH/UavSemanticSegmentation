#!/bin/bash
cd "$(dirname "$0")"
export PATH=/root/miniconda3/bin:$PATH
nohup python scripts/rotate_train.py > /dev/null 2>&1 &
echo "Training started (PID: $!)"
echo "Monitor: tail -f logs/rotate.log"

