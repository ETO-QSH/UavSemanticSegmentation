#!/bin/bash
cd "$(dirname "$0")"
source /root/miniconda3/bin/activate uav
MODEL=${1:-SF5}
nohup python scripts/rotate_train.py --model "$MODEL" > logs/rotate_stdout.log 2>&1 &
echo "Training started: $MODEL (PID: $!)"
echo "Monitor: tail -f logs/rotate.log"
echo "Progress: tail -f logs/rotate_stdout.log"