#!/bin/bash
# Run MOT17 ablation baseline on all 7 sequences
set -e
cd "$(dirname "$0")/../.."
SEQS="MOT17-02 MOT17-04 MOT17-05 MOT17-09 MOT17-10 MOT17-11 MOT17-13"
PRESET=${1:-mot17_default}
OUT=${2:-output/mot17}

for seq in $SEQS; do
  echo "=== $seq ==="
  python run.py track --seq $seq --preset $PRESET --dataset MOT17 \
    --det-path det_results/mot17/yolox_x_ablation \
    --cam-path cam_para/MOT17 \
    --gmc-path gmc/mot17 \
    --out-path $OUT --hp --use-seq-fps 2>&1 | tail -3
done
