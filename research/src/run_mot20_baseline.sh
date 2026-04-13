#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
# MOT20 train-half convention: use MOT20-01,02,03,05 (or all 4 train seqs)
SEQS="MOT20-01 MOT20-02 MOT20-03 MOT20-05"
PRESET=${1:-mot20_default}
OUT=${2:-output/mot20}
for seq in $SEQS; do
  echo "=== $seq ==="
  python run.py track --seq $seq --preset $PRESET --dataset MOT20 \
    --det-path det_results/mot20 \
    --cam-path cam_para/MOT20 \
    --gmc-path gmc/mot20 \
    --out-path $OUT --hp 2>&1 | tail -3
done
# Flatten for eval
cd $OUT/val && for d in MOT20-*/; do mv "$d"*.txt . 2>/dev/null; rmdir "$d" 2>/dev/null; done
