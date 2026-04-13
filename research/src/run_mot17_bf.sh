#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
SEQS="MOT17-02 MOT17-04 MOT17-05 MOT17-09 MOT17-10 MOT17-11 MOT17-13"
PRESET=${1:-mot17_default}
OUT=${2:-output/mot17_bf}
for seq in $SEQS; do
  echo "=== $seq (BF) ==="
  python run.py track --seq $seq --preset $PRESET --dataset MOT17 \
    --det-path det_results/mot17/yolox_x_ablation \
    --cam-path cam_para/MOT17 \
    --gmc-path gmc/mot17 \
    --out-path $OUT --hp --backward-fusion 2>&1 | tail -3
done
cd $OUT/val && for d in MOT17-*/; do
  seq=${d%/}
  mv "$d"*.txt . 2>/dev/null
  rmdir "$d" 2>/dev/null
done
# Copy SDP to DPM/FRCNN for eval
for f in MOT17-*-SDP.txt; do
  base=${f%-SDP.txt}
  cp "$f" "${base}-DPM.txt"
  cp "$f" "${base}-FRCNN.txt"
done
