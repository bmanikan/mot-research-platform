#!/bin/bash
# Run MOT17 test-set tracking for MOTChallenge portal submission.
set -e
cd "$(dirname "$0")/../.."
OUT=output/mot17_test
mkdir -p $OUT
SEQS="MOT17-01 MOT17-03 MOT17-06 MOT17-07 MOT17-08 MOT17-12 MOT17-14"
for seq in $SEQS; do
  echo "=== $seq ==="
  python run.py track --seq $seq --preset mot17_default --dataset MOT17 \
    --det-path det_results/mot17/bytetrack_x_mot17 \
    --cam-path cam_para/MOT17 \
    --gmc-path gmc/mot17 \
    --out-path $OUT --hp 2>&1 | tail -2
done
# Flatten: submission expects flat MOT17-XX-SDP.txt
cd $OUT/val && for d in MOT17-*/; do mv "$d"*.txt . 2>/dev/null; rmdir "$d" 2>/dev/null; done
# Duplicate SDP to DPM/FRCNN (test portal accepts either but submissions need all 3)
for f in MOT17-*-SDP.txt; do
  base=${f%-SDP.txt}
  cp "$f" "${base}-DPM.txt"
  cp "$f" "${base}-FRCNN.txt"
done
# Zip
cd ..
zip -q -j mot17_test.zip val/*.txt
echo "Wrote $OUT/mot17_test.zip"
ls -la mot17_test.zip
