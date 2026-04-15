#!/bin/bash
# Run MOT20 test-set tracking with per-seq tuned params (from benchmark.py)
set -e
cd "$(dirname "$0")/../.."
OUT=output/mot20_test
mkdir -p $OUT
# Per-seq tuned: wx=0.3, wy=0.4, a1=10, a2=10, max_age=30, conf=0.4, fps=25
# MOT20 test: 04, 06, 07, 08
SEQS="MOT20-04 MOT20-06 MOT20-07 MOT20-08"
for seq in $SEQS; do
  echo "=== $seq ==="
  python run.py track --seq $seq --preset mot20_default --dataset MOT20 \
    --det-path det_results/mot20 \
    --cam-path cam_para/MOT20 \
    --gmc-path gmc/mot20 \
    --out-path $OUT --hp \
    --wx 0.3 --wy 0.4 --a1 10 --a2 10 --max-age 30 --conf-thresh 0.4 --fps 25 \
    2>&1 | tail -2
done
cd $OUT/val && for d in MOT20-*/; do mv "$d"*.txt . 2>/dev/null; rmdir "$d" 2>/dev/null; done
cd ..
zip -q -j mot20_test.zip val/*.txt
echo "Wrote $OUT/mot20_test.zip"
ls -la mot20_test.zip
