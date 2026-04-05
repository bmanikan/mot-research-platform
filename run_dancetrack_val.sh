#!/bin/bash
# Run UCMCTrack on DanceTrack val (25 sequences, all 20fps)
# No CMC (paper says it hurts on DanceTrack), no head padding
# Best params from sweep: wx=5.0 wy=10.0 a=40 cdt=10 conf=0.3

SEQS=(
    dancetrack0004 dancetrack0005 dancetrack0007 dancetrack0010 dancetrack0014
    dancetrack0018 dancetrack0019 dancetrack0025 dancetrack0026 dancetrack0030
    dancetrack0034 dancetrack0035 dancetrack0041 dancetrack0043 dancetrack0047
    dancetrack0058 dancetrack0063 dancetrack0065 dancetrack0073 dancetrack0077
    dancetrack0079 dancetrack0081 dancetrack0090 dancetrack0094 dancetrack0097
)

for seq in "${SEQS[@]}"; do
    echo "=== Running $seq ==="
    python run_dancetrack_val.py --seq "$seq" --fps 20 --wx 5.0 --wy 10.0 --a 40 --cdt 10 --high_score 0.6 --conf_thresh 0.3
done

echo "=== Running evaluation ==="
python eval_dancetrack.py
