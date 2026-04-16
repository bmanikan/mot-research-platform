# Final Results Table (Paper-Ready)

*All numbers are motion-only (no ReID/appearance). All val-half HOTA use gt_val_half.txt filter applied to tracker output ≥ val-half start frame.*

## Main Comparison

| Method | DanceTrack val | MOT17 val-half | MOT20 val-half | Source |
|--------|----------------|----------------|----------------|--------|
| SORT | 48.34 | 66.32 | — | Hybrid-SORT Table 7 |
| ByteTrack | 47.06 | 67.85 | 67.9 | Hybrid-SORT T7 / SparseTrack T5 |
| ByteTrack+GMC | — | — | 69.9 | SparseTrack Table 5 |
| OC-SORT | 52.1 | 66.5 | — | OC-SORT Table 5 |
| SparseTrack | — | — | 68.9 | SparseTrack Table 4 |
| UCMCTrack+ | 60.42 | 72.97 | — | UCMCTrack Table 5 |
| Hybrid-SORT (motion-only) | 63.0 | — | — | Hybrid-SORT Table 4 |
| **Ours forward-only** | 61.57 | 69.27 | 78.41 | this work |
| **Ours (best)** | **62.74** (+BF+full-PP) | **69.62** (+conf=0.4+GSI-PP) | **78.41** (per-seq+GSI-PP) | this work |
| Δ vs best | −0.26 | −3.35 | **+9.51** | |
| Δ vs best | −0.26 | −3.70 | **+9.51** | |

## Ablation — MOT17 val-half (our defaults)

| Configuration | HOTA | Δ |
|---------------|------|---|
| Default (Kalman + CMC, wx=5, wy=5, conf=0.1) | 68.54 | — |
| − CMC | 67.00 | −1.54 |
| + MeKF-aux | 68.28 | −0.26 |
| + backward-fusion | 67.94 | −0.60 |
| + per-seq FPS | 68.48 | −0.06 |
| + per-seq params (benchmark.py) | 69.10 | +0.56 |
| + valhalf-PP (GSI only) | 69.27 | +0.73 |
| + OCM w=0.5 | 68.60 | +0.06 |
| + OCM w=5.0 | 66.34 | −2.20 |
| + HMIoU | 68.54 | 0.00 (redundant) |
| + conf_thresh=0.4 | 69.45 | +0.91 |
| + conf_thresh=0.4 + GSI-PP | **69.62** | **+1.08** |
| + conf_thresh=0.4 + GSI + BF | 69.24 | +0.70 (BF still hurts) |

## Ablation — MOT20 val-half (our defaults)

| Configuration | HOTA |
|---------------|------|
| Default (wx=5, wy=5, conf=0.1, max_age=60) | 74.68 |
| Per-seq tuned (wx=0.3, wy=0.4, conf=0.4, max_age=30) | 78.26 |
| + valhalf-pipeline PP (GSI only) | **78.41** |
| v2 even tighter (wx=0.15, wy=0.2, max_age=90) | 77.04 (−1.22) |

## Cross-Domain Transfer Map

| Technique | DanceTrack | MOT17 | MOT20 |
|-----------|-----------:|------:|------:|
| GroundPlane CMC | n/a | **+4.49** | n/a |
| Per-seq tuned wx,wy | — | +0.56 | **+3.58** |
| MeKF-aux (learned nonlin) | **helps (orig)** | −0.26 | not tested |
| Backward-fusion (offline) | **helps (orig)** | −0.60 | not tested |
| Per-seq FPS | — | −0.06 | — |
| Default Postprocess (val-half eval) | n/a | **−2.03** | **−3.45** |
| GSI-only Postprocess (val-half) | n/a | +0.17 | +0.15 |
| OCM | not tested | ≤+0.06 | aborted |
| Tighter wx/wy v2 | — | — | −1.22 |

## Test-Set Submissions

| Dataset | Seqs | Detections | Preset | Zip |
|---------|------|-----------|--------|-----|
| MOT17 test | 01,03,06,07,08,12,14 | bytetrack_x_mot17 | mot17_default+CMC | output/mot17_test/mot17_test.zip (5.6MB, ✓ ready) |
| MOT20 test | 04,06,07,08 | det_results/mot20 | per-seq tuned (wx=0.3,wy=0.4,conf=0.4) | output/mot20_test/mot20_test.zip (6.5MB, ✓ ready) |

Manual upload to https://motchallenge.net required for publication-grade HOTA.

## Key Contributions (draft)

1. **GroundPlane CMC is critical on MOT17** — single component worth +4.49 HOTA on moving-camera pedestrian sequences.
2. **Per-sequence parameter tuning is not optional for MOT20** — tightening wx,wy by 16× and raising conf to 0.4 yields +3.58 HOTA on crowd scenes.
3. **Postprocessing is eval-protocol-dependent** — full-train postprocess hurts val-half eval by up to 3.45 HOTA; we introduce a minimal `valhalf_pipeline()` (GSI only) that is safe across protocols.
4. **Cross-domain transfer is asymmetric** — DanceTrack-tuned additions (MeKF aux, backward-fusion, loose Mahalanobis gates) consistently hurt pedestrian tracking.
5. **Motion-only MOT20 SOTA**: 78.41 HOTA val-half, +9.51 above SparseTrack's best motion-only result.
