# Research Log

## 2026-04-13 — Bootstrap

Entered autoresearch with task "improve tracking algorithm on all three datasets".

**Starting state:**
- UCMCTrack modular research platform on master branch
- DanceTrack val baseline: HOTA=62.74 (commit daac766)
- 334 experiments of prior DanceTrack research documented in memory
- MOT17/MOT20 data and detections present but no presets, no baselines

**Decision**: Pivot research focus from saturated DanceTrack optimization to cross-domain generalization. Even if DanceTrack HOTA cannot be pushed much higher without ReID, a novel contribution exists in *making one algorithm work well across all three*.

**Bootstrap plan:**
1. Add MOT17/MOT20 presets and per-sequence fps handling
2. Run baselines (default DanceTrack config) on MOT17 ablation val + MOT20 train-half
3. Characterize gap: where does the DanceTrack-tuned algorithm fail on pedestrian tracking?
4. Form hypotheses about what changes generalize

**Committed**: research workspace initialized.
