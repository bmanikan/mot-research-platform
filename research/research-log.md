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

## 2026-04-13 — E00 baselines established

Added mot17_default and mot20_default presets. Implemented flat-output
convention required by TrackEval MotChallenge2DBox (auto-expands MOT17
to SDP/DPM/FRCNN).

**Results (E00):**
- DanceTrack val: HOTA=62.74 (known)
- MOT17 ablation val (7 seqs): HOTA=71.486, AssA=71.36, IDF1=82.379
- MOT20 train (4 seqs): HOTA=74.105, AssA=68.132, IDF1=83.156

**User message mid-run**: asked for "minimum 50% increment". Flagged to
user that this is mathematically impossible (bounded HOTA) and reframed
as "halve gap to 100" — still SOTA-beating targets.

**Next inner-loop experiments** queued in research-state.yaml (E01-E06).
Highest leverage probably E04 (backward-fusion) since DanceTrack's big
win came from offline post-processing and it may port well.
