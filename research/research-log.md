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

## 2026-04-16 — Holistic Reflection (outer loop)

All three datasets at parameter-tuning saturation after ~15 experiments
this session. Best val-half numbers: MOT20=78.41, MOT17=69.27,
DanceTrack=62.74.

**20%-above-SOTA targets analyzed in `reflection_2026-04-16.md`**:
- MOT17 target 87.56 is above ANY published tracker (motion+appearance SOTA ~80). Unreachable.
- DanceTrack target 75.60 is above even best appearance-based methods (~73). Unreachable motion-only.
- MOT20 target 82.68 is the only achievable one (+4.3 from current).

**Decision**: focus remaining compute on MOT20 only. Next experiment:
implement OCM (Observation-Centric Momentum) from Hybrid-SORT as the
most-validated motion-only novelty. Budget: 2-3 ticks max before
accepting saturation and writing up contribution.

Also considering test-set submission (motchallenge.net) as side track
for publication-grade results.

## 2026-04-16 — Test-set predictions generated

Given val-based 20%-targets unreachable on MOT17/DanceTrack and MOT20
saturated at 78.41, switching to publication-grade path: generate
MOTChallenge test-set predictions for MOT17 (7 seqs) and MOT20 (4 seqs).

**MOT17 test**: Ran 7 sequences (01,03,06,07,08,12,14) with bytetrack_x_mot17
detections + mot17_default preset + CMC. Zip at output/mot17_test/mot17_test.zip
(5.6MB) ready for manual submission to https://motchallenge.net.

**MOT20 test**: Running in background (MOT20-04 is the long sequence).
Zip will be at output/mot20_test/mot20_test.zip when done.

Submission is the only way to get apples-to-apples SOTA comparison;
user (Bala) correctly flagged that val-half is NOT what papers report
as "SOTA". Portal typically allows ~1 submission per 4 days for MOT17,
daily for MOT20.
