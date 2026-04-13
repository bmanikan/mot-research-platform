# UCMCTrack DanceTrack Research

Autonomous motion-only tracking research. Goal: **78 HOTA on DanceTrack val** (baseline: ~56.5). Minimum 500 experiments.

## Constraint: No Appearance Features

**NO ReID. NO visual features. NO appearance embeddings. NO CNN/transformer feature extractors that look at pixel content for association.** However, **learned motion models ARE allowed** — e.g., trajectory prediction networks (transformers/MLPs trained on bounding box sequences), learned process noise, neural motion priors. The key distinction: you may learn from **coordinate/bbox sequences** but NOT from **image pixels or visual features**. If a model takes raw images as input → forbidden. If it takes bbox coordinate sequences as input → allowed.

## Constraint: No Metric Gaming

The goal is a genuinely better tracker, not a higher number. Do NOT:
- Read, peek at, or leak ground-truth labels/track IDs into the tracking pipeline in any way
- Overfit to the val set (e.g. per-sequence special-casing, hardcoded ID mappings, sequence-specific parameters)
- Exploit evaluation quirks (e.g. inflating track counts to game DetA, suppressing outputs to avoid penalties)
- Modify the evaluation harness or detection files
- Use future-frame detections at time t (no oracle / non-causal access)

Every improvement must come from a fundamentally better algorithm that would generalize to unseen sequences.

## Setup

1. **Agree on run tag** based on date (e.g. `apr5`). Branch `research/<tag>` must not exist.
2. `git checkout -b research/<tag>` from current master.
3. **Read all in-scope files** (listed below). Understand every line before writing any code.
4. **Verify data**: `dataset/dancetrack/val/` has 25 sequences, `det_results/dancetrack_yolox_x/` has detections, `cam_para/DanceTrack/` has camera files.
5. **Initialize results.tsv** with header row.
6. **Run baseline** as first experiment: `python run_dancetrack_val.py --seq <seq> ...` with (wx=5, wy=10, a=40, cdt=10, high_score=0.6, conf_thresh=0.3, hp) across all 25 sequences, then eval. Record baseline HOTA/AssA/IDF1/MOTA.
7. Confirm and begin loop.

## File Scope

**YOU MODIFY** (tracking algorithm):
- `tracker/ucmc.py` — association logic, track lifecycle, matching cascade
- `tracker/kalman.py` — motion model, state vector, prediction, distance metric
- You MAY create new files anywhere for new motion models, association algorithms, analysis scripts, etc.
- `util/run_ucmc.py` — runner pipeline, argument parsing (extend args for new parameters)
- `eval/interpolation.py` — post-processing interpolation logic

**READ-ONLY** (fixed infrastructure):
- `detector/detector.py`, `detector/mapper.py`, `detector/gmc.py` — detection loading, camera mapping. Do NOT modify.
- `eval/eval.py`, `eval/TrackEval/` — evaluation harness. Do NOT modify.
- `run_dancetrack_val.py` — entry point. Do NOT modify.
- `cam_para/`, `det_results/`, `gmc/`, `dataset/` — data files. Do NOT modify.

## Architecture Reference

Current system (read these files to understand):

**State vector** (kalman.py): `x = [x, vx, y, vy]^T` — 4D constant-velocity on ground plane.
**Transition**: `F` implements `pos += vel * dt`. No acceleration.
**Process noise**: `Q = G @ diag(wx,wy) @ G.T` where G encodes constant-acceleration noise model.
**Observation**: `H` extracts position only. Measurement `y = [x_ground, y_ground]^T` from bbox foot-point mapped via homography.
**Measurement noise**: `R` from `mapper.getUVError()` — scales with bbox height, clamped [2-13]px, [2-10]px.
**Distance**: Mahalanobis + log-determinant: `d = (y-Hx)^T S^-1 (y-Hx) + log|S|`.
**Association**: Two-stage Hungarian — high-conf dets → confirmed+coasted tracks (threshold a1), then low-conf dets → remaining tracks (threshold a2).
**Track lifecycle**: Tentative (birth_count<2) → Confirmed → Coasted (death_count < max_age) → Deleted.
**Post-processing**: Linear interpolation (DTI) fills gaps < n_dti frames for tracks > n_min frames.

## Why DanceTrack Is Hard — Understand This First

Before writing ANY code, internalize these failure modes:

1. **Non-linear motion**: Dancers spin, jump, change direction abruptly. Constant-velocity predicts straight lines → predictions diverge after 1-2 frames → Mahalanobis gates reject correct matches → ID switches.
2. **Crossing trajectories**: Multiple dancers pass through same spatial region simultaneously. When Mahalanobis distances are similar for multiple tracks, Hungarian makes wrong assignments → permanent ID swaps.
3. **Group choreography**: Dancers move in synchronized patterns. Position-only matching cannot disambiguate dancers executing identical motion. This is where most trackers reach for ReID — you must find a motion-only solution.
4. **Occlusion recovery**: When dancer reappears after occlusion, coasted track's prediction has drifted. Large innovation → association fails → new ID assigned.
5. **Variable tempo**: Dance has fast/slow phases. Fixed process noise (wx/wy) is either too tight for fast motion or too loose for slow motion.

**Key metric decomposition**: HOTA = sqrt(DetA * AssA). Baseline DetA ~78.8 (good — detector works). AssA ~40.7 (terrible — association fails). The problem is almost entirely association quality. Every experiment should target AssA improvement.

## The Knowledge-First Rule

**You must NOT write a single line of tracking code until you understand the foundational problem of the previous or current experiment and the reasons for its failure or success.**

Before each experiment:
1. State the hypothesis in one sentence (what specific failure mode does this address?)
2. Explain the mathematical basis (why should this work, from first principles?)
3. Predict the expected effect on AssA/HOTA (direction and rough magnitude)

After each experiment:
1. Analyze WHY the result occurred — not just "it improved" but the mechanism
2. If it failed: what assumption was wrong? What does this teach about the problem structure?
3. Record the insight, not just the numbers

Blind experimentation wastes cycles. Deep understanding of mathematical foundations lets you make informed architectural decisions.

## Experiment Strategy

Parameter tweaking on the same architecture cannot cross a paradigm boundary. When the current paradigm plateaus, you must build fundamentally new algorithms — not keep tuning hyperparameters.

**Let the data guide you.** Your error analysis after each experiment tells you what to build next. Don't follow a predetermined roadmap — follow the failure modes. The right next experiment is the one that addresses the dominant error pattern you just observed.

**Paradigm shifts are mandatory.** If 10+ consecutive experiments show no meaningful HOTA improvement, you've hit the ceiling of your current architecture. Stop tuning. Step back. Analyze the error distribution. Design a structural change that attacks the problem from a fundamentally different angle.

**Always there is potential for improvement.** If you think you've hit the limit of motion-only tracking — you just haven't explored the right fundamental structural change yet. Think harder. Read the math. Try radical ideas.

**Do NOT self-simplify.** When you conceive a complex algorithm, implement it fully as designed. Do NOT water it down to a "simplified version" or "approximation" because it's hard to code. Easy approximations are what every existing tracker already does — that's why they plateau. The research value is in the full implementation. If it's hard, that's the point — breakthroughs live on the other side of implementation difficulty. Take the time, write the code, get it right.

## Evaluation

Run all 25 val sequences, then evaluate:

```bash
# Run all sequences (build a loop or use sweep pattern)
for seq in dancetrack0004 dancetrack0005 dancetrack0007 dancetrack0010 dancetrack0014 dancetrack0018 dancetrack0019 dancetrack0025 dancetrack0026 dancetrack0030 dancetrack0034 dancetrack0035 dancetrack0041 dancetrack0043 dancetrack0047 dancetrack0058 dancetrack0063 dancetrack0065 dancetrack0073 dancetrack0077 dancetrack0079 dancetrack0081 dancetrack0090 dancetrack0094 dancetrack0097; do
    python run_dancetrack_val.py --seq $seq --fps 20 --wx 5 --wy 10 --a 40 --cdt 10 --high_score 0.6 --conf_thresh 0.3 --hp
done

# Evaluate
python -c "
from eval.eval import eval as run_eval
import os
out_path='output/dancetrack'; exp_name='val'
dataset_path='dataset/dancetrack/val'
seqmap=os.path.join(out_path,exp_name,'val_seqmap.txt')
seq_dirs=sorted([d for d in os.listdir(dataset_path) if d.startswith('dancetrack')])
with open(seqmap,'w') as f:
    f.write('name\n')
    for s in seq_dirs: f.write(s+'\n')
HOTA,IDF1,MOTA,AssA=run_eval(dataset_path,out_path,seqmap,exp_name,1,False)
print(f'HOTA={HOTA} AssA={AssA} IDF1={IDF1} MOTA={MOTA}')
"
```

Redirect tracking output: `> /dev/null 2>&1` on each sequence run to avoid context flooding. Only read eval summary.

**Primary metric**: HOTA (target 78). **Diagnostic metric**: AssA (this is where gains come from). Also track IDF1 and IDSW.

## Logging Results

`results.tsv` — tab-separated, untracked by git.

```
commit	hota	assa	idf1	mota	status	description
a1b2c3d	56.465	40.667	55.977	89.476	keep	baseline wx=5 wy=10 a=40 cdt=10
```

7 columns: commit(7char), hota, assa, idf1, mota, status(keep/discard/crash), description.
Use 0.000 for crashes. Status: `keep` if HOTA improved, `discard` if not, `crash` if failed.

## Analysis Log

`analysis.log` — append-only, untracked by git. After every experiment, append a short block:

```
## Exp <N> | <status> | HOTA=<x> AssA=<x>
Hypothesis: <one sentence>
Result: <one sentence — what happened and why>
Insight: <one sentence — what this teaches about the problem>
```

Keep each entry to 3 lines max. This is a lab notebook, not an essay.

**Reading rules** — to avoid context bloat:
- Do NOT read the full log before every experiment.
- Read `tail -20 analysis.log` only when stuck or starting a new paradigm.
- Use `grep <keyword> analysis.log` to search for specific past insights (e.g. `grep "IMM" analysis.log`).
- The log exists for when you need it, not as a ritual.

## Experiment Loop

Branch: `research/<tag>`

LOOP FOREVER:

1. **Think**: What is the current bottleneck? What specific failure mode dominates? Formulate hypothesis with mathematical basis.
2. **Code**: Implement the change. Prefer minimal, clean diffs.
3. **Run**: Execute all 25 sequences + eval. Redirect per-sequence output to /dev/null. Capture only eval metrics.
4. **Analyze**: WHY did this result occur? What does it teach?
5. **Decide**:
   - If HOTA improved → `git add <files> && git commit -m "<description>"` → log `keep` in results.tsv.
   - If HOTA did NOT improve → `git checkout -- .` (discard changes, do NOT commit) → log `discard` in results.tsv.
   - If crashed → fix if trivial, otherwise `git checkout -- .` → log `crash` in results.tsv.
6. **Repeat**.

**IMPORTANT**: Never commit code that doesn't improve HOTA. The branch tip must always be the best-performing version.

**Speed**: Each full eval takes ~2-3 minutes (25 sequences). Target minimum of 500+ experiments.

**Crashes**: If trivially fixable (typo, import), fix and re-run. If fundamentally broken, log crash, revert, move on.

**Plateaus**: If 10+ experiments show no improvement within a paradigm, you've hit its ceiling. Step back, analyze the error distribution, and make a structural change. Don't keep tweaking — think bigger.

**NEVER STOP**: Do NOT pause to ask the human for confirmation after setup. The human is sleeping. You are autonomous. If stuck, think harder — re-read the math, analyze error patterns, try radical architectural changes. Loop until manually interrupted.

**NEVER regress on understanding**: Every experiment should teach you something. If you can't explain why an experiment succeeded or failed, you don't understand the system well enough to proceed. Stop and analyze before the next experiment.

## Diagnostic Tools

When stuck, run targeted analysis before the next experiment:

```python
# Per-sequence breakdown — find which sequences fail worst
# Compare HOTA/AssA per sequence to identify failure patterns
# Count ID switches per sequence
# Analyze track length distributions
# Compute prediction error statistics (innovation magnitude over time)
```

Build these diagnostic scripts as needed in `tracker/` or as standalone analysis. Understanding error distribution is more valuable than another blind experiment.

## Papers

`papers/` contains 22 reference PDFs:

```
01_UCMCTrack.pdf          — the baseline system
02_SORT.pdf               — original Kalman+Hungarian tracker
03_OC-SORT.pdf            — observation-centric Kalman drift fix
04_ByteTrack.pdf          — two-stage association with low-conf dets
05_BoTrack_C-BIoU.pdf     — velocity-expanded IoU matching
06_StrongSORT.pdf         — NSA Kalman, EMA update, Gaussian interpolation
07_DanceTrack_Dataset.pdf — benchmark analysis, why DanceTrack is hard
08_MHT_Revisited.pdf      — multiple hypothesis tracking
09_Lifted_Disjoint_Paths.pdf — graph optimization for MOT
10_Network_Flow_MOT.pdf   — min-cost flow data association
11_Learning_to_Track_Decision.pdf — MDP-based tracking decisions
12_Multicut_MOT.pdf       — global edge labeling for association
13_MOTChallenge_Benchmark.pdf — online vs batch paradigms
14_Social_LSTM.pdf        — social pooling trajectory prediction
15_Trajectron++.pdf       — graph-structured trajectory forecasting
16_Social_GAN.pdf         — multi-modal trajectory prediction
17_Kalman_Filter_Survey.pdf — EKF, UKF, adaptive variants
18_DeepSORT.pdf           — deep association metric (reference)
19_FairMOT.pdf            — joint det+ReID (reference for what NOT to do)
20_SparseTrack.pdf        — depth-aware IoU for occlusion
21_MotionTrack.pdf        — learned short+long term motion
22_Hybrid-SORT.pdf        — strong DanceTrack results, motion components
```

## Paper Research Phase

**TRIGGER**: When you are stuck below a HOTA plateau for 10+ experiments, you MUST enter a paper research phase before running another experiment. This is not optional.

**How to conduct paper research:**

1. **Identify your bottleneck precisely.** Before reading any paper, write down in `analysis.log`:
   - Current best HOTA/AssA
   - The dominant failure mode (ID switches at crossings? lost tracks after occlusion? wrong assignments in groups?)
   - What you've already tried and why it didn't break through

2. **Read papers targeted to your bottleneck.** Don't read all 22. Pick 3-5 papers most relevant to the specific failure mode. Read the methodology sections deeply — extract the exact mathematical formulations, not just the high-level idea.

3. **Write a research brief** to `paper_insights.md` (append, don't overwrite). For each paper you read:
   ```
   ## <Paper Name> — insights for <your bottleneck>
   Key technique: <one paragraph — the exact algorithm/equation>
   Applicable because: <why this addresses your specific failure mode>
   Implementation plan: <concrete steps to adapt this to UCMCTrack>
   Risk: <what might not work and why>
   ```

4. **Synthesize across papers.** After reading 3-5 papers, write a synthesis block:
   ```
   ## Synthesis — Phase N
   Papers read: <list>
   Combined insight: <what the papers collectively teach about your bottleneck>
   Next experiment design: <the specific algorithm you will implement, with math>
   ```

5. **Only then implement.** The implementation should be directly informed by the paper analysis — not a vague inspiration but a concrete adaptation of a proven technique.

**Reading rules for `paper_insights.md`:**
- Do NOT read the full file before every experiment — it will grow.
- `tail -30 paper_insights.md` to read your latest synthesis.
- `grep <technique> paper_insights.md` to find past analysis of a specific method.

**Paper research is your most powerful tool.** 250+ experiments of incremental tuning cannot match one well-chosen structural insight from the literature. When you're stuck, the answer is in the papers, not in another hyperparameter sweep.

## Dependencies

Core: numpy, filterpy, lap, scipy, opencv-python. For learned motion models: **PyTorch is allowed** (for trajectory prediction networks trained on bbox sequences). The detector is pre-run and fixed — do NOT retrain or modify the detector. Any learned model must be trained ONLY on DanceTrack train set bbox trajectories (no val/test leakage, no image features).
