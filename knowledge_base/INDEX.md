# Knowledge Base Index

**Total: 476 KB across 12 documents. Read this index FIRST, then read ONLY the specific sections you need.**

**IMPORTANT FOR AGENTS**: Do NOT read entire documents. Use the line numbers below to read only relevant sections with `Read(file, offset=LINE, limit=N)`.

---

## Quick Reference: What To Read For Each Task

| If you need to... | Read this file | Lines |
|---|---|---|
| **Implement RTS Smoother** | `rts_deep_dive.md` | Full guide |
| **Implement GP Interpolation** | `alt_postprocessing.md` | 204-272 |
| **Implement MHT** | `alt_association_methods.md` | 281-477 |
| **Implement JPDA** | `alt_association_methods.md` | 478-600 |
| **Implement IMM Filter** | `alt_motion_models.md` | 11-285 |
| **Implement MeMoSORT memory** | `math_comparison_motion.md` | 128-160 |
| **Implement min-jerk interp** | `alt_postprocessing.md` | 344-438 |
| **Implement cubic spline DTI** | `alt_postprocessing.md` | 273-343 |
| **Understand our KF math** | `math_comparison_motion.md` | 16-100 |
| **Understand our cost function** | `math_comparison_association.md` | 16-160 |
| **Check if idea was tried** | `actionable_findings.md` | 10-65 |
| **Get priority rankings** | `actionable_findings.md` | 69-232 |
| **Get DanceTrack statistics** | `dancetrack_analysis.md` | 10-90 |
| **Understand HOTA target** | `math_comparison_optimality.md` | 15-175 |
| **Find learning resources** | `resources.md` | 1-170 |

---

## Document Summaries (read INSTEAD of the full documents)

### 1. `actionable_findings.md` (34 KB)
**Purpose**: Master priority list of all 50 improvements, sorted by impact/effort ratio.
- Lines 10-65: **Master table** — 50 findings with priority scores, expected HOTA impact, effort, status
- Lines 69-232: **Top 10 implementation plans** — step-by-step for each priority action
- Lines 234-252: **13 things proven optimal** — what NOT to change (our cost function, gate, height weight)
- Lines 256-271: **Strategic insights** — bottleneck analysis, ceiling estimate, paradigm shift needed

### 2. `math_comparison_motion.md` (45 KB)
**Purpose**: Our KF implementation vs. theory. Identifies specific gaps.
- Lines 16-60: Our state model `x=[x,vx,y,vy]`, F, H matrices — **exact code extraction**
- Lines 62-127: Alternative state models (CA, Singer, CT) with derived F/H/Q matrices
- Lines 128-160: **MeMoSORT memory-augmented KF** — innovation buffer bias correction
- Lines 160-225: **IMM 3-model design** with transition probability matrix for dance
- Lines 226-352: Exact F, H, Q matrices for ALL alternative models
- Lines 353-435: **Q design analysis** — wx=5 means σ_a=100 px/s², exact numerical Q
- Lines 435-636: Theoretical Q: CWNA integral, Singer model, optimal Q for dance
- Lines 637-925: **Adaptive Q analysis** — P(NIS>3.5)=17.4%, Sage-Husa derivation
- Lines 927-1073: **R model audit** — traces through mapper.py, identifies missing confidence scaling
- Lines 1074-1306: Predict/update correctness check, EKF/UKF for CT model
- Lines 1307-end: **Gap analysis table** — all gaps ranked by severity and HOTA impact

### 3. `math_comparison_association.md` (38 KB)
**Purpose**: Our cost function vs. theory. Proves optimality and identifies assignment gaps.
- Lines 16-160: **Mahalanobis + log|S| = exact NLL** (step-by-step proof)
- Lines 101-143: **a1=34 analysis** — effective d² budget ~26, P(false reject)=2.26e-6
- Lines 162-304: **Height cost analysis** — w=32 implies σ_h=0.177, 2.3x MLE but justified
- Lines 305-446: **C-BIoU analysis** — false rejection <0.1%, hard gating proven better
- Lines 447-603: **Hungarian optimality proof**, cost_limit relationship, two-stage analysis
- Lines 604-722: **Merge cost analysis** — heuristic vs Mahalanobis-based (gap: +0.3-0.5)
- Lines 723-end: **FB fusion as MAP**, JPDA/MHT alternatives

### 4. `math_comparison_optimality.md` (37 KB)
**Purpose**: System-level analysis. HOTA targets, information limits, experiment trajectory.
- Lines 15-175: **HOTA decomposition** — need AssA=53.8 for HOTA=65, AssA=62.3 for HOTA=70
- Lines 97-136: **Sensitivity** — each +1 AssA = +0.63 HOTA at current operating point
- Lines 137-174: **AssA loss breakdown** — 40% ID switches, 35% fragmentation, 25% other
- Lines 175-395: **Information theory** — position carries 0.25 bits, height 0.07 bits during crossings
- Lines 396-622: **Optimal cost derivation** — Bayes' rule → NLL, height weight MLE=13.85
- Lines 623-740: **Gating ROC analysis** — a1=34 at sharp empirical optimum
- Lines 741-end: **Hungarian vs JPDA** — 15% ambiguous associations, JPDA gives +0.3 HOTA

### 5. `alt_motion_models.md` (46 KB)
**Purpose**: Detailed algorithms for replacing/augmenting our constant-velocity KF.
- Lines 11-285: **IMM Filter** — full 5-step algorithm, pseudocode, FilterPy code, model set, TPM tuning, integration guide
- Lines 286-492: **Gaussian Process** — kernels, online updates, sliding window, integration
- Lines 493+: **Neural models** — Social LSTM (pooling grid), Social GAN, Trajectron++ (CVAE+GNN), AgentFormer, PECNet, Neural ODE, LSTM/GRU, comparison table

### 6. `alt_association_methods.md` (50 KB)
**Purpose**: Detailed algorithms for replacing Hungarian assignment.
- Lines 22-164: **Lifted Disjoint Paths** — ILP, LP relaxation, cutting planes, LifT_Solver
- Lines 165-280: **SUSHI** — hierarchical 4-level, GNN edge scoring, DanceTrack results
- Lines 281-477: **MHT** — hypothesis tree, Murty's K-best, N-scan pruning, full algorithm
- Lines 478-600: **JPDA** — marginal probabilities, combined innovation, spread-of-innovations
- Lines 600+: MCF, spectral clustering, multi-dimensional assignment, **DanceTrack SOTA (MeMoSORT=67.9)**

### 7. `alt_postprocessing.md` (52 KB)
**Purpose**: Post-processing techniques to apply after online tracking.
- Lines 9-200: **Graph optimization** — correlation clustering, MWIS, BQP (all rated 1-2/5)
- Lines 202-500: **Interpolation** — GP (lines 204-272, rated 3/5), cubic spline (273-343), **min-jerk (344-438, rated 3/5)**, V-spline (439-500)
- Lines 501-680: **Track refinement** — ReMOT split-merge (503-560), **RTS smoother (561-652, rated 4/5)**, MAP estimation (653-680)
- Lines 681-810: **Confidence management** — quality scoring, confidence-aware association, survival boosting
- Lines 811-975: **Motion re-ID** — signatures (813-863), FFT gait (864-914), **DTW matching (915-975, rated 3/5)**
- Lines 977-1127: **Ensemble/multi-pass** — parameter fusion, BoostTrack, cascade
- Lines 1128-end: **Temporal attention** — TransMOT, lightweight attention

### 8. `alternative_algorithms.md` (42 KB)
**Purpose**: Overview of all alternatives with DanceTrack SOTA leaderboard.
- Lines 20-145: IMM, GP, Neural ODE, LSTM (summaries, see alt_motion_models.md for detail)
- Lines 145-395: DiffMOT (CVPR 2024, 62.3 HOTA), Lifted Disjoint Paths, SUSHI, MDA
- Lines 395+: **DanceTrack SOTA table**, top 5 recommendations, 3-week roadmap

### 9. `dancetrack_analysis.md` (16 KB)
**Purpose**: Statistical analysis of DanceTrack val set. Critical for algorithm design decisions.
- Lines 10-52: Dataset overview — 25 seqs, 273 tracks, 225K detections, per-sequence table
- Lines 53-88: Track length distribution — 83% span 500+ frames
- Lines 91-155: **Motion** — mean speed 6.06 px/f, mean accel 5.83, **21.5% direction reversals**
- Lines 157-213: **Spatial** — 25% of frames have closest pair <32px, 76.6% tracks have gaps
- Lines 216-270: **Height** — within-track CV=19%, **47.8% pairs differ <10%** (useless for discrimination)
- Lines 273-317: **Difficulty** — 95%+ frames are "hard", every sequence has crossing risk
- Lines 320-end: Difficulty ranking, fundamental challenges

### 10. `tracking_fundamentals.md` (33 KB)
**Purpose**: Textbook-level reference for all tracking concepts.
- Lines 9-255: KF math (state space, predict, update, innovation, adaptive Q, EKF/UKF, IMM)
- Lines 256-398: Association algorithms (Hungarian, auction, cascaded, GNN, JPDA, PDAF, MHT, MCF)
- Lines 399-510: Distance metrics (Mahalanobis, IoU, C-BIoU, Euclidean, cosine, height)
- Lines 511+: Track lifecycle, MOT metrics (HOTA decomposition), MOT paradigms, DanceTrack challenges

### 11. `tracking_math.md` (38 KB)
**Purpose**: Rigorous mathematical derivations from first principles.
- Lines 14-257: Optimal filtering (Bayesian recursion, KF as MMSE, Kalman gain derivation, Riccati, information filter)
- Lines 259-452: Process noise (CWNA integral, G*Q0*G^T, Singer model, P growth analysis)
- Lines 453-610: Mahalanobis (chi-squared proof, gating tables, log|S| derivation, NLL connection)
- Lines 611-762: Assignment (ILP, total unimodularity, Hungarian steps, augmenting paths, LAPJV, NP-hardness of 3-frame)
- Lines 763+: Network flow (graph construction, MCF LP, link costs, SSP algorithm, lifted edges)

### 12. `rts_deep_dive.md` (~30 KB)
**Purpose**: Comprehensive RTS smoother implementation guide with all variants and UCMCTrack integration code.
- Section 1: **Standard RTS** — Bayesian derivation, exact equations, variable time steps, numerical stability (Joseph form)
- Section 2: **Variants** — ERTSS (Jacobian-based), URTSS (sigma-point), two-filter (Fraser-Potter), fixed-lag, square-root
- Section 3: **MOT application** — StrongSORT GSI comparison, offline track smoothing, gap handling, what to smooth
- Section 4: **FilterPy API** — batch_filter + rts_smoother usage, UKF rts_smoother, exact source code
- Section 5: **UCMCTrack integration** — 4 strategies (A-D) with complete Python code, HOTA impact analysis
- Section 6: **Issues** — over-smoothing, LocA degradation, Q tuning guide, edge cases

### 13. `resources.md` (21 KB)
**Purpose**: Curated external resources for learning.
- Lines 7-23: YouTube videos (Kalman filter series, MOT tutorials)
- Lines 25-74: Blog posts (55+ entries with quality ratings 1-5)
- Lines 75-102: Papers with code (14 key papers + GitHub links)
- Lines 103-151: GitHub repos (14 educational repos) + online courses (10 courses)
- Lines 153-180: Reference papers, recommended learning path

---

## Critical Numbers (memorize these)

| Metric | Value | Source |
|---|---|---|
| Current HOTA | 62.413 | exp_counter.txt |
| Current AssA | 49.557 | results.tsv |
| Current DetA | ~78.6 | eval output |
| Experiments run | 334 | exp_counter.txt |
| Motion-only ceiling | ~63-64 | math_comparison_optimality |
| MeMoSORT HOTA | 67.9 | alt_association_methods |
| Best with ReID | 73.4 (MOTRv2) | alt_association_methods |
| AssA needed for HOTA=65 | 53.8 | math_comparison_optimality |
| AssA needed for HOTA=70 | 62.3 | math_comparison_optimality |
| Position info during crossings | 0.25 bits | math_comparison_optimality |
| Height info | 0.07 bits | math_comparison_optimality |
| Direction reversal rate | 21.5% | dancetrack_analysis |
| Height discrimination | useless (47.8% pairs <10%) | dancetrack_analysis |
| Adaptive Q trigger rate | 17.4% | math_comparison_motion |
| Improvement rate (last 159 exps) | 0.003 HOTA/exp | math_comparison_optimality |

---

## Files in knowledge_base/

```
knowledge_base/
├── INDEX.md                        ← YOU ARE HERE (read this first)
├── actionable_findings.md          ← Priority-ranked action items (read 2nd)
├── math_comparison_motion.md       ← Our KF vs theory (gaps in motion model)
├── math_comparison_association.md  ← Our cost vs theory (proves NLL optimality)
├── math_comparison_optimality.md   ← System-level limits and targets
├── alt_motion_models.md            ← IMM, GP, Social LSTM, Neural ODE details
├── alt_association_methods.md      ← MHT, JPDA, LDP, SUSHI, MeMoSORT details
├── alt_postprocessing.md           ← RTS smoother, GP interp, motion re-ID details
├── alternative_algorithms.md       ← Overview + DanceTrack SOTA leaderboard
├── dancetrack_analysis.md          ← Dataset statistics and difficulty analysis
├── tracking_fundamentals.md        ← Textbook reference for all concepts
├── tracking_math.md                ← Rigorous mathematical derivations
├── resources.md                    ← YouTube, blogs, courses, repos
├── rts_deep_dive.md                ← RTS smoother variants, FilterPy API, UCMCTrack integration
└── analyze_dancetrack.py           ← Python script for dataset analysis
```
