# Multi-Object Tracking (MOT) Fundamentals

A comprehensive reference covering the mathematical foundations, algorithms, and evaluation
methodology used in modern multi-object tracking systems. Written in the context of the
UCMCTrack research project targeting DanceTrack.

---

## 1. Kalman Filter Mathematics

The Kalman filter is the backbone of nearly every tracking-by-detection system. It provides
a recursive, minimum-variance state estimator for linear-Gaussian systems.

### 1.1 State-Space Model

A discrete-time linear system is described by:

```
x_k = F * x_{k-1} + G * w_k        (state transition)
z_k = H * x_k   + v_k              (measurement)
```

| Symbol | Meaning |
|--------|---------|
| `x_k` in R^n | State vector at time k |
| `z_k` in R^m | Measurement vector at time k |
| `F` (n x n) | State transition matrix |
| `H` (m x n) | Observation (measurement) matrix |
| `G` (n x p) | Process noise input matrix |
| `w_k ~ N(0, Q_0)` | Process noise (acceleration disturbance) |
| `v_k ~ N(0, R)` | Measurement noise |

For a 2D constant-velocity model (the workhorse of MOT), the state is:

```
x = [x, vx, y, vy]^T
```

with transition matrix (dt = inter-frame interval):

```
F = | 1  dt  0   0 |
    | 0   1  0   0 |
    | 0   0  1  dt |
    | 0   0  0   1 |
```

observation matrix (we observe position only):

```
H = | 1  0  0  0 |
    | 0  0  1  0 |
```

and noise input matrix:

```
G = | dt^2/2   0      |
    | dt       0      |
    | 0        dt^2/2 |
    | 0        dt     |
```

The process noise covariance is then:

```
Q = G * diag(wx, wy) * G^T
```

where `wx`, `wy` are the spectral densities of the acceleration noise in each axis.
This is exactly the formulation used in `tracker/kalman.py` (KalmanTracker.__init__).

### 1.2 Predict Step

```
x_hat_{k|k-1} = F * x_hat_{k-1|k-1}             (predicted state)
P_{k|k-1}     = F * P_{k-1|k-1} * F^T + Q       (predicted covariance)
```

The predicted covariance grows each frame by `Q`, reflecting increasing positional
uncertainty when no measurement is available. For a coasted (unmatched) track, each
successive predict-without-update inflates P, which widens the association gate.

### 1.3 Update Step

When a measurement `z_k` is associated to the track:

```
Innovation:      y_k = z_k - H * x_hat_{k|k-1}
Innovation cov:  S_k = H * P_{k|k-1} * H^T + R
Kalman gain:     K_k = P_{k|k-1} * H^T * S_k^{-1}
Updated state:   x_hat_{k|k} = x_hat_{k|k-1} + K_k * y_k
Updated cov:     P_{k|k} = (I - K_k * H) * P_{k|k-1}
```

The Kalman gain `K` balances trust between the prediction and the measurement:
- When `R` is large (noisy detector), `K` shrinks and the filter trusts the prediction.
- When `P` is large (uncertain prediction), `K` grows and the filter trusts the measurement.

### 1.4 Innovation and Mahalanobis Distance

The **innovation** (or measurement residual) `y_k = z_k - H * x_hat_{k|k-1}` is the
discrepancy between where we predicted the object and where we detected it.

The **Mahalanobis distance** normalizes this by the innovation covariance:

```
d_M^2 = y_k^T * S_k^{-1} * y_k
```

Under correct model assumptions, `d_M^2 ~ chi-squared(m)` where `m` is the measurement
dimension. For `m = 2` (2D position):

| Confidence | chi-squared threshold |
|------------|----------------------|
| 90%        | 4.605                |
| 95%        | 5.991                |
| 99%        | 9.210                |

UCMCTrack uses thresholds `a1` (confirmed tracks) and `a2` (tentative tracks) as gates
on the total cost, which equals `d_M^2 + log|S|`.

### 1.5 Log-Determinant Normalization

The cost function used in UCMCTrack is not raw Mahalanobis distance but:

```
cost = d_M^2 + log|S|
```

This is the negative log-likelihood of the innovation under a Gaussian model (up to a
constant). The `log|S|` term is critical because:

1. It penalizes tracks with large uncertainty ellipses, preventing "greedy" coasted tracks
   (which have inflated P and therefore inflated S) from swallowing detections that should
   go to well-localized tracks.
2. Without it, a track with huge uncertainty (coasted for many frames) would have a
   *smaller* Mahalanobis distance to any detection than a precise track, creating perverse
   incentives.
3. It creates a natural, self-consistent gating: as a track coasts, both `d_M^2` and
   `log|S|` change in a principled way.

This is the key insight behind UCMC (Uncertainty-Compensated Mahalanobis Cost). The full
derivation comes from the Gaussian log-likelihood:

```
-2 * log p(z | track) = d_M^2 + log|S| + m*log(2*pi)
```

Dropping the constant `m*log(2*pi)` gives the UCMC cost.

### 1.6 Adaptive Process Noise (NIS-Based Q Scaling)

The **Normalized Innovation Squared** (NIS) is identical to the Mahalanobis distance of
the innovation:

```
NIS = y_k^T * S_k^{-1} * y_k
```

Under correct modeling, `E[NIS] = m` (the measurement dimension). If the observed NIS
consistently exceeds `m`, the model underestimates the process noise.

UCMCTrack implements adaptive Q scaling in `kalman.py`:

```python
if nis > 3.5:   # chi-squared threshold for 2 DOF (~97th percentile)
    scale = min(nis / 4.0, 8.0)
    Q = Q_base * scale
else:
    Q = Q_base
```

This means: if the object is maneuvering (large innovation), temporarily inflate the
process noise so the filter becomes more responsive. The scale is capped at 8x to prevent
divergence.

This is a simplified form of an **adaptive Kalman filter**. More principled approaches
include:
- **Innovation-based adaptive estimation (IAE)**: windowed NIS average to estimate Q.
- **Interacting Multiple Model (IMM)**: run multiple filters in parallel with different
  Q values and merge estimates based on model likelihoods.

### 1.7 Extended and Unscented Kalman Filters

**Extended Kalman Filter (EKF)**: For nonlinear dynamics `x_k = f(x_{k-1}) + w_k`,
linearize around the current estimate:

```
F_k = df/dx |_{x=x_hat_{k-1|k-1}}
```

Then apply the standard KF equations with `F_k` replacing `F`. Weakness: linearization
error can cause divergence if the nonlinearity is strong.

**Unscented Kalman Filter (UKF)**: Instead of linearizing, propagate a set of
deterministically chosen **sigma points** through the nonlinear function:

```
X_i = x_hat +/- sqrt((n+lambda) * P)_i   for i = 1..2n
```

The transformed sigma points capture mean and covariance to second order (vs first for
EKF). The UKF avoids computing Jacobians entirely.

For DanceTrack with non-linear dancer motion, a UKF or IMM could theoretically help, but
in practice the dominant error source is the motion model itself (constant velocity is
wrong for dancers), not linearization error.

### 1.8 Interacting Multiple Model (IMM)

The IMM estimator runs `r` Kalman filters in parallel, each with a different motion model
(e.g., constant velocity, constant acceleration, coordinated turn). At each step:

1. **Mixing**: Compute mixed initial conditions for each model using transition
   probabilities `p_ij` (Markov switching model).
2. **Filtering**: Each model runs its own predict-update cycle.
3. **Model probability update**: Update the probability of each model using the
   innovation likelihood:

```
mu_j(k) = L_j(k) * c_bar_j / c
```

where `L_j(k) = N(y_j; 0, S_j)` is the innovation likelihood for model j.

4. **Estimate combination**: Final estimate is the probability-weighted mixture:

```
x_hat = sum_j mu_j * x_hat_j
P     = sum_j mu_j * [P_j + (x_hat_j - x_hat)(x_hat_j - x_hat)^T]
```

For DanceTrack, a two-model IMM (constant-velocity + constant-acceleration, or
constant-velocity + random-walk) could adapt to the frequent acceleration changes.

### 1.9 Why Constant-Velocity Works for Most MOT Scenarios

In pedestrian tracking (MOT17/MOT20) and vehicle tracking (KITTI), objects move at
roughly constant velocity between frames (30 fps, slow acceleration). The constant-velocity
model is well-matched because:

1. At 30 fps, `dt = 33ms`. Even a fast pedestrian (1.5 m/s) moves only ~5 cm per frame.
   Acceleration effects over 33ms are negligible.
2. Process noise `Q` absorbs small deviations from CV.
3. More complex models (CA, coordinated turn) add state dimensions, increasing estimation
   noise and computational cost without meaningful benefit.

The model breaks down when:
- Frame rate is low (dt is large, acceleration matters).
- Objects undergo rapid, sustained acceleration (dancers, athletes).
- Objects interact physically (collisions, pushing).

---

## 2. Data Association Algorithms

Data association is the problem of matching detections to existing tracks. It is the
combinatorial heart of multi-object tracking and often the primary differentiator between
trackers.

### 2.1 Problem Formulation

Given:
- `N` tracks with predicted positions `{x_hat_1, ..., x_hat_N}`
- `M` detections `{z_1, ..., z_M}`
- A cost matrix `C` of size `M x N` where `C[i,j]` is the cost of assigning detection
  `i` to track `j`

Find an assignment `pi: {1..M} -> {1..N} union {null}` that minimizes total cost, subject
to each track receiving at most one detection and each detection assigned to at most one
track.

This is a **linear assignment problem** (LAP), a special case of minimum-weight bipartite
matching.

### 2.2 Hungarian Algorithm (Kuhn-Munkres)

The classical solution to LAP. Complexity: `O(n^3)` for an `n x n` matrix.

**Key steps:**
1. Subtract row minima, then column minima (initial reduction).
2. Find a maximum matching in the zero-cost subgraph.
3. If the matching is complete, done. Otherwise, adjust dual variables (prices) and repeat.

The algorithm guarantees a **globally optimal** assignment. It is used in DeepSORT and
many academic trackers.

**Practical note**: For large `n`, the `O(n^3)` cost can be a bottleneck. UCMCTrack uses
`lapjv` (Jonker-Volgenant algorithm), which is also `O(n^3)` worst-case but is typically
faster in practice due to better initialization via auction-like bidding.

### 2.3 Auction Algorithm (Bertsekas)

An alternative to Hungarian matching that is parallelizable and often faster on sparse
cost matrices.

**Concept**: Each "bidder" (detection) bids for its preferred "object" (track). Objects
are assigned to the highest bidder. Prices adjust upward to break ties. The algorithm
terminates when all bidders are assigned.

Complexity: `O(n^2 * log(n * C_max))` with epsilon-scaling.

The Jonker-Volgenant (JV) algorithm used in `lapjv` is a hybrid that combines shortest
augmenting path (like Hungarian) with auction-like initialization.

### 2.4 Cascaded Association (ByteTrack Style)

ByteTrack introduced a two-stage association strategy that is now standard:

1. **First stage**: Associate high-confidence detections (`score >= tau`) with all
   confirmed/coasted tracks using the primary cost function.
2. **Second stage**: Associate remaining low-confidence detections (`score < tau`) with
   unmatched tracks from stage 1.

The insight: low-confidence detections often correspond to occluded objects. By reserving
them for the second stage, they serve as "lifelines" for tracks that would otherwise coast.

UCMCTrack implements this exact pattern in `ucmc.py` (data_association + associate methods
with `high_score` threshold).

### 2.5 Global Nearest Neighbor (GNN)

GNN is just the standard LAP solution: pick the assignment that minimizes total cost.
It is "global" in that it considers all track-detection pairs simultaneously (vs greedy
nearest-neighbor which assigns one at a time).

Limitation: GNN commits to a single hypothesis. If the assignment is wrong, the error
propagates forward.

### 2.6 Joint Probabilistic Data Association (JPDA)

Instead of committing to a single assignment, JPDA computes the **marginal association
probability** `beta_{ij}` that detection `j` originated from track `i`, summing over all
feasible joint events.

The state update becomes a weighted combination:

```
x_hat_{k|k} = x_hat_{k|k-1} + K * sum_j beta_{ij} * (z_j - H * x_hat_{k|k-1})
```

The covariance update includes a **spread-of-innovations** term that accounts for
association uncertainty:

```
P_{k|k} = beta_0 * P_{k|k-1} + (1 - beta_0) * P_standard
         + K * [sum_j beta_{ij} * y_j * y_j^T - y_bar * y_bar^T] * K^T
```

where `beta_0` is the probability that no detection originated from the track.

**Pros**: Handles clutter and missed detections gracefully.
**Cons**: Exponential in the number of tracks/detections for exact computation. Practical
implementations use gating and clustering to reduce complexity.

### 2.7 Probabilistic Data Association Filter (PDAF)

PDAF is the single-target version of JPDA. For a single track with multiple candidate
detections within the gate, it computes association probabilities and performs a weighted
update. JPDA extends this to the multi-target case by enforcing the constraint that each
detection belongs to at most one target.

### 2.8 Multiple Hypothesis Tracking (MHT)

MHT maintains a tree of hypotheses, each representing a different association history.
At each frame, every feasible assignment generates a new branch. Pruning strategies
(N-best, ratio test, sliding window) keep the tree manageable.

**Strengths**: Can retroactively correct association errors by selecting a different
branch. Theoretically optimal in a Bayesian sense.

**Weaknesses**: Exponential growth of hypotheses requires aggressive pruning. Complex
implementation. Largely replaced by neural approaches for online tracking.

Reid (1979) formulated the original MHT. Modern variants include track-oriented MHT
(TOMHT), which organizes hypotheses per track rather than globally.

### 2.9 Min-Cost Network Flow

The association problem across an entire sequence can be formulated as a min-cost flow
problem on a graph:

- **Nodes**: One per detection, plus source `s` and sink `t`.
- **Edges**: Between detections in consecutive frames (association), plus edges from `s`
  (track birth) and to `t` (track death).
- **Costs**: Negative log-likelihood of the association/birth/death.
- **Flow**: Each unit of flow corresponds to one track through the sequence.

This gives a **globally optimal** solution over the entire sequence. The LP relaxation is
tight (the constraint matrix is totally unimodular), so it can be solved in polynomial
time via the successive shortest paths algorithm.

Pioneered by Zhang et al. (2008) and widely used in offline/batch trackers. The
`tracker/mcf_linker.py` file in this codebase implements a fragment-linking variant.

---

## 3. Distance Metrics for Tracking

### 3.1 Mahalanobis Distance

The statistically principled distance for Kalman-filter-based tracking:

```
d_M^2(z, track) = (z - H*x_hat)^T * S^{-1} * (z - H*x_hat)
```

where `S = H * P * H^T + R` is the innovation covariance.

**Properties:**
- Accounts for uncertainty in both prediction (`P`) and measurement (`R`).
- Scale-invariant: a 10-pixel error on a nearby (well-localized) object is penalized more
  than on a far (uncertain) object.
- Under Gaussian assumptions, `d_M^2 ~ chi-squared(m)`, enabling principled gating.

**With log-det normalization** (UCMC cost):
```
cost = d_M^2 + log|S|
```

This is the negative log-likelihood cost. The `log|S|` term prevents coasted tracks
(large `S`) from having artificially low Mahalanobis distances, as discussed in Section 1.5.

### 3.2 Intersection over Union (IoU)

```
IoU(A, B) = |A intersect B| / |A union B|
```

where A and B are bounding boxes. Range: [0, 1]. Used as a distance: `d_IoU = 1 - IoU`.

**Advantages:**
- No state estimation needed; purely geometric.
- Works directly on detector output.
- Robust to scale variations.

**Disadvantages:**
- IoU = 0 for non-overlapping boxes, regardless of how close they are. No gradient signal.
- Cannot handle large displacements between frames.
- Conflates localization quality with association quality.

**Generalized IoU (GIoU):**
```
GIoU(A, B) = IoU(A, B) - |C \ (A union B)| / |C|
```
where `C` is the smallest enclosing box. Range: [-1, 1]. Provides gradient even for
non-overlapping boxes.

### 3.3 C-BIoU (Buffered IoU)

Used in UCMCTrack's cost matrix construction. The tracked object's last bounding box is
expanded by a buffer proportional to the number of frames since last association:

```
buffer = min(death_count * 0.05, 0.5)
expanded_box = last_box expanded by buffer fraction in each dimension
```

Then IoU is computed between the expanded box and the detection. If IoU < 0.01, a large
penalty (10.0) is added to the Mahalanobis cost. This acts as a **spatial gate** that
adapts with coast duration -- recently-seen tracks have tight gates while long-coasted
tracks are more tolerant.

### 3.4 Euclidean Distance

```
d_E = ||z - H*x_hat||_2
```

**Limitations for tracking:**
- Ignores uncertainty: a 10-pixel error is the same whether the prediction covariance is
  1 pixel or 100 pixels.
- Scale-dependent: objects at different distances have different pixel scales.
- Cannot do principled gating.

SORT originally used IoU rather than Euclidean distance precisely because of these issues.

### 3.5 Cosine Distance for Appearance Features

For Re-ID (appearance) features `a_i` and `a_j` (L2-normalized embeddings):

```
d_cos = 1 - a_i^T * a_j
```

Range: [0, 2] for normalized vectors. DeepSORT combines Mahalanobis and cosine distance:

```
cost = lambda * d_M^2 + (1 - lambda) * d_cos
```

The appearance feature provides identity information that pure motion cannot capture,
especially crucial for DanceTrack where dancers swap spatial positions during choreography.

### 3.6 Height Consistency Penalty

UCMCTrack adds a height-ratio penalty to the cost matrix:

```
h_ratio = |h_det - h_track| / h_track
h_cost  = 32.0 * h_ratio^2
```

This is a soft constraint ensuring that a track is not matched to a detection of vastly
different size, which would indicate a different object (or camera artifact). The quadratic
scaling makes the penalty grow rapidly for large mismatches.

---

## 4. Track Lifecycle Management

### 4.1 Track States

UCMCTrack (and most tracking-by-detection systems) uses a three-state model:

```
         matched         matched              unmatched (max_age)
  Birth ---------> Tentative ---------> Confirmed ---------> Deleted
                     |                     |   ^
                     | unmatched           |   | matched
                     v                     v   |
                   Deleted              Coasted
                                           |
                                           | unmatched (max_age)
                                           v
                                        Deleted
```

| State | Meaning |
|-------|---------|
| **Tentative** | Newly created track, not yet reliable. Needs `birth_count` consecutive matches to confirm. |
| **Confirmed** | Mature track actively being matched to detections. Outputs trajectory. |
| **Coasted** | Confirmed track that has lost its detection (occlusion, missed detection). Prediction continues but no update. |
| **Deleted** | Track removed from active set after exceeding `max_age` without association. |

### 4.2 Birth Logic

When a high-confidence detection is unmatched after all association stages, a new tentative
track is created with:
- Initial state: position from detection, velocity = 0.
- Initial covariance P: diagonal with positional variance = 1 and velocity variance =
  `vmax^2 / 3` (uniform prior over [-vmax, vmax]).

### 4.3 N-of-M Confirmation (Hysteresis)

To prevent spurious detections from creating persistent tracks:

- A tentative track must be matched in `N` of its first `M` frames to be promoted to
  confirmed.
- UCMCTrack uses a simple counter: `birth_count` incremented on match. If
  `birth_count >= threshold`, promote. If unmatched while tentative, delete immediately.

This is a **hysteresis filter** that requires consistent evidence before committing to a
track.

### 4.4 Death Logic

A confirmed/coasted track is deleted when `death_count > max_age`, where `death_count`
increments each frame the track is unmatched and resets to 0 on match.

The `max_age` parameter controls the trade-off:
- **Large max_age**: Tracks survive long occlusions but may accumulate drift and cause
  identity switches when they re-associate with the wrong detection.
- **Small max_age**: Less drift risk but frequent track breaks (fragmenting the trajectory).

For DanceTrack, this trade-off is particularly acute: dancers occlude each other frequently
but also swap positions, making long coasting dangerous.

### 4.5 Track Scoring and Confidence

Some trackers maintain a track score that accumulates evidence:

```
score_k = alpha * score_{k-1} + (1 - alpha) * matched_k
```

where `matched_k in {0, 1}`. Tracks below a threshold are deleted. This is more graceful
than hard death-counting but adds a tuning parameter.

---

## 5. MOT Evaluation Metrics

### 5.1 HOTA (Higher Order Tracking Accuracy)

HOTA (Luiten et al., 2021) is the primary metric for DanceTrack and MOT challenges.

```
HOTA = sqrt(DetA * AssA)
```

It is the geometric mean of **Detection Accuracy** (DetA) and **Association Accuracy**
(AssA), computed at each IoU threshold alpha and averaged:

```
HOTA_alpha = sqrt(DetA_alpha * AssA_alpha)
HOTA = (1/|A|) * sum_{alpha in A} HOTA_alpha
```

where `A = {0.05, 0.10, ..., 0.95}` is the set of IoU thresholds.

#### Detection Accuracy (DetA)

```
DetA_alpha = |TP_alpha| / (|TP_alpha| + |FP_alpha| + |FN_alpha|)
```

This measures how well the tracker detects objects (given the detector output). It is
primarily a function of the detector quality and the tracker's ability to output
detections (not skip them).

#### Association Accuracy (AssA)

For each true-positive pair `(detection, ground_truth)` at threshold alpha, define:

```
A(c) = |TPA(c)| / (|TPA(c)| + |FPA(c)| + |FNA(c)|)
```

where TPA, FPA, FNA count the temporal associations (how consistently the predicted and
ground-truth track IDs co-occur over time). Then:

```
AssA_alpha = (1/|TP_alpha|) * sum_{c in TP_alpha} A(c)
```

AssA measures identity preservation: does the tracker maintain the same ID for the same
object across time?

### 5.2 MOTA (Multiple Object Tracking Accuracy)

```
MOTA = 1 - (FN + FP + IDSW) / GT
```

where GT is the total number of ground-truth objects across all frames.

**Limitations:**
- Dominated by FN and FP (detection quality), not association quality.
- Identity switches (IDSW) are a tiny fraction of total errors, making MOTA insensitive
  to association performance.
- Can be negative (if errors exceed GT).
- A tracker that outputs zero tracks achieves MOTA = 1 - FN/GT = 0, which can be higher
  than a tracker that outputs many false positives.

### 5.3 MOTP (Multiple Object Tracking Precision)

```
MOTP = sum_{matched} d(i, j) / |matched|
```

Average overlap (or distance) between matched predictions and ground truth. Measures
localization quality, not tracking quality. Generally determined by the detector.

### 5.4 IDF1 (ID F1 Score)

```
IDF1 = 2 * IDTP / (2 * IDTP + IDFP + IDFN)
```

where IDTP counts the number of frames where the correct identity is assigned. IDF1
measures identity preservation more directly than MOTA.

**Computation**: Uses a global optimal matching between predicted and ground-truth
trajectories (not per-frame) to find the ID assignment that maximizes IDTP.

### 5.5 Why AssA is the Key Metric for Association Improvement

When the detector is fixed (same detections for all experiments), DetA is approximately
constant across tracker variants. Therefore:

```
HOTA approx sqrt(const * AssA)   =>   HOTA propto sqrt(AssA)
```

Improving association (reducing ID switches, maintaining identity through occlusion) is
the primary lever for improving HOTA when the detector is held fixed. This is exactly the
situation in UCMCTrack research: same YOLOX detections, vary the association algorithm.

The square-root relationship means diminishing returns: improving AssA from 0.40 to 0.45
(+12.5%) improves HOTA by only ~6%.

### 5.6 Identity Switches (IDSW)

An identity switch occurs when a ground-truth object's assigned predicted ID changes
between consecutive frames. IDSW is a count, not a rate, making it hard to compare across
sequences of different lengths.

HOTA's AssA subsumes IDSW information in a more principled way by measuring the full
temporal association overlap, not just switch events.

---

## 6. Key MOT Paradigms

### 6.1 Tracking-by-Detection

The dominant paradigm. A separate detector provides per-frame bounding boxes; the tracker
associates them across time.

#### SORT (Bewley et al., 2016)
- Kalman filter (constant velocity, bbox state: [x,y,s,r,vx,vy,vs])
- Hungarian algorithm with IoU distance
- No appearance features
- Simple, fast, effective for linear motion

#### DeepSORT (Wojke et al., 2017)
- Adds a Re-ID CNN that extracts 128-d appearance embeddings
- Combined cost: Mahalanobis + cosine distance
- Cascade matching: priority to recently seen tracks
- Gallery of recent appearance features per track

#### ByteTrack (Zhang et al., 2022)
- Key insight: use low-confidence detections for association
- Two-stage matching: high-conf detections first, then low-conf detections
- IoU-only association (no appearance features)
- BYTE association strategy is now standard

#### OC-SORT (Cao et al., 2023)
- **Observation-Centric Re-Update**: when a coasted track is re-associated, retroactively
  smooth the trajectory using the missed observations.
- **Observation-Centric Momentum (OCM)**: use direction consistency between the observation
  trajectory and the predicted trajectory as an additional cost term.
- Targets the "accumulated error during occlusion" problem in Kalman filtering.

#### UCMCTrack (Yi et al., 2024)
- **Mapped Mahalanobis Distance**: projects detections to ground plane using camera
  homography, computing Mahalanobis distance in ground-plane coordinates.
- **UCMC cost**: `d_M^2 + log|S|` (uncertainty-compensated).
- Achieves strong motion-only results by exploiting the ground-plane representation.
- This codebase extends UCMCTrack with adaptive Q, height penalties, C-BIoU gating,
  and post-processing (fragment merging, short track removal).

### 6.2 Joint Detection and Tracking

#### FairMOT (Zhang et al., 2021)
- Single network outputs both detections and Re-ID features
- Anchor-free detector (CenterNet) to reduce Re-ID feature ambiguity
- Multi-task learning: detection loss + Re-ID loss

#### CenterTrack (Zhou et al., 2020)
- Takes two consecutive frames + prior heatmap as input
- Predicts current detections + offset to previous frame position
- Greedy matching based on predicted offsets
- Simple and fast but struggles with long occlusions

### 6.3 Graph-Based Methods

#### Lifted Disjoint Paths (Hornakova et al., 2020)
- Models tracking as a combinatorial optimization on a graph
- "Lifted" edges connect non-adjacent frames for long-range association
- Solved via ILP relaxation
- Strong offline performance but computationally expensive

#### Min-Cost Flow (Zhang et al., 2008)
- See Section 2.9. Elegant formulation that yields globally optimal trajectories
  for the entire sequence.
- Offline only; cannot handle online streaming.

### 6.4 Transformer-Based Methods

#### MOTR (Zeng et al., 2022)
- End-to-end trainable tracker using DETR-style architecture
- Track queries persist across frames, naturally performing association
- Autoregressive: each frame's track queries are the output of the previous frame
- Avoids hand-crafted association entirely

#### TrackFormer (Meinhardt et al., 2022)
- Similar concept: track queries carry identity information
- New detections become new track queries
- Training requires careful handling of identity supervision
- Performance competitive with tracking-by-detection on some benchmarks

**Limitation of transformer-based approaches:** They require end-to-end training on the
specific tracking dataset, making them less modular. Tracking-by-detection allows using
any off-the-shelf detector and focusing research on the association component.

---

## 7. DanceTrack-Specific Challenges

### 7.1 Dataset Overview

DanceTrack (Sun et al., 2022) is a multi-object tracking benchmark featuring group
dancing scenarios. Key statistics:
- 100 videos (40 train, 25 val, 35 test)
- ~105K frames, ~990 tracks
- Average track length: ~500 frames
- Objects: human dancers performing choreographed routines

### 7.2 Non-Linear Motion

Dancers exhibit:
- **Spins and rotations**: Angular velocity changes rapidly, causing the bounding box
  center to move non-linearly.
- **Jumps**: Vertical acceleration deviates from constant velocity.
- **Direction reversals**: A dancer may move left, stop, and move right within a few
  frames. The constant-velocity model predicts continued leftward motion.
- **Tempo changes**: Synchronized speed-ups and slow-downs tied to music.

The constant-velocity Kalman filter is fundamentally mismatched to this motion. The
process noise `Q` must be large enough to accommodate maneuvers, but large `Q` means
large prediction uncertainty, which weakens the discriminative power of the Mahalanobis
distance.

Quantitatively: on MOT17 (pedestrians), motion-only trackers achieve ~78 HOTA. On
DanceTrack, the same approach yields ~47-55 HOTA. The ~25-point gap is primarily due
to association failures from non-linear motion.

### 7.3 Group Choreography and Appearance Similarity

Dancers in the same group typically wear **identical costumes**. This means:
- Appearance-based Re-ID features have very low discriminative power.
- Cosine distance between different dancers is often < 0.3 (very similar).
- Even state-of-the-art Re-ID models struggle to distinguish dancers.

This is the inverse of the typical MOT scenario where appearance is the primary cue and
motion is supplementary. On DanceTrack, **motion is the primary cue** (when it works) and
appearance provides marginal benefit at best.

### 7.4 Crossing Trajectories and Occlusion

Choreography often involves:
- **Cross-overs**: Two dancers pass through the same spatial location in opposite
  directions. A motion-only tracker easily swaps their identities.
- **Brief occlusion**: One dancer passes behind another for 5-15 frames. The coasted
  track must survive and re-associate correctly.
- **Group formations**: Multiple dancers converge to the same area, creating a dense
  cluster where association is ambiguous.

The combination of identical appearance + crossing trajectories makes DanceTrack
exceptionally challenging. Neither motion nor appearance alone can resolve these cases.

### 7.5 Why Motion-Only Tracking is Fundamentally Limited

Consider two dancers crossing paths. At the crossing point:
- Motion predictions for both tracks converge to the same location.
- Without appearance features, the association is a coin flip (50% chance of swap).
- Post-hoc correction (fragment merging, trajectory smoothness) can fix some swaps but
  not all.

The theoretical limit for a motion-only tracker depends on:
1. Frequency of crossing events.
2. Duration of occlusion at crossings.
3. How distinguishable the motion patterns are (speed, trajectory curvature).

Empirically, the best motion-only results on DanceTrack are in the HOTA 55-63 range
(this project has achieved 62.342). Appearance-based trackers achieve 65-75+ HOTA.

### 7.6 Strategies for DanceTrack

Approaches that help on DanceTrack:
- **Adaptive process noise**: Increase Q during maneuvers (NIS-based, as in this codebase).
- **Long-range re-identification**: Use trajectory shape over a window, not just
  instantaneous velocity, to resolve crossings.
- **Fragment merging**: Post-processing to stitch broken trajectories based on spatial
  and temporal consistency.
- **Short track removal**: Spurious short tracks degrade AssA; removing tracks < N frames
  can improve the metric.
- **C-BIoU gating**: Expanding the IoU gate for coasted tracks allows re-association
  after displacement during occlusion.
- **Height consistency**: Penalizing height mismatches prevents association with nearby
  but differently-scaled detections.

---

## References

1. Kalman, R. E. (1960). "A New Approach to Linear Filtering and Prediction Problems." Journal of Basic Engineering.
2. Kuhn, H. W. (1955). "The Hungarian Method for the Assignment Problem." Naval Research Logistics Quarterly.
3. Jonker, R. & Volgenant, A. (1987). "A shortest augmenting path algorithm for dense and sparse linear assignment problems." Computing.
4. Reid, D. (1979). "An algorithm for tracking multiple targets." IEEE Transactions on Automatic Control.
5. Zhang, L. et al. (2008). "Global data association for multi-object tracking using network flows." CVPR.
6. Bewley, A. et al. (2016). "Simple Online and Realtime Tracking." ICIP.
7. Wojke, N. et al. (2017). "Simple Online and Realtime Tracking with a Deep Association Metric." ICIP.
8. Bar-Shalom, Y. & Li, X.-R. (1995). "Multitarget-Multisensor Tracking: Principles and Techniques." YBS Publishing.
9. Luiten, J. et al. (2021). "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking." IJCV.
10. Zhang, Y. et al. (2022). "ByteTrack: Multi-Object Tracking by Associating Every Detection Box." ECCV.
11. Cao, J. et al. (2023). "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking." CVPR.
12. Sun, P. et al. (2022). "DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion." CVPR.
13. Yi, S. et al. (2024). "UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation." AAAI.
14. Zeng, F. et al. (2022). "MOTR: End-to-End Multiple-Object Tracking with Transformer." ECCV.
15. Meinhardt, T. et al. (2022). "TrackFormer: Multi-Object Tracking with Transformers." CVPR.
16. Hornakova, A. et al. (2020). "Lifted Disjoint Paths with Application in Multiple Object Tracking." ICML.
17. Fortmann, T. et al. (1983). "Sonar Tracking of Multiple Targets Using Joint Probabilistic Data Association." IEEE Journal of Oceanic Engineering.
18. Blom, H. & Bar-Shalom, Y. (1988). "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficients." IEEE Transactions on Automatic Control.
