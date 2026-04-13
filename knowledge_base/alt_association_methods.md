# Advanced Data Association Methods for Multi-Object Tracking

A comprehensive reference on alternative association paradigms beyond the per-frame
Hungarian algorithm. Each method includes mathematical formulation, algorithmic details,
complexity analysis, and integration guidance for the UCMCTrack codebase.

**Context:** UCMCTrack currently uses frame-by-frame linear assignment (Jonker-Volgenant
via `lapjv`) with Mahalanobis distance + height consistency + C-BIoU gating. Current
best on DanceTrack: HOTA=62.4. The challenge: dancers with near-identical appearance
who frequently cross paths, making motion-only association extremely difficult.

**Primary references:**
- Hornakova et al. *Lifted Disjoint Paths with Application in MOT*. ICML 2020.
- Cetintas, Braso, Leal-Taixe. *Unifying Short and Long-Term Tracking with Graph Hierarchies*. CVPR 2023.
- Reid. *An Algorithm for Tracking Multiple Targets*. IEEE TAC 1979.
- Bar-Shalom & Fortmann. *Tracking and Data Association*. Academic Press 1988.
- Zhang, Li, Nevatia. *Global Data Association for MOT Using Network Flows*. CVPR 2008.
- Poore & Robertson. *A New Lagrangian Relaxation Based Algorithm for Multidimensional Assignment*. 1997.

---

## 1. Lifted Disjoint Paths (ICML 2020)

### 1.1 Problem Overview

The standard disjoint paths (DP) problem finds a set of vertex-disjoint paths in a
directed acyclic graph (DAG) that maximizes the total edge cost. For MOT, each path
corresponds to a trajectory. The limitation: DP only considers local (edge-to-edge)
costs, so it cannot encode long-range constraints like "these two detections 50 frames
apart should NOT be the same person."

Lifted Disjoint Paths (LDP) extends DP with *lifted edges* -- additional edges that
encode long-range same/different-identity constraints without changing the feasible
solution space.

**Paper:** Hornakova, Henschel, Rosenhahn, Swoboda. ICML 2020.
**Code:** https://github.com/AndreaHor/LifT_Solver (C++ solver with Python wrapper, Matlab tracker)

### 1.2 Graph Construction for MOT

Given detections across T frames, construct a DAG G = (V, E_B, E_L):

**Vertices V:**
- Source node s and sink node t
- One node v_i for each detection i across all frames

**Base edges E_B (define feasible paths):**
- (s, v_i): detection i can start a new trajectory
- (v_i, t): detection i can end a trajectory
- (v_i, v_j) where frame(j) > frame(i): detection i can link to detection j
  (typically gated by temporal distance and spatial proximity)

**Lifted edges E_L (encode long-range constraints):**
- (v_i, v_j) where |frame(j) - frame(i)| can be large
- These do NOT add new paths -- they only influence the objective
- A lifted edge y_{ij} = 1 iff v_i and v_j are on the SAME path
- Positive cost on lifted edge: reward for linking (same identity)
- Negative cost on lifted edge: penalty for linking (different identity)

### 1.3 ILP Formulation

**Variables:**
- y_e in {0,1} for each base edge e in E_B (flow variables)
- y_uv in {0,1} for each lifted edge (u,v) in E_L (connectivity indicators)

**Objective (maximize):**
```
max  sum_{e in E_B} c_e * y_e  +  sum_{(u,v) in E_L} c_{uv} * y_{uv}
```
where c_e is the base edge cost (log-likelihood of linking detections) and c_{uv}
is the lifted edge cost (positive = same identity reward, negative = different penalty).

**Constraints:**

1. **Flow conservation** (standard DP constraints):
```
For each internal node v:
  sum_{e in delta^-(v)} y_e  =  sum_{e in delta^+(v)} y_e
```
where delta^-(v) and delta^+(v) are incoming and outgoing base edges of v.

2. **Node disjointness** (each detection used at most once):
```
For each internal node v:
  sum_{e in delta^-(v)} y_e  <= 1
```

3. **Lifted edge coupling -- Cut inequalities:**
If y_{uv} = 1 (u and v on same path), then every cut separating u from v must
have at least one active base edge:
```
For every cut C separating u from v in the base graph:
  y_{uv} <= sum_{e in C} y_e
```

4. **Lifted edge coupling -- Path inequalities:**
If there is an active path from u to v (all base edges on the path are 1),
then y_{uv} must be 1:
```
For every path P from u to v:
  y_{uv} >= sum_{e in P} y_e - |P| + 1
```
These are tighter than the analogous constraints for lifted multicut.

### 1.4 LP Relaxation and Cutting Plane Algorithm

The ILP is NP-hard (by reduction from integer multicommodity flow and 3-SAT).
The approach:

1. Relax integrality: y_e in [0,1], y_{uv} in [0,1]
2. Start with a small subset of constraints (flow conservation + node disjointness)
3. **Cutting plane loop:**
   a. Solve the LP relaxation
   b. Check if any cut/path inequalities are violated by the current solution
   c. If violated, add the most-violated inequalities to the LP
   d. Repeat until no violations found or iteration limit reached
4. Round the fractional LP solution to an integer solution

**Separation oracles:**
- Cut inequalities: find min-cut between u and v in the base graph with
  capacities y_e. If min-cut value < y_{uv}, the inequality is violated.
- Path inequalities: find the path P from u to v that maximizes
  sum(y_e for e in P) - |P| + 1. If this exceeds y_{uv}, violated.

### 1.5 Complexity

- LP relaxation: polynomial per iteration, but number of cutting plane iterations
  can be large
- Full ILP: NP-hard
- Practical runtime: minutes to hours for MOT sequences (offline method)
- MOT17 results: 60.5 MOTA, 65.6 IDF1

### 1.6 Integration with UCMCTrack

**Approach: Offline post-processing re-optimization**

The LDP formulation is inherently offline (batch), so it cannot replace the online
Hungarian assignment. Instead, use it as a post-processing stage:

1. Run UCMCTrack online to get initial trajectories
2. Extract all detections and initial assignments for the full sequence
3. Construct the LDP graph:
   - Base edges: use Mahalanobis distance as negative log-likelihood costs
   - Lifted edges: connect detections within N frames (N=30-100) and compute
     costs based on motion prediction consistency (e.g., whether a Kalman
     prediction from detection i lands near detection j)
4. Solve LDP to get globally optimal assignments
5. Replace the online assignments with LDP assignments

**Key benefit for DanceTrack:** Lifted edges can encode "these two detections
are the same dancer because the interpolated trajectory is smooth" even when
dancers cross paths in between.

**Implementation path:**
- Use the LifT_Solver C++ library via its Python wrapper
- Feed Mahalanobis-based costs as base edge weights
- Compute lifted edge costs from Kalman prediction consistency over long gaps
- Expected improvement: primarily in IDF1 and AssA (identity preservation)

**Estimated difficulty:** High. Requires C++ compilation, offline processing,
and careful cost design. Runtime may be prohibitive for long sequences.

---

## 2. SUSHI: Hierarchical Graph Association (CVPR 2023)

### 2.1 Overview

SUSHI (Short and long-term Unifying tracker with graph hierarchies) processes
video clips through a hierarchy of temporal windows, using graph neural networks
(GNNs) at each level to merge short tracklets into progressively longer tracks.

**Paper:** Cetintas, Braso, Leal-Taixe. CVPR 2023.
**Code:** https://github.com/dvl-tum/SUSHI

### 2.2 Hierarchical Architecture

The hierarchy has L levels (typically L=4), with increasing temporal spans:

```
Level 1:   5-frame subclips  -> merge detections into micro-tracklets
Level 2:  25-frame subclips  -> merge micro-tracklets into short tracklets
Level 3:  75-frame subclips  -> merge short tracklets into medium tracklets
Level 4: 150-frame subclips  -> merge medium tracklets into full tracks
```

At each level l:
1. **Graph construction:** Nodes = tracklets from level l-1. For each node,
   connect to its top-K nearest neighbors (K=15) based on spatial/temporal
   distance and motion similarity.
2. **GNN message passing:** Run a message passing network (MPN) over the graph
   to compute edge scores (probability that two tracklets belong to same identity).
3. **Edge classification:** Threshold edge scores to determine merges.
4. **Tracklet merging:** Merge connected components into longer tracklets.

### 2.3 GNN Architecture

Each "SUSHI block" uses the same GNN architecture with shared weights across
all hierarchy levels.

**Node features (for tracklet T_i):**
- Spatial: bounding box coordinates (center x, center y, width, height)
- Temporal: start frame, end frame, duration
- Motion: velocity estimated from tracklet, linear motion prediction
  (`--linear_center_only` flag)
- Appearance: ReID embeddings (fast-reid with ResNet-50 backbone, `fastreid_msmt_BOT_R50_ibn`)

**Edge features (for pair T_i, T_j):**
- Temporal gap between tracklets
- Spatial distance (bbox IoU, center distance)
- Motion compatibility: does linear extrapolation of T_i predict T_j's position?
- Appearance similarity: cosine distance between ReID embeddings

**Message passing:** Standard edge-conditioned message passing:
```
h_v^{l+1} = MLP_node(h_v^l, AGG({MLP_edge(h_v^l, h_u^l, e_{uv}) : u in N(v)}))
```
where AGG is a permutation-invariant aggregation (e.g., sum or mean).

**Edge classification:** After message passing, each edge gets a score:
```
s_{ij} = sigmoid(MLP_classifier(h_i^L, h_j^L, e_{ij}))
```

### 2.4 Training

- **Loss:** Binary cross-entropy on edge classification (same/different identity)
- **Sequential unfreezing:** Train level 1 first, then add level 2 (using
  tracklets produced by the frozen level 1), and so on. This ensures stable
  tracklet inputs at each level.
- Zero-initialized nodes (`--zero_nodes`), edge-level embeddings (`--edge_level_embed`)

### 2.5 DanceTrack Results (Test Set)

```
HOTA: 63.3    DetA: 80.1    AssA: 50.1    IDF1: 63.4    MOTA: 88.7
```

**Note:** SUSHI uses ReID appearance features. Without ReID, performance would
drop significantly on DanceTrack.

### 2.6 Integration with UCMCTrack

**Approach: Hierarchical post-processing with motion-only features**

The SUSHI paradigm can be adapted for motion-only tracking:

1. **Level 1 (5 frames):** Use UCMCTrack's existing online association to produce
   initial micro-tracklets. This is already done.

2. **Level 2 (25 frames):** Build a graph over the micro-tracklets. Edge features:
   - Temporal gap
   - Mahalanobis distance between Kalman-predicted endpoint of tracklet A and
     start of tracklet B
   - Height/width ratio consistency
   - Velocity consistency (cosine similarity of velocity vectors)
   Use a small MLP or GNN to classify edges.

3. **Level 3+ (75-150 frames):** Repeat with longer tracklets.

**Without appearance features**, replace ReID cosine similarity with:
- Kalman prediction consistency over the gap
- Height/width trajectory smoothness
- Velocity autocorrelation

**Implementation path:**
- Can be implemented as a pure Python post-processing module
- The GNN can be replaced with a simpler MLP on edge features for the
  motion-only case (fewer features, less need for message passing)
- Train on DanceTrack training set with ground truth identity labels

**Estimated improvement:** The hierarchical approach helps with long occlusions
and identity switches during crossing. Without ReID, expect moderate gains
(+0.5-1.5 HOTA) primarily from better fragment stitching.

**Estimated difficulty:** Medium. The hierarchy is straightforward to implement;
the GNN/MLP training requires a training pipeline but is well-documented.

---

## 3. Multiple Hypothesis Tracking (MHT)

### 3.1 Overview

MHT (Reid, 1979) defers the data association decision by maintaining multiple
hypotheses about which measurements belong to which tracks. Instead of committing
to a single best assignment at each frame, MHT maintains a tree of possible
assignment hypotheses and prunes unlikely branches as more data arrives.

**Key insight:** By looking ahead N frames before committing to an assignment,
MHT can resolve ambiguities that are impossible to resolve in a single frame
(e.g., two dancers crossing paths).

### 3.2 Hypothesis Tree Structure

At each frame k, a **global hypothesis** Omega_k^i is a complete, consistent
assignment of all measurements up to frame k to tracks. The set of all global
hypotheses forms a tree:

```
Frame 1:  Omega_1^1
          /        \
Frame 2:  Omega_2^1   Omega_2^2
         / \          / \
Frame 3:  ...  ...    ...  ...
```

Each global hypothesis is a partition of the measurement set into:
- **Track continuations:** measurement z_j assigned to existing track T_i
- **New track initiations:** measurement z_j starts a new track
- **False alarms:** measurement z_j is clutter

### 3.3 Track Score (Log-Likelihood Ratio)

For a track T with measurements z_1, ..., z_n assigned to it over frames
k_1, ..., k_n, the track score is the log-likelihood ratio:

```
L(T) = sum_{i=1}^{n} log[ p_D * N(z_i; H*x_hat_i, S_i) / lambda_FA ]
     + sum_{i=1}^{n-1} (k_{i+1} - k_i - 1) * log(1 - p_D)
```

where:
- p_D = detection probability
- N(z; mu, S) = Gaussian likelihood of measurement z given predicted mean mu
  and innovation covariance S
- H = observation matrix
- x_hat_i = predicted state at frame k_i
- S_i = H * P_predicted * H^T + R = innovation covariance
- lambda_FA = false alarm spatial density (clutter rate per unit area)
- The second sum accounts for missed detections in intermediate frames

**Hypothesis score:**
```
L(Omega) = sum_{T in Omega} L(T)
```

### 3.4 Hypothesis Generation via K-Best Assignments

At each frame, generating all possible assignments is combinatorial. The key
insight (Cox & Hingorani, 1996): use Murty's algorithm to find only the K-best
assignments.

**Murty's Algorithm (1968):**

Given an N x M cost matrix C and its optimal assignment sigma*, find the
K-best assignments in order of increasing cost.

```
Algorithm: Murty's K-Best Assignments
Input: Cost matrix C (N x M), K
Output: Assignments sigma_1*, ..., sigma_K* in increasing cost order

1. Solve the initial assignment: sigma_1* = Hungarian(C)
2. Initialize priority queue Q with (sigma_1*, C, constraints={})
3. For k = 2 to K:
   a. Pop the best solution (sigma*, C', constraints) from Q
   b. PARTITION sigma* into N subproblems:
      For i = 1 to N:
        - Create C_i from C' by:
          * Enforcing assignments 1..i-1 from sigma* (fix rows 1..i-1)
          * Excluding assignment i from sigma* (set C_i[i, sigma*(i)] = infinity)
        - Solve sigma_i* = Hungarian(C_i) subject to fixed rows
        - If feasible, add (sigma_i*, C_i, updated_constraints) to Q
   c. sigma_k* = best solution from Q
4. Return sigma_1*, ..., sigma_K*
```

**Complexity:** O(K * N^3) with optimizations (Miller, Stone, Cox 1997).
Unoptimized: O(K * N^4).

### 3.5 Pruning Strategies

The hypothesis tree grows exponentially without pruning. Three main strategies:

**N-scan pruning (recommended for online tracking):**
- At frame k, commit to assignments made at frame k-N
- Delete all hypothesis branches that disagree with the committed assignment
- Effectively limits tree depth to N
- N=3 is often sufficient (Cox & Hingorani found high accuracy at depth 3)

**K-best pruning:**
- At each frame, keep only the K best global hypotheses
- Discard all others
- K = 50-200 typical

**Track score pruning:**
- Delete any track whose score L(T) falls below a threshold
- Prevents accumulation of unlikely track hypotheses

**Ratio test pruning:**
- For each measurement, if the ratio of best-to-second-best assignment
  probability exceeds a threshold, commit immediately
- Reduces tree branching for unambiguous assignments

### 3.6 Full MHT Algorithm

```
Algorithm: Track-Oriented MHT
Input: Detections Z_1, ..., Z_T, parameters (K, N, p_D, lambda_FA)

For each frame k:
  1. PREDICTION: For all tracks in all hypotheses, predict to frame k
     x_hat_{k|k-1} = F * x_hat_{k-1|k-1}
     P_{k|k-1} = F * P_{k-1|k-1} * F^T + Q

  2. GATING: For each track T in each hypothesis, compute validation gate
     (z - H*x_hat)^T * S^{-1} * (z - H*x_hat) <= gamma
     Only consider measurements inside the gate.

  3. COST MATRIX: Build assignment cost matrix for each hypothesis:
     c_{ij} = -log[ p_D * N(z_j; H*x_hat_i, S_i) / lambda_FA ]
     Add rows for new tracks (cost = -log(lambda_new))
     Add columns for missed detections (cost = -log(1 - p_D))

  4. K-BEST ASSIGNMENTS: Use Murty's algorithm to find K best assignments
     for each parent hypothesis

  5. UPDATE: For each child hypothesis:
     - Update matched tracks with their assigned measurements (Kalman update)
     - Initiate new tracks for unassigned measurements
     - Coast unmatched tracks (no update, increment miss count)

  6. PRUNING:
     - Apply N-scan pruning (commit assignments older than N frames)
     - Delete hypotheses below score threshold
     - Merge similar hypotheses (same track-to-measurement mapping)

  7. OUTPUT: Report the best hypothesis's track assignments at frame k-N
```

### 3.7 Integration with UCMCTrack

**Approach: Replace the single Hungarian assignment with K-best MHT**

This is the most natural upgrade path because MHT directly extends the
existing per-frame assignment approach:

1. **Replace `linear_assignment(cost_matrix, thresh)` with MHT:**
   - Instead of finding ONE best assignment, find K=50 best assignments
   - Maintain hypothesis tree with depth N=3-5
   - Commit to the best hypothesis at frame k-N

2. **Cost matrix stays the same:** Mahalanobis + height + C-BIoU costs from
   the current UCMCTrack code can be used directly.

3. **Key change in `data_association()`:**
   ```python
   # Current: single assignment
   matched, unmatched_a, unmatched_b = linear_assignment(cost_matrix, thresh)

   # MHT: defer decision
   k_best = murty_k_best(cost_matrix, K=50)
   for each assignment in k_best:
       create child hypothesis with this assignment
   prune and commit at depth N
   ```

4. **Murty's algorithm implementation:**
   - Use `lap.lapjv` for each sub-assignment (it's already a dependency)
   - Python package `lapsolver` or custom implementation
   - Or: https://github.com/motrom/fastmurty (C implementation, fast)

**Key benefit for DanceTrack:** When two dancers cross, the single-frame
assignment might pick the wrong pairing. MHT with N=3-5 lookahead can
resolve the crossing by seeing that the "wrong" assignment leads to
implausible trajectories in subsequent frames.

**Expected improvement:** +1-3 HOTA. MHT with N=3 is known to resolve
most crossing ambiguities. The main gain would be in AssA (fewer ID switches).

**Estimated difficulty:** Medium. The core algorithm is well-understood and
can be implemented in ~300 lines of Python. The main engineering challenge
is managing hypothesis memory efficiently.

---

## 4. Joint Probabilistic Data Association (JPDA)

### 4.1 Overview

JPDA is a soft-assignment alternative to the hard assignment of Hungarian.
Instead of assigning each measurement to exactly one track, JPDA considers
ALL possible assignments, computes the probability of each, and updates
each track with a probability-weighted combination of all measurements.

**Key insight:** When dancers are close together, JPDA hedges by partially
associating both dancers' measurements to both tracks, weighted by likelihood.
This prevents catastrophic ID switches from a single wrong hard assignment.

### 4.2 Setup and Notation

At frame k, we have:
- T targets (tracks) with predicted states x_hat_{k|k-1}^t, t = 1,...,T
- M validated measurements z_1, ..., z_M (after gating)
- Plus a "dummy" measurement z_0 representing missed detection

### 4.3 Joint Association Events

A **joint association event** theta is a complete assignment of measurements
to targets satisfying:
- Each measurement originates from at most one target
- Each target generates at most one measurement

The set of all feasible joint events Theta is enumerated from the **validation
matrix** Omega, where Omega_{jt} = 1 if measurement j is in the gate of target t.

**Number of joint events:** Can be exponential -- up to O(M! / (M-T)!) in the
worst case.

### 4.4 Marginal Association Probabilities

The probability that measurement j is associated with target t:

```
beta_{jt} = P(theta_t = j | Z_k) = sum_{theta in Theta: theta_t = j} P(theta | Z_k)
```

where P(theta | Z_k) is the posterior probability of joint event theta:

```
P(theta | Z_k) = (1/c) * prod_{j: theta(j) != 0} [ p_D * N(z_j; z_hat_j^t, S_t) ]
                      * prod_{j: theta(j) = 0} [ lambda_FA ]
                      * prod_{t: not detected} [ (1 - p_D) ]
```

where:
- c is a normalization constant
- z_hat_j^t = H * x_hat_{k|k-1}^t is the predicted measurement for target t
- S_t = H * P_{k|k-1}^t * H^T + R is the innovation covariance
- lambda_FA is the false alarm density

The marginal beta_{0t} = probability that target t is not detected:
```
beta_{0t} = 1 - sum_{j=1}^{M} beta_{jt}
```

### 4.5 State Update (Combined Innovation)

The JPDA state update uses the **combined innovation** -- a probability-weighted
sum of individual innovations:

```
x_hat_{k|k}^t = x_hat_{k|k-1}^t + K_t * nu_hat_t
```

where the combined innovation is:
```
nu_hat_t = sum_{j=1}^{M} beta_{jt} * nu_j^t
         = sum_{j=1}^{M} beta_{jt} * (z_j - H * x_hat_{k|k-1}^t)
```

and K_t is the standard Kalman gain:
```
K_t = P_{k|k-1}^t * H^T * S_t^{-1}
```

### 4.6 Covariance Update (Spread of Innovations)

The JPDA covariance update has an extra term -- the **spread of innovations** --
that accounts for association uncertainty:

```
P_{k|k}^t = beta_{0t} * P_{k|k-1}^t + (1 - beta_{0t}) * P_KF^t + P_spread^t
```

where P_KF^t is the standard Kalman covariance update:
```
P_KF^t = P_{k|k-1}^t - K_t * S_t * K_t^T
```

and the spread of innovations term is:
```
P_spread^t = K_t * [ sum_{j=1}^{M} beta_{jt} * nu_j^t * (nu_j^t)^T
                    - nu_hat_t * nu_hat_t^T ] * K_t^T
```

This term inflates the covariance when there is high association ambiguity
(multiple measurements have similar probability), correctly capturing the
additional uncertainty from not knowing which measurement belongs to which track.

### 4.7 JPDA vs PDA

**PDA (single target):** Considers one target in clutter. Measurements are either
from the target or false alarms. No interaction between targets.

**JPDA (multi-target):** Considers all targets jointly. The constraint "each
measurement can come from at most one target" couples all targets. When target A
"claims" measurement j with high probability, it reduces the probability that
target B generated the same measurement.

**When JPDA matters:** Precisely when targets are close together (overlapping
gates) -- exactly the DanceTrack scenario. PDA applied independently to each
target would double-count shared measurements.

### 4.8 Computational Complexity and Approximations

**Exact JPDA:** Enumerating all joint events is #P-complete. For T targets and
M measurements, worst case is O(T! * M^T).

**Practical approximations:**

1. **Gating:** Reduce the validation matrix by only considering measurements
   within each target's gate. This dramatically reduces joint events.

2. **Clustering:** Partition targets into independent clusters based on gate
   overlap. Solve JPDA independently per cluster. Targets with non-overlapping
   gates form singleton clusters.

3. **Cheap JPDA:** Only consider the best-K joint events (using Murty's
   algorithm) instead of full enumeration. K=100-1000 is usually sufficient.

4. **JPDA*:** Approximate by running the assignment problem and then computing
   marginal probabilities from the K-best assignments.

5. **Loopy belief propagation:** Approximate marginals via message passing on
   the bipartite graph of targets and measurements.

### 4.9 Integration with UCMCTrack

**Approach: Replace hard Hungarian assignment with soft JPDA update**

This is a drop-in replacement for the data association in UCMCTrack:

1. **Compute cost matrix** as currently done (Mahalanobis + height + C-BIoU)

2. **Convert costs to likelihoods:**
   ```python
   # Current cost: Mahalanobis distance d^2
   # Likelihood: exp(-0.5 * d^2) / sqrt(det(2*pi*S))
   likelihood_matrix = np.exp(-0.5 * cost_matrix)
   ```

3. **Compute marginal association probabilities beta_{jt}:**
   - Use gating to form clusters of interacting targets
   - For each cluster, enumerate feasible joint events (or use K-best approx)
   - Compute beta_{jt} for all measurement-target pairs

4. **Update each track with combined innovation:**
   ```python
   for t in tracks:
       nu_combined = sum(beta[j,t] * (z[j] - H @ x_pred[t]) for j in measurements)
       x_updated[t] = x_pred[t] + K[t] @ nu_combined
       # Update covariance with spread of innovations
       P_spread = K[t] @ (sum(beta[j,t] * nu[j] @ nu[j].T) - nu_combined @ nu_combined.T) @ K[t].T
       P_updated[t] = beta[0,t]*P_pred[t] + (1-beta[0,t])*P_KF[t] + P_spread
   ```

5. **Track management:** A track is confirmed if sum(beta_{jt}) > threshold
   for enough consecutive frames.

**Key benefit for DanceTrack:** When two dancers cross, instead of committing
to one (possibly wrong) assignment, JPDA updates both tracks with both
measurements, weighted by likelihood. The tracks "spread" their uncertainty
during the crossing and reconverge after separation.

**Expected improvement:** +0.5-2.0 HOTA. The main gain is in reducing ID
switches during close interactions. However, JPDA can suffer from "track
coalescence" -- two nearby tracks merging toward the same state. This can be
mitigated with explicit anti-coalescence measures.

**Estimated difficulty:** Medium-Low. The core JPDA equations are ~100 lines
of Python. The main challenge is efficient enumeration of joint events. Using
the clustering + K-best approximation makes it tractable.

**Python libraries:**
- `stonesoup` has a full JPDA implementation (Apache 2.0 license)
- Can adapt UCMCTrack's Kalman filter to use combined innovation directly

---

## 5. Min-Cost Network Flow

### 5.1 Overview

Min-cost network flow (MCF) formulates MOT as a linear program on a flow
network, where each unit of flow from source to sink represents one trajectory.
The optimal flow gives the globally optimal set of trajectories.

**Foundational paper:** Zhang, Li, Nevatia. CVPR 2008.
**Fast solver:** Wang et al. *muSSP: Efficient Min-cost Flow Algorithm for MOT*. NeurIPS 2019.
**Code:** https://github.com/yu-lab-vt/muSSP

### 5.2 Graph Construction

Given detections d_1, ..., d_N across T frames, construct a flow network
G = (V, E) with capacities and costs:

**Nodes:**
- Source s and sink t
- For each detection d_i, create TWO nodes: pre-node u_i and post-node v_i
  (this pair enforces that each detection is used at most once)

**Edges and their (capacity, cost):**

1. **Detection edge (u_i, v_i):** capacity = 1, cost = c_det(i)
   - c_det(i) = -log(p_i / (1-p_i)) where p_i is detection confidence
   - Negative cost means "it's beneficial to include this detection"

2. **Entering edge (s, u_i):** capacity = 1, cost = c_en(i)
   - c_en(i) = -log(P_start(i)) = cost of starting a new trajectory at d_i

3. **Leaving edge (v_i, t):** capacity = 1, cost = c_ex(i)
   - c_ex(i) = -log(P_end(i)) = cost of ending a trajectory at d_i

4. **Transition/linking edge (v_i, u_j) where frame(j) > frame(i):**
   capacity = 1, cost = c_link(i,j)
   - c_link(i,j) = -log(P_link(i,j))
   - P_link based on motion model: e.g., Mahalanobis distance between
     Kalman prediction from d_i and actual position of d_j
   - Gating: only create edges where the motion model gives plausible links
   - Allow frame gaps (skip connections) for handling occlusions:
     c_link(i,j) += (frame(j) - frame(i) - 1) * c_miss

**Flow conservation at every node:**
```
For each u_i:  flow_in(s,u_i) + sum_j flow_in(v_j,u_i) = flow_out(u_i,v_i)
For each v_i:  flow_in(u_i,v_i) = sum_j flow_out(v_i,u_j) + flow_out(v_i,t)
```

### 5.3 LP Formulation

```
min  sum_{e in E} c_e * f_e

subject to:
  Flow conservation at every node (except s, t)
  0 <= f_e <= cap_e  for all edges e
```

Since all capacities are 1 and the constraint matrix is totally unimodular
(it's a network flow matrix), the LP relaxation always has an integer optimum.
This means MCF gives the **globally optimal integer solution** in polynomial time.

### 5.4 Successive Shortest Path (SSP) Algorithm

The standard algorithm for MCF in MOT:

```
Algorithm: Successive Shortest Path for MOT
Input: Flow network G = (V, E) with costs and capacities

1. Initialize: f_e = 0 for all edges
2. Construct residual graph G_r:
   - For each edge (i,j) with capacity c and cost w:
     Forward edge (i,j): residual capacity = c - f_{ij}, cost = w
     Backward edge (j,i): residual capacity = f_{ij}, cost = -w
3. Repeat:
   a. Find shortest path P from s to t in G_r (using Bellman-Ford/SPFA
      due to possible negative costs from backward edges)
   b. If cost(P) >= 0: STOP (adding more paths increases total cost)
   c. Augment: push 1 unit of flow along P
      - For each edge on P: decrease forward residual capacity by 1,
        increase backward residual capacity by 1
   d. Each augmented path = one trajectory
4. Extract trajectories by tracing flow from s to t
```

**Stopping criterion:** SSP naturally stops when the shortest path cost
is non-negative, meaning adding another trajectory would increase total cost.
This automatically determines the number of trajectories.

### 5.5 muSSP Optimization

The muSSP algorithm (NeurIPS 2019) exploits the special structure of MOT
flow graphs:
- The graph is a DAG (no cycles)
- Edges are sparse (gating removes most edges)
- Shortest paths can be computed in O(V+E) on a DAG (topological sort)

muSSP avoids recomputing the full shortest path tree after each augmentation.
Instead, it maintains and updates shortest path labels incrementally.

**Speedup:** 5x to 337x faster than standard SSP, and 109x to 4089x faster
than generic LP solvers on MOT problems.

### 5.6 Complexity

- Standard SSP: O(F * (V + E)) where F = number of trajectories
  (each shortest path on DAG takes O(V+E))
- muSSP: amortized much better due to incremental updates
- Practical: seconds to minutes for MOT sequences (offline)

### 5.7 Integration with UCMCTrack

**Approach: Global post-processing re-optimization**

UCMCTrack already has `batch_association.py` which implements a simplified
version of this. The full MCF approach would be:

1. Run UCMCTrack online to get detections with Kalman filter states
2. Build the MCF graph for the full sequence (or sliding windows):
   - Detection costs: based on detection confidence
   - Linking costs: Mahalanobis distance (already computed by UCMCTrack)
   - Allow skip-frame edges with temporal decay penalty
3. Solve using muSSP (C++ implementation, very fast)
4. Replace online assignments with MCF-optimal assignments

**Cost design (critical for good results):**
```python
# Detection cost: encourage high-confidence detections
c_det = -log(conf / (1 - conf))

# Linking cost: Mahalanobis distance based
# d_M^2 = (z - H*x_pred)^T * S^{-1} * (z - H*x_pred)
c_link = 0.5 * d_M_squared - log(p_D)  # negative log-likelihood

# Entry/exit cost: learned or fixed
c_en = c_ex = -log(1 / (T * num_avg_tracks))  # uninformative prior

# Frame gap penalty
c_skip = delta_frames * log(1 - p_D)  # cost of missed detections
```

**Key benefit for DanceTrack:** Global optimization considers the ENTIRE
sequence at once, so it can resolve ID switches that are locally ambiguous
but globally clear. A crossing that looks ambiguous in one frame may have
only one consistent global solution.

**Expected improvement:** +1-3 HOTA over online-only. This is one of the
most promising approaches because it provably finds the global optimum
(for the given costs), and the existing `batch_association.py` code provides
a starting point.

**Estimated difficulty:** Medium-Low for the basic version (use scipy or
networkx for small problems). Low-Medium for muSSP integration (requires
C++ compilation). The existing `batch_association.py` is already partially
doing this.

---

## 6. Spectral Methods for Association

### 6.1 Overview

Spectral methods use the eigenstructure of an affinity matrix to cluster
tracklets into identity groups. The key idea: similar tracklets (same identity)
should be connected by high-affinity edges, and the graph's spectral properties
reveal the natural clustering.

### 6.2 Graph Construction for Tracklet Grouping

Given N tracklets T_1, ..., T_N (output of an online tracker), construct:

**Affinity matrix W (N x N):**
```
W_{ij} = exp(-d(T_i, T_j)^2 / (2 * sigma^2))
```
where d(T_i, T_j) is a distance between tracklets:
- Motion consistency: extrapolate T_i forward, extrapolate T_j backward,
  measure how well they meet (Mahalanobis distance at the gap)
- Size consistency: height/width ratio similarity
- Temporal compatibility: tracklets must not overlap in time for same identity
  (set W_{ij} = 0 if overlapping)

**Degree matrix D:**
```
D_{ii} = sum_j W_{ij}
```

### 6.3 Graph Laplacians

**Unnormalized Laplacian:**
```
L = D - W
```

**Normalized Laplacian (Shi-Malik / Normalized Cuts):**
```
L_sym = D^{-1/2} * L * D^{-1/2} = I - D^{-1/2} * W * D^{-1/2}
```

**Random walk Laplacian:**
```
L_rw = D^{-1} * L = I - D^{-1} * W
```

### 6.4 Normalized Cuts Algorithm (Shi & Malik, 2000)

The normalized cut of a graph partition (A, B) is:
```
Ncut(A, B) = cut(A,B)/assoc(A,V) + cut(A,B)/assoc(B,V)
```
where cut(A,B) = sum of edge weights between A and B, and
assoc(A,V) = sum of all edge weights from A.

Minimizing Ncut is NP-hard, but the spectral relaxation gives a good
approximate solution:

```
Algorithm: Normalized Spectral Clustering (Ng, Jordan, Weiss 2001)
Input: Affinity matrix W (N x N), number of clusters K

1. Compute D^{-1/2} * W * D^{-1/2}
2. Find the K largest eigenvectors u_1, ..., u_K
3. Form matrix U = [u_1, ..., u_K] (N x K)
4. Normalize each row of U to unit length: Y_{ij} = U_{ij} / ||U_i||
5. Cluster the rows of Y using K-means with K clusters
6. Assign tracklet i to cluster alpha if row i is in cluster alpha
```

### 6.5 Application to MOT Tracklet Grouping

For tracklet stitching in MOT:

1. **K is unknown:** The number of identities is not known a priori. Use the
   eigengap heuristic: choose K where the gap between eigenvalues
   lambda_K and lambda_{K+1} is largest.

2. **Temporal constraint:** Two tracklets with overlapping time spans cannot
   be the same identity. Enforce W_{ij} = 0 for overlapping pairs.

3. **Multi-way spectral clustering:** For K identities, the first K
   eigenvectors of the normalized Laplacian naturally separate the K groups.

### 6.6 Complexity

- Eigenvector computation: O(N^2 * K) using iterative methods (Lanczos)
- K-means: O(N * K * iterations)
- Total: O(N^2 * K) where N = number of tracklets
- For DanceTrack: N is typically small (tens to low hundreds of tracklets
  per sequence), so this is very fast.

### 6.7 Integration with UCMCTrack

**Approach: Post-processing tracklet stitching via spectral clustering**

1. Run UCMCTrack online to get initial tracklets (including fragments)
2. Build affinity matrix between all tracklet pairs:
   ```python
   W[i,j] = exp(-mahalanobis_gap_distance(T_i, T_j)^2 / (2*sigma^2))
   W[i,j] = 0 if T_i and T_j overlap in time
   ```
3. Run spectral clustering with eigengap-determined K
4. Merge tracklets in the same cluster: assign them the same track ID

**Affinity features (motion-only):**
- Kalman-predicted position at gap midpoint vs. actual position
- Velocity vector consistency (cosine similarity)
- Height trajectory consistency (extrapolated height match)
- Temporal proximity (closer tracklets get higher affinity, decaying with gap)

**Key benefit for DanceTrack:** Spectral clustering naturally handles
transitive relationships: if tracklet A is similar to B, and B is similar to C,
spectral clustering will group all three even if A and C are not directly similar.
This is valuable for stitching fragments across long occlusions.

**Expected improvement:** +0.3-1.0 HOTA, primarily from improved fragment
stitching (higher IDF1 and AssA). The improvement is modest because the
existing `merge_fragments` in `global_opt.py` already does some of this.

**Estimated difficulty:** Low. Can be implemented in ~50 lines using
`sklearn.cluster.SpectralClustering`. The main work is designing good
affinity features.

---

## 7. Multi-Dimensional Assignment

### 7.1 Overview

The standard Hungarian algorithm solves a 2D assignment: detections at frame k
to tracks. Multi-dimensional (S-dimensional) assignment extends this to
S consecutive frames simultaneously, finding the optimal assignment of
detections across all S frames at once.

**Key reference:** Poore & Robertson, SIAM J. Optimization 1993.

### 7.2 Problem Formulation

**2D assignment (Hungarian):** Frame k detections to tracks.
```
min sum_{i,j} c_{ij} * x_{ij}
s.t. sum_j x_{ij} = 1  for all i (each track gets one detection)
     sum_i x_{ij} <= 1  for all j (each detection used at most once)
     x_{ij} in {0,1}
```
Solvable in O(n^3) -- this is what UCMCTrack uses now.

**S-dimensional assignment:** Frames k, k+1, ..., k+S-1 simultaneously.

Variables: x_{i1,i2,...,iS} in {0,1} where i_s indexes detections at frame k+s-1
(including a "dummy" detection for missed detection).

```
min sum_{i1,...,iS} c_{i1,...,iS} * x_{i1,...,iS}

s.t. For each frame s and detection index j:
     sum_{i1,...,i_{s-1},i_{s+1},...,iS} x_{i1,...,j,...,iS} <= 1
     (each detection used at most once)

     x_{i1,...,iS} in {0,1}
```

The cost c_{i1,...,iS} represents the total cost of a track passing through
detections i_1 (frame k), i_2 (frame k+1), ..., i_S (frame k+S-1).

### 7.3 NP-Hardness

- 2D assignment: polynomial (O(n^3))
- 3D assignment and higher: NP-hard
- The S-dimensional assignment problem is NP-hard for S >= 3

### 7.4 Lagrangian Relaxation

The standard approach (Poore & Robertson 1993) relaxes the S-D problem to
a 2D assignment:

1. **Relax** all constraints except those for two chosen frames (say frames 1 and 2)
2. Move the relaxed constraints into the objective with Lagrange multipliers:
   ```
   L(lambda) = min sum c'_{i1,i2} * x_{i1,i2}  (2D assignment in frames 1,2)
   where c'_{i1,i2} = min_{i3,...,iS} [c_{i1,...,iS} - sum_{s=3}^{S} lambda_s(i_s)]
   ```
3. The 2D relaxation gives a lower bound
4. **Update multipliers** via subgradient ascent or bundle methods:
   ```
   lambda^{k+1} = lambda^k + alpha_k * g^k
   ```
   where g^k is the subgradient (violation of the relaxed constraints)
5. **Extract feasible solution** from the 2D assignment solution + greedy
   completion for the other frames

**Iterative procedure:**
```
Algorithm: Lagrangian Relaxation for S-D Assignment
Input: Cost tensor C, frames 1..S

1. Initialize lambda = 0
2. Repeat until convergence:
   a. Solve 2D assignment with modified costs (frames 1,2)
   b. Compute subgradient g (constraint violations in frames 3..S)
   c. Update: lambda <- lambda + step_size * g
   d. Adjust step_size (e.g., halve every K iterations)
3. Take best feasible solution found during iterations
```

### 7.5 Practical S Values

- S = 2: standard Hungarian (what UCMCTrack uses)
- S = 3: considers 3 consecutive frames jointly. NP-hard but tractable
  for moderate N via Lagrangian relaxation. Resolves most single-frame
  crossing ambiguities.
- S = 4-5: very expensive, rarely used in practice
- S = T (all frames): equivalent to the global assignment problem (MCF is better)

### 7.6 Complexity

- 2D: O(n^3) (Hungarian)
- 3D Lagrangian relaxation: O(iterations * n^3) per window, where
  iterations is typically 50-200
- Memory: O(n^S) for the full cost tensor (prohibitive for large S)
- Practical: use gating to sparsify the cost tensor dramatically

### 7.7 Integration with UCMCTrack

**Approach: Sliding-window 3D assignment**

Replace the frame-by-frame Hungarian with a 3-frame sliding window:

1. At frame k, consider detections from frames k-1, k, k+1
2. Build the 3D cost tensor:
   ```python
   # For each triple (d_{k-1}, d_k, d_{k+1}) belonging to same track:
   c[i,j,l] = mahalanobis(d_i -> d_j) + mahalanobis(d_j -> d_l)
             + smoothness_penalty(d_i, d_j, d_l)
   ```
   where the smoothness penalty penalizes trajectory curvature:
   ```
   smoothness = ||v_{ij} - v_{jl}||^2  (velocity change)
   ```
3. Solve via Lagrangian relaxation (relax frame k+1 constraints)
4. Commit assignment at frame k-1, slide window to frame k+1

**Key benefit for DanceTrack:** The 3-frame window naturally resolves
single-frame crossing ambiguities because it sees the trajectory before
and after the crossing. The smoothness penalty directly encodes the
prior that dancers move smoothly.

**Expected improvement:** +0.5-1.5 HOTA. Similar to MHT with N=2 lookahead
but with a different (optimization-based vs. hypothesis-based) formulation.

**Estimated difficulty:** Medium. The Lagrangian relaxation requires careful
implementation of subgradient updates. MATLAB has `assignsd` in the Sensor
Fusion toolbox; a Python implementation would need to be written.

---

## 8. Recent SOTA on DanceTrack (2024-2025)

### 8.1 Current Leaderboard Context

DanceTrack remains one of the most challenging MOT benchmarks due to its
emphasis on uniform appearance and diverse motion. The official benchmark
migrated to CodaBench in March 2026.

### 8.2 Motion-Only / Motion-Heavy SOTA Results

| Method | Year | HOTA | AssA | IDF1 | Motion-Only? | Notes |
|--------|------|------|------|------|--------------|-------|
| MeMoSORT | 2025 | 67.9 | 54.3 | 68.0 | No (uses Mo-IoU + MeKF) | Memory-augmented KF |
| TrackTrack | 2025 | 66.5 | -- | -- | No | CVPR 2025, track-centric |
| SUSHI | 2023 | 63.3 | 50.1 | 63.4 | No (uses ReID) | Hierarchical GNN |
| FineTrack | 2024 | 63.6 | -- | 79.0 | Hybrid | Fine-grained features |
| LUKF-Track (M+A) | 2025 | ~63 | -- | -- | No | Lie group UKF |
| UCMCTrack (ours) | 2024 | 62.4 | -- | -- | Yes (motion-only) | Current baseline |
| LUKF-Track (M) | 2025 | 49.8 | -- | 56.1 | Yes (motion-only) | Lie group UKF, motion-only |

**Key observations:**
1. The absolute best results on DanceTrack all use some form of appearance/ReID
2. Motion-only tracking peaks around 62-64 HOTA on DanceTrack test
3. UCMCTrack's 62.4 is competitive with or exceeds many appearance-based methods
4. The gap between motion-only and appearance-based is 5-6 HOTA points

### 8.3 MeMoSORT: Current SOTA (HOTA 67.9)

MeMoSORT (2025) introduces two innovations:

**Memory-assisted Kalman Filter (MeKF):**
- Uses a memory-augmented neural network to learn corrections to the Kalman
  filter prediction
- The memory stores recent motion patterns and retrieves relevant corrections
- Addresses the fundamental mismatch between linear KF assumptions and
  the complex motion in DanceTrack (dancing, spinning, sudden direction changes)

**Motion-adaptive IoU (Mo-IoU):**
- Dynamically adjusts the IoU matching threshold based on estimated motion magnitude
- High motion = larger expansion buffer (similar to C-BIoU in UCMCTrack)
- Incorporates height similarity to reduce detection noise influence
- Lightweight: no neural network needed for Mo-IoU, just adaptive heuristics

**Key insight:** MeMoSORT achieves its gains primarily through a BETTER MOTION MODEL
(MeKF), not through appearance features. This suggests that for DanceTrack,
improving the motion prediction quality may be more valuable than adding
more sophisticated association algorithms.

### 8.4 TrackTrack (CVPR 2025)

"Focusing on Tracks for Online Multi-Object Tracking" (Shim et al., CVPR 2025)
achieved 66.5 HOTA. It focuses on track-centric processing where the tracker
reasons about track quality and consistency rather than just frame-level
assignment.

### 8.5 Emerging Paradigms

**1. Learned motion models (KalmanNet, MeKF, SIKNet):**
The most promising direction for motion-only tracking. Instead of assuming
linear constant-velocity, learn the motion model from data.
- KalmanNet: learns Kalman gain from data
- MeKF (MeMoSORT): memory-augmented correction to KF prediction
- SIKNet: learned innovation/Kalman filter

**2. Transformer-based association (MOTR, MOTRv2, MATTrack):**
End-to-end transformer trackers that jointly detect and track. These use
attention mechanisms for implicit data association.

**3. Confidence-aware tracking (Sentinel):**
Uses uncertainty estimates to modulate association thresholds dynamically.
When the tracker is uncertain, it becomes more conservative about association.

### 8.6 Implications for UCMCTrack

**Highest-priority improvements (based on 2024-2025 SOTA analysis):**

1. **Better motion model** (MeKF-style): This is the single most impactful
   change. A learned correction to the Kalman filter prediction would
   directly improve the Mahalanobis distance cost and reduce ID switches.
   Expected: +2-4 HOTA.

2. **Global optimization post-processing** (MCF or LDP): Re-optimize
   assignments offline to fix errors the online tracker made.
   Expected: +1-3 HOTA.

3. **Multi-hypothesis tracking** (MHT with N=3): Defer ambiguous assignments
   by 3 frames to resolve crossings. Expected: +1-3 HOTA.

4. **JPDA for close interactions**: Use soft association when dancers are
   close, hard assignment when they're far apart. Expected: +0.5-2 HOTA.

---

## 9. Method Comparison and Recommendation

### 9.1 Comparison Table

| Method | Online? | Optimal? | Complexity | DanceTrack Benefit | Impl. Effort |
|--------|---------|----------|------------|-------------------|-------------|
| Hungarian (current) | Yes | Per-frame | O(n^3) | Baseline | -- |
| MHT (N=3) | Yes (delayed) | K-best | O(K*n^3/frame) | High (crossings) | Medium |
| JPDA | Yes | Soft-optimal | O(exp) / O(K*n^3) | High (close targets) | Medium-Low |
| MCF (muSSP) | No (offline) | Global | O(F*(V+E)) | Very High | Medium-Low |
| LDP | No (offline) | Global+long-range | NP-hard (LP relax) | Very High | High |
| Spectral | No (offline) | Approx | O(N^2*K) | Moderate | Low |
| S-D Assignment | Semi-online | Lagrangian | O(iter*n^3/window) | Moderate | Medium |
| SUSHI (motion) | No (offline) | Learned | O(L*N*K*MPN) | High | Medium |

### 9.2 Recommended Implementation Order

**Phase 1 (quick wins, +1-2 HOTA):**
1. JPDA with clustering approximation -- drop-in replacement for Hungarian
   in `data_association()`, handles close dancer interactions
2. MCF post-processing -- extend existing `batch_association.py` to use
   proper network flow formulation with muSSP

**Phase 2 (medium effort, +1-3 HOTA):**
3. MHT with N=3 and Murty's K=50 -- replace single assignment with deferred
   multi-hypothesis, most natural extension of current code
4. Spectral tracklet stitching -- improve `merge_fragments` with spectral
   clustering for better long-range identity preservation

**Phase 3 (high effort, potentially +2-4 HOTA):**
5. Learned motion model (MeKF-style) -- most impactful single change based
   on MeMoSORT results, but requires training infrastructure
6. LDP for global re-optimization -- highest theoretical potential but
   requires C++ integration and careful cost design

### 9.3 Hybrid Strategy

The most promising approach combines multiple methods:

```
Frame-level: JPDA (soft assignment for close targets)
      |
      v
Window-level: MHT with N=3 (resolve crossings by lookahead)
      |
      v
Sequence-level: MCF post-processing (globally re-optimize)
      |
      v
Fragment-level: Spectral clustering (stitch remaining fragments)
```

Each level handles a different type of association error:
- JPDA: prevents hard mis-assignments during close interactions
- MHT: resolves crossing ambiguities with short lookahead
- MCF: fixes globally inconsistent trajectories
- Spectral: merges fragments separated by long occlusions

---

## 10. Implementation Reference

### 10.1 Key Files in UCMCTrack

- `tracker/ucmc.py`: Main tracker with `data_association()`, `linear_assignment()`
  -- this is where JPDA or MHT would be integrated
- `tracker/kalman.py`: Kalman filter -- JPDA modifies the update step here
- `tracker/batch_association.py`: Existing MCF-like post-processing
- `tracker/global_opt.py`: Fragment merging post-processing

### 10.2 Python Libraries

- `lap`: Jonker-Volgenant (already used) -- foundation for Murty's
- `scipy.optimize.linear_sum_assignment`: Alternative Hungarian
- `networkx`: Network flow (min_cost_flow) for prototyping MCF
- `sklearn.cluster.SpectralClustering`: Spectral methods
- `stonesoup`: Full JPDA, PDA, MHT implementations (research quality)
- `fastmurty`: https://github.com/motrom/fastmurty (C, fast Murty's)
- `muSSP`: https://github.com/yu-lab-vt/muSSP (C++, fast MCF for MOT)

### 10.3 Cost Function Reference

All methods ultimately need a pairwise cost between detections/tracklets.
UCMCTrack's current cost is:

```python
cost = mahalanobis_distance(det, track)  # from track.distance()
     + height_penalty(det, track)         # 32 * (h_ratio)^2
     + iou_penalty(det, track)            # 10.0 if IoU < 0.01
```

For MCF/LDP, convert to log-likelihood:
```python
log_likelihood = -0.5 * mahalanobis_sq - 0.5 * log(det(2*pi*S))
```

For JPDA, convert to Gaussian likelihood:
```python
likelihood = exp(-0.5 * mahalanobis_sq) / sqrt(det(2*pi*S))
```

---

## Sources

- [Lifted Disjoint Paths (ICML 2020)](http://proceedings.mlr.press/v119/hornakova20a.html)
- [LifT_Solver GitHub](https://github.com/AndreaHor/LifT_Solver)
- [Hornakova PhD Thesis](https://publikationen.sulb.uni-saarland.de/bitstream/20.500.11880/33680/1/thesis-Hornakova.pdf)
- [SUSHI (CVPR 2023)](https://arxiv.org/abs/2212.03038)
- [SUSHI GitHub](https://github.com/dvl-tum/SUSHI)
- [MHT Revisited (ICCV 2015)](https://web.engr.oregonstate.edu/~lif/MHT_ICCV15.pdf)
- [Cox & Hingorani Efficient MHT](https://www.cse.psu.edu/~rtc12/CSE598G/papers/CoxHingoraniMHT.pdf)
- [JPDA with Unknown Detection Probability](https://pmc.ncbi.nlm.nih.gov/articles/PMC5795933/)
- [JPDA Revisited (ICCV 2015)](https://openaccess.thecvf.com/content_iccv_2015/papers/Rezatofighi_Joint_Probabilistic_Data_ICCV_2015_paper.pdf)
- [Stone Soup JPDA Tutorial](https://stonesoup.readthedocs.io/en/latest/auto_tutorials/08_JPDATutorial.html)
- [muSSP: Efficient MCF for MOT (NeurIPS 2019)](https://proceedings.neurips.cc/paper/2019/file/b1d10e7bafa4421218a51b1e1f1b0ba2-Paper.pdf)
- [muSSP GitHub](https://github.com/yu-lab-vt/muSSP)
- [Zhang, Li, Nevatia Network Flow MOT](https://researchgate.net/publication/221362586_Global_data_association_for_multi-object_tracking_using_network_flows)
- [Successive Shortest Path Algorithm](https://cp-algorithms.com/graph/min_cost_flow.html)
- [Spectral Clustering Tutorial (von Luxburg)](https://arxiv.org/pdf/0711.0189)
- [Poore Lagrangian Relaxation for MDA (SIAM 1993)](https://epubs.siam.org/doi/10.1137/0803027)
- [MATLAB assignsd](https://www.mathworks.com/help/fusion/ref/assignsd.html)
- [MeMoSORT](https://arxiv.org/abs/2508.09796)
- [LUKF-Track](https://pmc.ncbi.nlm.nih.gov/articles/PMC12840057/)
- [TrackTrack (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf)
- [DanceTrack Benchmark](https://dancetrack.github.io/)
- [Murty's Algorithm (fastmurty)](https://github.com/motrom/fastmurty)
- [Ng, Jordan, Weiss Spectral Clustering](https://ai.stanford.edu/~ang/papers/nips01-spectral.pdf)
