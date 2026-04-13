# Alternative Tracking Algorithms for DanceTrack

A comprehensive survey of advanced motion models, association methods, trajectory
prediction techniques, and state-of-the-art approaches relevant to improving
motion-only multi-object tracking on DanceTrack. Written in the context of
UCMCTrack research where our current best HOTA = 62.4 (motion-only, no ReID).

**Key references:**
- Bar-Shalom, Li, Kirubarajan. *Estimation with Applications to Tracking and Navigation*. Wiley, 2001.
- Hornakova et al. *Lifted Disjoint Paths with Application in MOT*. ICML 2020.
- Cetintas et al. *Unifying Short and Long-Term Tracking with Graph Hierarchies (SUSHI)*. CVPR 2023.
- Lv et al. *DiffMOT: Diffusion-based MOT with Non-linear Prediction*. CVPR 2024.
- Qin et al. *MotionTrack: Learning Motion Predictor for MOT*. Neural Networks 2024.
- Alahi et al. *Social LSTM*. CVPR 2016.
- Salzmann et al. *Trajectron++*. ECCV 2020.
- Chen et al. *Neural ODE*. NeurIPS 2018.

---

## 1. Advanced Motion Models (for Non-Linear Dance Motion)

The standard Kalman filter in UCMCTrack assumes constant-velocity linear dynamics.
Dance motion is highly non-linear (spins, jumps, direction reversals, group
formations). This section surveys models that can capture such dynamics.

---

### 1.1 Interacting Multiple Model (IMM) Filter

**Core idea:** Run multiple Kalman filters in parallel, each with a different
motion model, and combine their outputs via model-probability-weighted mixing.

#### Mathematical Formulation

Given r motion models M_1, ..., M_r, the IMM operates in a cycle of four steps:

**Step 1: Mixing Probabilities**

The mixing probability (probability of transitioning from model i to model j) is:

```
mu_{i|j}(k-1) = p_{ij} * mu_i(k-1) / c_bar_j
```

where:
- p_{ij} = Markov transition probability from model i to model j
- mu_i(k-1) = probability of model i at time k-1
- c_bar_j = sum_i p_{ij} * mu_i(k-1) (normalization constant)

**Step 2: State Mixing (Interaction)**

For each model j, compute the mixed initial condition:

```
x_hat_0j(k-1) = sum_i x_hat_i(k-1) * mu_{i|j}(k-1)

P_0j(k-1) = sum_i mu_{i|j}(k-1) * [P_i(k-1) + (x_hat_i(k-1) - x_hat_0j(k-1)) * (x_hat_i(k-1) - x_hat_0j(k-1))^T]
```

**Step 3: Model-Conditioned Filtering**

Run each Kalman filter j with its own dynamics F_j, Q_j using the mixed
initial state (x_hat_0j, P_0j):

```
KF_j: predict with F_j, update with measurement z(k)
-> yields x_hat_j(k), P_j(k), and likelihood Lambda_j(k)
```

**Step 4: Model Probability Update**

```
mu_j(k) = Lambda_j(k) * c_bar_j / sum_l Lambda_l(k) * c_bar_l
```

**Combined estimate:**

```
x_hat(k) = sum_j mu_j(k) * x_hat_j(k)

P(k) = sum_j mu_j(k) * [P_j(k) + (x_hat_j(k) - x_hat(k)) * (x_hat_j(k) - x_hat(k))^T]
```

#### Recommended Model Set for Dance

| Model | State Vector | Dynamics | Good For |
|-------|-------------|----------|----------|
| Constant Velocity (CV) | [x, vx, y, vy] | Linear, F_cv | Walking, gliding |
| Constant Acceleration (CA) | [x, vx, ax, y, vy, ay] | Linear, F_ca | Speeding up/slowing |
| Coordinated Turn (CT) | [x, vx, y, vy, omega] | Non-linear (EKF) | Spins, circular motion |
| Nearly-Constant Jerk | [x, vx, ax, jx, ...] | Linear, F_jerk | Sudden direction changes |

The Coordinated Turn model is particularly relevant for dance. Its dynamics:

```
x(k+1) = x(k) + sin(omega*dt)/omega * vx(k) + (1-cos(omega*dt))/omega * vy(k)
y(k+1) = y(k) - (1-cos(omega*dt))/omega * vx(k) + sin(omega*dt)/omega * vy(k)
vx(k+1) = cos(omega*dt) * vx(k) + sin(omega*dt) * vy(k)
vy(k+1) = -sin(omega*dt) * vx(k) + cos(omega*dt) * vy(k)
omega(k+1) = omega(k)
```

This requires an EKF or UKF since it is non-linear in omega.

#### Transition Matrix Design

For dance, a reasonable Markov transition matrix with 3 models (CV, CA, CT):

```
     CV    CA    CT
CV [ 0.80  0.10  0.10 ]
CA [ 0.15  0.70  0.15 ]
CT [ 0.10  0.15  0.75 ]
```

The relatively high off-diagonal values reflect frequent mode switches in dance.

#### Complexity

- Time: O(r * n^3) per track per frame (r filters, each O(n^3) for n-dim state)
- Space: O(r * n^2) per track (r covariance matrices)
- For r=3, n=6: roughly 3x the cost of a single Kalman filter
- Very practical for real-time tracking

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Handles mode switching naturally | Must pre-define the model set |
| Well-studied, stable, real-time | CT model needs EKF/UKF (non-linear) |
| No training data required | Cannot represent truly arbitrary motion |
| Smooth transitions between models | Transition matrix must be tuned |
| IMM-MOT (2025) shows SOTA 3D results | More parameters to tune than single KF |

#### Implementation Difficulty: LOW-MEDIUM

- IMM is well-supported in MATLAB (trackingIMM), and Python implementations
  exist (FilterPy, Stone Soup)
- Can reuse existing UCMCTrack Kalman infrastructure
- Main work: implement CT model EKF + mixing logic
- Estimated effort: 2-3 days for a working prototype

#### Recent Work: IMM-MOT (2025)

IMM-MOT (arxiv 2502.09672) applies IMM to 3D MOT on nuScenes, using CV, CA,
CTRV, and CTRA models. It demonstrates that IMM significantly outperforms
single-model trackers for maneuvering objects. The architecture is directly
applicable to 2D dance tracking.

---

### 1.2 Gaussian Process (GP) Motion Prediction

**Core idea:** Model the trajectory as a sample from a Gaussian Process, enabling
non-parametric, kernel-based trajectory forecasting that naturally handles
uncertainty and non-linear dynamics.

#### Mathematical Formulation

A Gaussian Process defines a distribution over functions:

```
f(t) ~ GP(m(t), k(t, t'))
```

where m(t) is the mean function and k(t, t') is the covariance kernel.

Given observed trajectory positions y_1:T at times t_1:T, predict position at
future time t*:

```
p(f(t*) | y_1:T) = N(mu*, sigma*^2)

mu* = k(t*, t_1:T) * [K + sigma_n^2 * I]^{-1} * y_1:T
sigma*^2 = k(t*, t*) - k(t*, t_1:T) * [K + sigma_n^2 * I]^{-1} * k(t_1:T, t*)
```

where K is the kernel matrix [k(t_i, t_j)] and sigma_n^2 is observation noise.

#### Kernel Choice for Dance

| Kernel | Formula | Properties |
|--------|---------|------------|
| RBF (Squared Exponential) | k(t,t') = sigma_f^2 * exp(-\|t-t'\|^2 / (2*l^2)) | Very smooth, good for slow motion |
| Matern 3/2 | k(t,t') = sigma_f^2 * (1 + sqrt(3)*d/l) * exp(-sqrt(3)*d/l) | Once-differentiable, allows sharper turns |
| Periodic | k(t,t') = sigma_f^2 * exp(-2*sin^2(pi*\|t-t'\|/p) / l^2) | Captures repetitive dance patterns |
| RBF + Periodic (composite) | k_rbf + k_periodic | Best of both: smooth + cyclic |

The Periodic kernel is particularly promising for dance since many dance
movements are rhythmic and periodic (e.g., repeated steps, swaying).

#### Online GP with Sliding Window

For real-time tracking, use a sliding window of W recent observations:

```
At each frame k:
  1. Maintain window of W most recent (t_i, y_i) pairs
  2. Compute K_W (W x W kernel matrix)
  3. Predict mu*, sigma* at t_{k+1}
  4. Use (mu*, sigma*) as predicted position for association
```

#### Complexity

- Naive GP: O(W^3) for W observations (kernel matrix inversion)
- With W=20 (about 1 second at 20fps): negligible cost
- Sparse GP approximations: O(W * m^2) with m inducing points
- Memory: O(W^2) per track

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Non-parametric: no motion model assumed | O(W^3) scales poorly for long histories |
| Natural uncertainty quantification | Kernel/hyperparameters need tuning |
| Periodic kernel captures dance rhythm | Less interpretable than physics-based |
| Adapts to any smooth trajectory shape | No explicit velocity/acceleration state |
| Can extrapolate periodic patterns | May oversmooth sudden stops |

#### Implementation Difficulty: MEDIUM

- GPyTorch / scikit-learn provide GP implementations
- Main challenge: integrating GP predictions into the association cost matrix
  (replacing or augmenting Mahalanobis distance)
- Kernel hyperparameter optimization adds complexity
- Estimated effort: 3-5 days

---

### 1.3 Neural ODE Trajectory Prediction

**Core idea:** Parameterize the continuous-time dynamics dx/dt = f_theta(x, t) with
a neural network, then solve the ODE to predict future trajectories. Unlike
RNNs, this gives a continuous trajectory and handles irregular time steps.

#### Mathematical Formulation

**State dynamics:**

```
dx/dt = f_theta(x(t), t)
```

where f_theta is a neural network (typically a small MLP) and x(t) includes
position and velocity in the ground plane.

**Forward pass (trajectory prediction):**

Given initial state x(t_0), solve the ODE to get x(t_0 + delta):

```
x(t_0 + delta) = x(t_0) + integral_{t_0}^{t_0+delta} f_theta(x(t), t) dt
```

Solved numerically using adaptive ODE solvers (Dormand-Prince / RK45).

**Training:** Backpropagation through the ODE solver via the adjoint method:

```
dL/dx(t_0) = -integral_{t_1}^{t_0} a(t)^T * (df_theta/dx) dt
```

where a(t) = dL/dx(t) is the adjoint state. This is memory-efficient as it
does not store intermediate activations.

**Latent ODE variant (for tracking):**

```
Encoder: z_0 = g_phi(observations)       # encode trajectory history
Dynamics: dz/dt = f_theta(z(t), t)        # evolve latent state
Decoder: x_hat(t) = h_psi(z(t))           # decode to bbox coordinates
```

#### Architecture for Dance Tracking

```
Input: Last T bbox centers [(x_1,y_1), ..., (x_T,y_T)] + widths/heights
Encoder: GRU running backward over inputs -> z_0 (latent initial state, dim=32)
ODE: MLP (32->64->64->32) defining dz/dt
Solver: Dopri5 (adaptive RK45), rtol=1e-3, atol=1e-4
Decoder: Linear 32->4 (dx, dy, dw, dh)
```

#### Complexity

- Forward pass: O(N_steps * d^2) where N_steps is adaptive solver steps, d is
  hidden dimension
- Typically N_steps = 5-20 for one-frame prediction
- Training: O(T * N_steps * d^2) per trajectory via adjoint method
- Memory: O(d) during forward pass (adjoint method avoids storing intermediates)
- Inference at 20fps is feasible for d <= 64

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Continuous-time: no discretization error | Requires training data (trajectories) |
| Handles irregular frame rates naturally | Adaptive solver cost varies per step |
| Expressive: can learn any dynamics | Harder to debug than Kalman filter |
| Memory-efficient training (adjoint) | Training stability can be tricky |
| Can share dynamics model across tracks | Slower than Kalman filter at inference |

#### Implementation Difficulty: HIGH

- Requires torchdiffeq library for ODE solving
- Need to generate training data from DanceTrack GT trajectories
- Training pipeline: trajectory extraction, augmentation, loss design
- Integration with tracker: replace KF predict step with Neural ODE forward
- Estimated effort: 1-2 weeks

---

### 1.4 Recurrent Motion Models (LSTM/GRU for Trajectory)

**Core idea:** Use LSTM or GRU networks to learn sequential motion patterns from
trajectory data, capturing long-range temporal dependencies that the Kalman
filter's Markov assumption cannot.

#### Mathematical Formulation

**GRU cell (preferred over LSTM for efficiency):**

```
z_t = sigmoid(W_z * [h_{t-1}, x_t])         # update gate
r_t = sigmoid(W_r * [h_{t-1}, x_t])         # reset gate
h_tilde = tanh(W * [r_t * h_{t-1}, x_t])    # candidate hidden state
h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde  # new hidden state
```

**Trajectory prediction setup:**

```
Input x_t: [dx_t, dy_t, dw_t, dh_t]  (frame-to-frame deltas of bbox)
Output: predicted [dx_{t+1}, dy_{t+1}, dw_{t+1}, dh_{t+1}]
```

Using deltas instead of absolute coordinates makes the model translation-invariant
and easier to generalize.

#### Architecture (MotionTrack-inspired)

MotionTrack (Qin et al. 2024) achieves SOTA on DanceTrack with:

```
1. Self-attention on token-level features (captures which past frames matter)
2. Dynamic MLP on channel-level features (captures coordinate correlations)
3. Combined prediction head: Linear -> predicted delta

Input window: T=10 frames (tunable)
Hidden dimension: 128
Layers: 2-layer transformer encoder + Dynamic MLP
```

On DanceTrack test set, MotionTrack achieves approximately 56.1 HOTA as a
pure motion predictor (replacing KF). Combined with OC-SORT framework: ~59 HOTA.

#### Simpler LSTM Baseline

```
Input: (dx, dy, dw, dh) sequence, length T=10
LSTM: 2 layers, hidden_dim=64
Output: Linear(64, 4) -> predicted delta
Loss: L1 + 0.1*L2 on predicted vs actual delta
Training: DanceTrack train set GT trajectories (augmented with noise)
```

#### Complexity

- LSTM inference: O(T * d^2) per track per frame (can be O(d^2) with hidden
  state caching, only process new frame)
- Training: standard backprop through time, O(T * d^2) per sample
- Memory: O(d) per track (hidden state)
- Very fast at inference with cached hidden states

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Captures long-range motion patterns | Requires training data |
| Can learn dance-specific dynamics | May overfit to training trajectories |
| Fast inference with state caching | Fixed time step (unlike Neural ODE) |
| MotionTrack proves SOTA on DanceTrack | Discrete: cannot handle dropped frames |
| Easy to train with standard PyTorch | Hidden state drift for very long tracks |

#### Implementation Difficulty: MEDIUM

- Standard PyTorch LSTM/GRU, well-documented
- Need trajectory extraction and augmentation pipeline
- MotionTrack code is available on GitHub (reference implementation)
- Estimated effort: 3-5 days for LSTM, 1 week for full MotionTrack

---

### 1.5 Diffusion-Based Motion Prediction (DiffMOT)

**Core idea:** Use a denoising diffusion probabilistic model to predict future
positions, capturing multi-modal motion distributions (a dancer could go left
OR right). CVPR 2024.

#### Mathematical Formulation

**Decoupled Diffusion-based Motion Predictor (D2MP):**

Forward diffusion (add noise to ground-truth future position):

```
q(x_s | x_0) = N(x_s; sqrt(alpha_bar_s) * x_0, (1 - alpha_bar_s) * I)
```

where x_0 is the true future position and s in {1, ..., S} is the diffusion step.

Reverse diffusion (denoise to predict):

```
p_theta(x_{s-1} | x_s, c) = N(x_{s-1}; mu_theta(x_s, s, c), sigma_s^2 * I)
```

where c is the condition (past trajectory features from a GRU encoder).

**Key innovation:** D2MP decouples the diffusion into position and velocity
channels, reducing the number of denoising steps needed (S=1 in practice).

#### DanceTrack Results

- HOTA: 62.3 (test set, with YOLOX-X detector)
- Real-time: 22.7 FPS
- This is very close to our current best of 62.4

#### Complexity

- Inference: O(S * d^2) per track, with S=1 this is O(d^2)
- Training: standard diffusion training with L2 loss
- Comparable to LSTM at inference when S=1

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Models multi-modal futures | More complex than LSTM |
| CVPR 2024, proven on DanceTrack 62.3 | Diffusion training requires care |
| Real-time with decoupled design | Marginal gain over simpler methods |
| Handles non-linear motion well | S>1 steps would slow inference |

#### Implementation Difficulty: MEDIUM-HIGH

- Code available at github.com/Kroery/DiffMOT
- Estimated effort: 1 week to integrate with UCMCTrack

---

## 2. Advanced Association Methods

UCMCTrack uses a standard two-stage Hungarian assignment (high-confidence then
low-confidence detections, with Mahalanobis distance gating). This section
surveys more powerful association formulations.

---

### 2.1 Lifted Disjoint Paths (LDP)

**Core idea:** Formulate MOT as a minimum-cost flow problem on a graph, augmented
with "lifted edges" that enforce long-range temporal consistency without
requiring detections in every frame.

#### Mathematical Formulation

**Graph construction:**

- Node for each detection d_i at time t_i
- Base edges: connect detections in consecutive frames (short-range)
- Lifted edges: connect detections across multiple frames (long-range re-ID)

**Optimization problem:**

```
min_{x, y} sum_{(i,j) in E_base} c_{ij} * x_{ij} + sum_{(i,j) in E_lifted} c_{ij}^L * y_{ij}

subject to:
  Flow conservation at each node
  x_{ij} in {0, 1}  (base edge selected or not)
  y_{ij} in {0, 1}  (lifted edge: 1 iff i,j on same path)
  
  Consistency: if y_{ij} = 1 then there exists a base-edge path from i to j
  Cut constraint: if y_{ij} = 0 then every base-edge path from i to j is cut
```

This is NP-hard in general, but efficient solvers exist using Lagrangian
relaxation and message passing.

**Edge costs:**

```
c_{ij} (base) = -log p(same_track | d_i, d_j) for consecutive frames
c_{ij}^L (lifted) = -log p(same_track | d_i, d_j) for non-consecutive frames
```

For motion-only tracking, these costs are computed from motion prediction:

```
p(same_track | d_i, d_j) ~ exp(-mahal_dist(d_i, predicted_j)^2 / 2)
```

#### Solving LDP

**Message passing solver (Hornakova et al. 2021):**

1. Decompose into independent subproblems via Lagrangian relaxation
2. Each subproblem is a shortest path problem (solvable in O(V + E))
3. Iterate message passing to tighten the relaxation
4. Round to integer solution

Typically converges in 50-200 iterations. Each iteration: O(V + E).

#### Complexity

- Graph construction: O(T * N^2) for T frames, N detections per frame
- Solver: O(I * (V + E)) for I iterations
- With lifted edges spanning up to L frames: |E_lifted| = O(T * L * N^2)
- For DanceTrack (T~100, N~10, L=30): very tractable
- Total: seconds to minutes per sequence (offline)

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Globally optimal (or near-optimal) | Offline method (batch processing) |
| Lifted edges handle occlusions naturally | NP-hard (needs approximate solver) |
| Principled handling of track birth/death | Complex implementation |
| Long-range re-ID without appearance | Base edge costs must be accurate |
| Proven SOTA on MOT15/16/17 | May be overkill for short occlusions |

#### Implementation Difficulty: HIGH

- Reference implementation exists (C++ with Python bindings)
- Requires building the detection graph + computing all pairwise costs
- Solver integration is non-trivial
- Estimated effort: 1-2 weeks
- Could be used as post-processing on top of UCMCTrack output

---

### 2.2 SUSHI: Hierarchical Graph-Based Association

**Core idea:** Build a hierarchy of association problems at different temporal
scales, using a Graph Neural Network (GNN) to learn association costs at
each level. Process short-range associations first, then progressively
merge tracklets at longer ranges.

#### Mathematical Formulation

**Hierarchy levels:**

```
Level 0: Individual detections (frames)
Level 1: Short tracklets (2-5 frames, from KF/IoU association)
Level 2: Medium tracklets (10-30 frames)
Level 3: Full tracks (entire sequence)
```

**At each level l:**

1. Build a graph G_l = (V_l, E_l) where nodes are tracklets from level l-1
2. Edge features encode temporal gap, spatial distance, motion compatibility
3. GNN processes G_l to produce edge scores s_{ij}
4. Solve assignment: greedy matching or Hungarian on s_{ij}
5. Merge matched tracklets -> nodes for level l+1

**GNN architecture:**

```
Node features: [mean_position, mean_velocity, mean_bbox_size, duration, ...]
Edge features: [spatial_dist, temporal_gap, velocity_difference, IoU_at_boundary, ...]

Message passing (L rounds):
  m_{ij} = MLP_e([h_i, h_j, e_{ij}])           # edge message
  h_i' = MLP_v(h_i, aggregate_j(m_{ij}))        # node update
  
Edge classification:
  s_{ij} = sigmoid(MLP_out(m_{ij}))              # same-track probability
```

#### Complexity

- Per level: O(|V_l| * |E_l| * L * d^2) for L GNN rounds, d-dim features
- Total: O(sum_l |V_l| * |E_l| * L * d^2)
- With hierarchy, each level has fewer nodes: |V_l| decreases geometrically
- Practical: tens of seconds per sequence

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Handles both short and long occlusions | Requires training the GNN |
| Learns association costs from data | Offline method |
| Hierarchical = efficient for long seqs | Complex multi-level pipeline |
| SOTA on MOT17 and MOT20 | Edge features need careful design |
| Can incorporate motion-only features | Training data = annotated sequences |

#### Implementation Difficulty: HIGH

- Reference code available from SUSHI paper
- Requires GNN training pipeline (PyTorch Geometric)
- Feature engineering for each hierarchy level
- Estimated effort: 2-3 weeks

---

### 2.3 Multi-Dimensional Assignment (MDA)

**Core idea:** Instead of frame-by-frame bipartite matching (Hungarian algorithm),
solve a joint assignment across 3 or more frames simultaneously. This captures
trajectory-level consistency that pairwise matching cannot.

#### Mathematical Formulation

**Standard (2D) assignment (current UCMCTrack):**

```
min sum_{i,j} c_{ij} * x_{ij}
s.t. sum_j x_{ij} = 1 for all tracks i
     sum_i x_{ij} <= 1 for all detections j
     x_{ij} in {0, 1}
```

Solved in O(n^3) by Hungarian algorithm (or LAPJV in O(n^2) average).

**Multi-dimensional (S-frame) assignment:**

```
min sum_{i1,i2,...,iS} c_{i1,i2,...,iS} * x_{i1,i2,...,iS}
s.t. sum_{i2,...,iS} x_{i1,...,iS} = 1 for all i1
     sum_{i1,i3,...,iS} x_{i1,...,iS} = 1 for all i2
     ... (similar for each dimension)
```

The cost c_{i1,...,iS} measures how well detections i1, i2, ..., iS (from S
consecutive frames) fit a consistent trajectory.

**For S=3 (practical choice):**

```
c_{i,j,k} = motion_cost(det_i -> det_j -> det_k)
           = ||det_k - predicted_k(det_i, det_j)||^2 / sigma^2
```

where predicted_k is the linear (or higher-order) extrapolation from det_i, det_j.

#### Solving MDA

- S=2: O(n^3) Hungarian (polynomial)
- S>=3: NP-hard in general
- Practical solvers:
  - Lagrangian relaxation: relax all but 2 dimensions, iterate
  - m-best 2D assignment: solve top-m 2D assignments, combine
  - Greedy: solve 2D, then refine with 3rd dimension

**Lagrangian relaxation for S=3:**

```
L(lambda) = min_{x} [sum c_{ijk} * x_{ijk} + sum_j lambda_j * (sum_{ik} x_{ijk} - 1)]

Outer loop: update lambda via subgradient method
Inner loop: solve 2D assignment for each fixed j
```

#### Complexity

- Exact S=3 with n detections: O(n^S) = O(n^3) combinations, exponential in S
- Lagrangian relaxation: O(I * n * n^2) = O(I * n^3) for I iterations
- Practical for n <= 30 detections per frame (typical for DanceTrack)

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Captures trajectory consistency | NP-hard for S >= 3 |
| Reduces ID switches at direction changes | Exponential in number of frames S |
| Can detect and reject false detections | Only practical for small S (3-4) |
| Principled mathematical framework | More complex than pairwise Hungarian |

#### Implementation Difficulty: MEDIUM-HIGH

- Lagrangian relaxation can reuse existing LAPJV solver
- Main challenge: defining trajectory-consistent costs
- Estimated effort: 1 week for S=3 with Lagrangian relaxation

---

### 2.4 Lagrangian Relaxation for Large-Scale MOT

**Core idea:** Decompose the global MOT optimization problem into tractable
subproblems using Lagrangian relaxation, allowing near-optimal solutions
to problems too large for direct solvers.

#### Mathematical Formulation

**Global MOT as Integer Linear Program (ILP):**

```
min c^T * x
s.t. A * x <= b
     x in {0, 1}^n
```

where x encodes all track-to-detection assignments across all frames.

**Lagrangian relaxation:** Move hard constraints into the objective:

```
L(lambda) = min_x [c^T * x + lambda^T * (A*x - b)]
          = lambda^T * b + min_x [(c + A^T * lambda)^T * x]
```

Subject to remaining "easy" constraints (e.g., flow conservation).

**Dual problem:**

```
max_lambda L(lambda)
s.t. lambda >= 0
```

Solved via subgradient ascent:

```
lambda^{k+1} = max(0, lambda^k + alpha_k * (A * x^k - b))
```

where alpha_k is the step size (e.g., alpha_k = (UB - L(lambda^k)) / ||A*x^k - b||^2).

**Subproblem structure:** With appropriate decomposition, subproblems become
shortest-path problems on per-track graphs, solvable in O(V + E).

#### Complexity

- Per iteration: O(K * (V + E)) for K subproblems
- Convergence: typically 100-500 iterations
- Gap to optimal: usually < 1% after 200 iterations
- Total: O(I * K * (V + E)), minutes for full sequences

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Near-optimal global solution | Offline, requires all frames |
| Scales to large problems | Rounding heuristic needed for integer |
| Provable bounds on optimality gap | Convergence can be slow |
| Flexible: any linear constraints | Implementation complexity |

#### Implementation Difficulty: HIGH

- Estimated effort: 2-3 weeks
- Useful primarily as an offline post-processing refinement

---

### 2.5 Message Passing on Factor Graphs

**Core idea:** Represent MOT as a factor graph where variable nodes are
track-detection assignment variables and factor nodes encode constraints.
Use belief propagation (BP) or max-product message passing to find the
MAP assignment.

#### Mathematical Formulation

**Factor graph structure:**

```
Variable nodes: x_{t,i} in {0, 1, ..., K} (detection i at frame t assigned to track k)
Factor nodes:
  - Detection factors: each detection assigned to at most one track
  - Track factors: each track assigned to at most one detection per frame
  - Transition factors: penalize impossible jumps between frames
  - Appearance factors: (for motion-only, this is just spatial/velocity cost)
```

**Max-product message passing:**

```
Message from variable x to factor f:
  m_{x->f}(x) = product_{g in N(x) \ f} m_{g->x}(x)

Message from factor f to variable x:
  m_{f->x}(x) = max_{x' \ x} [f(x, x') * product_{y in N(f) \ x} m_{y->f}(x')]
```

Iterate until convergence, then decode: x* = argmax_x product_f m_{f->x}(x).

**Loopy BP on MOT graphs:**

Since the MOT factor graph has loops, BP is approximate. In practice:
- Converges in 10-50 iterations for most MOT instances
- Quality comparable to ILP solvers
- Can be parallelized across frames

#### Complexity

- Per iteration: O(|V| * |F| * max_domain_size)
- For MOT: O(T * N * K) per iteration (T frames, N detections, K tracks)
- Total: O(I * T * N * K) for I iterations

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Parallel, distributed computation | Approximate (loopy BP, no guarantee) |
| Can incorporate any pairwise factor | May not converge on some graphs |
| Incremental: can process frames online | Complex to implement correctly |
| Natural for temporal chains | Requires careful message scheduling |

#### Implementation Difficulty: HIGH

- Libraries: pgmpy (Python), libDAI (C++)
- Estimated effort: 2-3 weeks
- More of a research exploration than a practical first choice

---

## 3. Trajectory Prediction (Bbox Sequences Only, No Images)

These methods come from the pedestrian/autonomous driving trajectory prediction
community. They operate on coordinate sequences and can be adapted for
bounding-box-based MOT.

---

### 3.1 Social LSTM

**Core idea:** Each pedestrian's trajectory is modeled by its own LSTM. A
"Social pooling" layer shares information between spatially proximal LSTMs,
enabling the model to learn social forces (collision avoidance, group behavior).

#### Mathematical Formulation

**Per-person LSTM:**

```
e_t^i = phi(x_t^i, y_t^i; W_e)                    # embed position
h_t^i = LSTM(h_{t-1}^i, e_t^i, H_t^i; W_l)       # update hidden state
(x_hat_{t+1}^i, y_hat_{t+1}^i) = W_p * h_t^i     # predict position
```

**Social pooling layer H_t^i:**

```
For person i at position (x_t^i, y_t^i):
  1. Define a spatial grid (N_o x N_o) centered on person i
  2. For each neighbor j within the grid:
     - Place h_{t-1}^j in the appropriate grid cell
  3. Pool: H_t^i = pool_over_grid_cells(hidden_states)
```

This pooling vector H_t^i is fed into person i's LSTM alongside their own
position embedding, allowing the model to "see" nearby people's motion patterns.

#### Adaptation for Dance Tracking

To adapt Social LSTM from pedestrian prediction to dance MOT:

1. **Input:** Replace (x, y) pedestrian coordinates with (cx, cy, w, h) bbox centers
   and sizes. Use frame-to-frame deltas for translation invariance.

2. **Social pooling radius:** Increase from typical pedestrian settings (2-3 meters)
   since dancers interact at longer ranges (group choreography).

3. **Training data:** Extract GT trajectories from DanceTrack train set. Each
   trajectory contributes multiple training windows of length T_obs + T_pred.

4. **Integration with tracker:**
   - Replace KF predict step with Social LSTM predict
   - Use predicted positions to compute association costs
   - Hidden state h_t^i maintained per track

5. **Key difference from pedestrian setting:** Dancers exhibit:
   - Synchronized motion (not just collision avoidance)
   - More extreme accelerations
   - Periodic patterns
   - Group coordination at longer ranges

#### Complexity

- Per person per frame: O(d^2) for LSTM + O(N_neighbors * d) for pooling
- Total: O(N^2 * d + N * d^2) per frame for N people
- For DanceTrack (N ~ 5-15): very efficient

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Models inter-person interactions | Designed for pedestrians, needs adaptation |
| Social pooling captures group motion | Fixed grid pooling is coarse |
| Well-studied, many implementations | Does not model appearance at all (good!) |
| Lightweight, real-time capable | May struggle with very fast motion |

#### Implementation Difficulty: MEDIUM

- Many PyTorch implementations available on GitHub
- Main work: data pipeline for DanceTrack trajectories
- Estimated effort: 3-5 days

---

### 3.2 Trajectron++

**Core idea:** A graph-structured recurrent model that jointly predicts
trajectories of multiple agents, incorporating agent-agent interactions via
a spatiotemporal graph and producing multi-modal probabilistic predictions
via a CVAE (Conditional Variational Autoencoder).

#### Mathematical Formulation

**Spatiotemporal graph:**

```
G = (V, E) where:
  V = {agents at current time}
  E = {(i, j) : agent j is a neighbor of agent i}
```

**Encoder (per agent i):**

```
x_t^i = [position, velocity, acceleration, heading]  # node features
e_{ij} = [relative_position, relative_velocity]       # edge features

# Edge encoding via attention:
alpha_{ij} = softmax(MLP_attn(e_{ij}))
agg_i = sum_j alpha_{ij} * MLP_edge(e_{ij})

# History encoding:
h_t^i = LSTM(h_{t-1}^i, [x_t^i, agg_i])
```

**CVAE for multi-modal prediction:**

```
# During training:
z ~ q_phi(z | h_T^i, future_trajectory)       # posterior

# During inference:
z ~ p_theta(z | h_T^i)                        # prior (learned)

# Decoder:
future_traj = Decoder(h_T^i, z)               # GMM parameters or sequence
```

The CVAE enables sampling diverse plausible futures, crucial for dance where
a person might turn left or right with equal probability.

#### Adaptation for Dance

- **Graph structure:** Connect all dancers within same performance area (dance
  groups are typically compact, ~10 agents)
- **Features:** Use bbox center + velocity (no heading since we have top-down-ish view)
- **Multi-modality:** Particularly valuable for dance -- at prediction time,
  sample K futures and use the best-matching one for association

**Multi-modal association cost:**

```
cost(track_i, det_j) = min_{k=1..K} ||predicted_k^i - det_j||^2 / sigma^2
```

Taking the minimum over K sampled futures gives a "best-case" cost, which is
more forgiving for ambiguous motion.

#### Complexity

- Per agent: O(|N_i| * d^2) for graph aggregation + O(d^2) for LSTM + O(K * d)
  for sampling K futures
- Total: O(N^2 * d^2 + N * K * d) per frame
- K=20 samples is typical; still fast for N <= 20

#### Pros/Cons for Dance

| Pros | Cons |
|------|------|
| Multi-modal predictions (crucial for dance) | Complex architecture |
| Graph captures group dynamics | Requires substantial training data |
| Probabilistic: natural uncertainty | CVAE training can be unstable |
| Attention-based interaction modeling | Heavier than Social LSTM |
| SOTA trajectory prediction method | Adaptation to bbox domain needed |

#### Implementation Difficulty: HIGH

- Reference code available on GitHub (Trajectron++)
- Major adaptation needed: pedestrian world-coordinates -> bbox coordinates
- CVAE training requires careful tuning
- Estimated effort: 2-3 weeks

---

### 3.3 Adapting Pedestrian Prediction for Dancer Tracking

Key differences and required adaptations:

| Aspect | Pedestrian | Dancer |
|--------|-----------|--------|
| Speed | 1-2 m/s steady | 0-5 m/s, highly variable |
| Direction changes | Gradual | Sudden (spins, pivots) |
| Interactions | Collision avoidance | Coordinated/synchronized |
| Periodicity | None (goal-directed) | Strong (rhythmic motion) |
| Occlusion | Moderate | Frequent (crossovers, lifts) |
| Group structure | Loose crowds | Tight choreographed groups |

**Recommended adaptations:**

1. **Add periodic features:** Include sin(2*pi*t/p) and cos(2*pi*t/p) for
   estimated beat period p as input features.

2. **Increase history window:** Pedestrian models use T=8 (0.4s). For dance,
   use T=20-40 (1-2s) to capture a full dance phrase.

3. **Bidirectional context:** When processing offline, use future frames too
   (bidirectional LSTM or transformer) for trajectory smoothing.

4. **Augmentation:** Add rotation, speed-scaling, and mirroring augmentations
   to training data to handle the diversity of dance styles.

5. **Loss function:** Use a combination of:
   - L1 loss (robust to outliers from sudden direction changes)
   - Negative log-likelihood for probabilistic models
   - Final-displacement error (most important for association)

---

## 4. State-of-the-Art on DanceTrack

### 4.1 Current Leaderboard (as of early 2026)

Best known results on DanceTrack test set:

| Method | HOTA | DetA | AssA | MOTA | IDF1 | Motion-Only? | Year |
|--------|------|------|------|------|------|-------------|------|
| MOTRv2 | 73.4 | -- | -- | -- | -- | No (end-to-end) | 2023 |
| Co-MOT | 69.4 | -- | -- | -- | -- | No (appearance) | 2024 |
| MeMoSORT | 67.9 | -- | -- | -- | -- | No (memory-based) | 2025 |
| DiffMOT | 62.3 | 82.5 | 47.2 | 92.8 | 63.0 | Yes (diffusion) | 2024 |
| **Ours (UCMCTrack+)** | **62.4** | -- | -- | -- | -- | **Yes** | 2025 |
| MotionTrack | ~59 | -- | -- | -- | -- | Yes (learned) | 2024 |
| OC-SORT | 55.1 | 80.3 | 38.0 | 89.4 | 54.6 | Yes (KF-based) | 2022 |
| ByteTrack | 47.7 | 71.6 | 31.9 | 89.6 | 52.1 | Yes (KF-based) | 2022 |

Note: Exact numbers for some methods may differ based on detector used (YOLOX-X
is standard). The table shows approximate values from published papers.

### 4.2 What Techniques Achieve >62 HOTA Without ReID?

Based on our research, 62-63 HOTA appears to be near the ceiling for motion-only
methods on DanceTrack. The key techniques that push toward this range:

1. **Non-linear motion prediction** (DiffMOT: 62.3, ours: 62.4)
   - Replacing KF with learned motion models captures dance dynamics
   - Diminishing returns suggest motion prediction alone is limited

2. **Post-processing trajectory optimization** (our approach)
   - Fragment merging, short track removal
   - Global trajectory consistency checks
   - These collectively added ~1-2 HOTA points

3. **Adaptive noise / process model tuning**
   - C-BIoU adaptive buffer
   - Confidence-aware association thresholds
   - Camera motion compensation

4. **What helps most for AssA (association accuracy):**
   - Long-range re-identification (even motion-based)
   - Handling ID switches at crossover points
   - Maintaining tracks through brief occlusions

5. **The gap to appearance-based methods (~10+ HOTA) comes from:**
   - Re-identification after long occlusions (>1-2 seconds)
   - Resolving crossovers where multiple dancers swap positions
   - These require either appearance features OR very sophisticated motion models

---

## 5. Promising Unexplored Directions

Based on the analysis above, here are the 5 most promising approaches for
improving our 62.4 HOTA, ranked by expected impact vs. effort:

---

### Direction 1: IMM Filter (Highest Priority)

**Expected HOTA gain: +0.5 to +1.5**
**Effort: 2-3 days**
**Risk: Low**

**Rationale:** The single biggest weakness of the current Kalman filter is its
constant-velocity assumption. Dancers frequently undergo coordinated turns,
sudden accelerations, and stops. The IMM filter with CV + CA + CT models
directly addresses this with minimal code changes.

**Implementation plan:**
1. Implement CT model (coordinated turn) using EKF
2. Wrap existing KF as CV model
3. Add CA model (trivial extension)
4. Implement IMM mixing logic (50 lines of code)
5. Tune transition probabilities on val set

**Why this is #1:** Lowest effort, well-understood theory, directly targets our
weakness, no training data needed.

---

### Direction 2: Learned Motion Prediction (LSTM/Transformer)

**Expected HOTA gain: +1.0 to +2.0**
**Effort: 1 week**
**Risk: Medium**

**Rationale:** MotionTrack demonstrates that learned motion predictors
significantly outperform KF on DanceTrack (+3-4 HOTA over OC-SORT). DiffMOT
achieves 62.3 HOTA with diffusion-based prediction. A well-tuned LSTM or
lightweight transformer could push beyond our current KF-based approach.

**Implementation plan:**
1. Extract trajectory training data from DanceTrack GT
2. Train LSTM/GRU motion predictor (2 layers, hidden_dim=64)
3. Replace KF predict step with learned predictor
4. Keep existing association framework
5. Optionally: add Social pooling for inter-dancer interaction

**Why this is #2:** Proven to work on DanceTrack, moderate effort, code
available for reference.

---

### Direction 3: Hierarchical Offline Association (Post-Processing)

**Expected HOTA gain: +0.5 to +1.0**
**Effort: 3-5 days**
**Risk: Low-Medium**

**Rationale:** Our current post-processing (fragment merging, short track removal)
already adds ~1 HOTA. A more principled hierarchical approach (inspired by SUSHI)
could do better. This does not require a GNN -- a simpler version using
trajectory-based features for tracklet linking would suffice.

**Implementation plan:**
1. After online tracking, extract tracklets
2. Build a tracklet graph with motion-based edge features:
   - Spatial distance at tracklet boundaries
   - Velocity compatibility
   - Temporal gap
3. Use simple MLP or logistic regression to score edges
4. Greedy or Hungarian matching to merge tracklets
5. Repeat at increasing temporal scales

**Why this is #3:** Builds on what we already do, can be layered on top of
any online tracker, moderate effort.

---

### Direction 4: Multi-Modal Prediction with Min-Cost Association

**Expected HOTA gain: +0.3 to +1.0**
**Effort: 1 week**
**Risk: Medium**

**Rationale:** At dance crossover points, a dancer could plausibly go in multiple
directions. Using multi-modal prediction (sample K futures) and taking the
minimum cost across modes for association gives a more forgiving cost that
reduces ID switches.

**Implementation plan:**
1. Train a simple CVAE or mixture density network for motion prediction
2. At inference, sample K=10 future positions per track
3. Association cost = min_k ||predicted_k - detection||^2
4. Use this cost in existing Hungarian framework

**Why this is #4:** Directly addresses the crossover problem, but requires
training a generative model.

---

### Direction 5: Gaussian Process with Periodic Kernel

**Expected HOTA gain: +0.3 to +0.8**
**Effort: 3-5 days**
**Risk: Medium**

**Rationale:** Dance motion is inherently periodic (rhythmic stepping, swaying).
A GP with a periodic + RBF composite kernel could capture this structure
without training data. The GP also provides natural uncertainty estimates
for gating.

**Implementation plan:**
1. Implement sliding-window GP (W=20 frames) per track
2. Use periodic + Matern 3/2 composite kernel
3. Optimize kernel hyperparameters on val set GT trajectories
4. Use GP mean for prediction, GP variance for gating threshold
5. Replace or ensemble with KF predictions

**Why this is #5:** Novel approach (no prior work applying GP to dance MOT),
captures periodicity, but GP may oversmooth abrupt changes.

---

### Summary: Recommended Research Roadmap

```
Week 1: IMM Filter (Direction 1)
  - Implement and evaluate
  - Expected: 62.4 -> 63.0

Week 2: LSTM Motion Predictor (Direction 2)
  - Train on DanceTrack GT, integrate with tracker
  - Expected: 63.0 -> 64.0

Week 3: Hierarchical Post-Processing (Direction 3) + Multi-Modal (Direction 4)
  - Layer on top of LSTM tracker
  - Expected: 64.0 -> 64.5

Stretch goal: Combine IMM + learned predictor in ensemble
  - Use IMM for short-term, learned model for long-term
  - Expected: potentially 65+
```

**Theoretical ceiling for motion-only on DanceTrack:** Approximately 65-67 HOTA.
Beyond this, appearance features become necessary for resolving identity
switches at crossover events. The gap between DiffMOT (62.3) and appearance-based
methods (73.4 MOTRv2) is largely due to re-identification capability.

---

## References

1. Blom, H.A.P. and Bar-Shalom, Y. "The interacting multiple model algorithm for systems with Markovian switching coefficients." IEEE TAC, 1988.
2. Hornakova, A. et al. "Lifted Disjoint Paths with Application in Multiple Object Tracking." ICML 2020.
3. Hornakova, A. et al. "Making Higher Order MOT Scalable: An Efficient Approximate Solver for Lifted Disjoint Paths." ICCV 2021.
4. Cetintas, O. et al. "Unifying Short and Long-Term Tracking with Graph Hierarchies (SUSHI)." CVPR 2023.
5. Lv, Z. et al. "DiffMOT: A Real-time Diffusion-based Multiple Object Tracker with Non-linear Prediction." CVPR 2024.
6. Qin, Z. et al. "MotionTrack: Learning Motion Predictor for Multiple Object Tracking." Neural Networks, 2024.
7. Alahi, A. et al. "Social LSTM: Human Trajectory Prediction in Crowded Spaces." CVPR 2016.
8. Salzmann, T. et al. "Trajectron++: Dynamically-Feasible Trajectory Forecasting with Heterogeneous Data." ECCV 2020.
9. Chen, R.T.Q. et al. "Neural Ordinary Differential Equations." NeurIPS 2018.
10. Rasmussen, C.E. and Williams, C.K.I. "Gaussian Processes for Machine Learning." MIT Press, 2006.
11. Poore, A.B. "Multidimensional assignment formulation of data association problems." Computational Optimization and Applications, 1994.
12. Sun, P. et al. "DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion." CVPR 2022.
13. Zhang, Y. et al. "ByteTrack: Multi-Object Tracking by Associating Every Detection Box." ECCV 2022.
14. Cao, J. et al. "Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking." CVPR 2023.
15. Zhang, Y. et al. "UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation." AAAI 2024.
16. Wei, Y. et al. "IMM-MOT: A Novel 3D Multi-object Tracking Framework with Interacting Multiple Model Filter." arXiv 2025.
