# Actionable Findings: Comprehensive Extraction from All Knowledge Base Documents

**Generated**: 2026-04-07
**Source**: 11 knowledge base documents
**Current Best**: HOTA = 62.413 (AssA = 49.557, DetA ~ 78.6)
**Experiments Run**: 334

---

## Master Table of Actionable Findings

Sorted by Priority Score (highest first). Priority Score = Expected Impact (1-10) / Implementation Effort (1-10).

| # | Finding | Source Document | Category | Expected HOTA Impact | Implementation Effort | Priority Score | Mathematical Basis | What Changes in Code | Already Tried? | Status |
|---|---------|----------------|----------|---------------------|----------------------|----------------|-------------------|---------------------|---------------|--------|
| 1 | **RTS Smoother post-processing**: Apply Rauch-Tung-Striebel backward smoothing pass to completed tracks. Reduces trajectory noise, improves localization (DetA) and gap interpolation. Smoothed covariance P_{k\|N} <= P_{k\|k}. | alt_postprocessing, math_comparison_optimality | Post-Processing | +0.5 to +1.0 | 2 (LOW) | **5.0** | x_{k\|N} = x_{k\|k} + C_k(x_{k+1\|N} - x_{k+1\|k}); MMSE optimal for linear Gaussian | Add backward pass after forward tracking in post-processing; reuse KF matrices F, Q, H, R | No | **TODO** |
| 2 | **GP interpolation replacing linear DTI**: Replace linear interpolation in gaps with Gaussian Process regression (Matern 5/2 kernel). Captures curved trajectories during occlusion. | alt_postprocessing | Post-Processing | +0.3 to +0.8 | 2 (LOW) | **4.0** | mu* = k*^T K^{-1} y; sigma*^2 = k(x*,x*) - k*^T K^{-1} k* | Replace `dti()` in interpolation.py with GP from sklearn | No | **TODO** |
| 3 | **Min-jerk trajectory interpolation**: Replace linear DTI with quintic polynomial minimizing jerk. Biomechanically motivated for human motion (Flash & Hogan 1985). | alt_postprocessing | Post-Processing | +0.3 to +0.7 | 2 (LOW) | **3.5** | min integral [d^3x/dt^3]^2 dt -> 5th-order polynomial with 6 boundary conditions | Replace `dti()` with min-jerk quintic solver using boundary velocities/accelerations | No | **TODO** |
| 4 | **Cubic spline / Hermite interpolation**: Drop-in replacement for linear DTI using scipy CubicSpline or CubicHermiteSpline. C2 or C1 continuous. | alt_postprocessing | Post-Processing | +0.2 to +0.5 | 1 (VERY LOW) | **3.5** | Standard cubic spline theory; Hermite preserves endpoint derivatives | `scipy.interpolate.CubicSpline` in `dti()` | No | **TODO** |
| 5 | **N-scan MHT (K-best assignment)**: Replace single Hungarian with K-best assignments via Murty's algorithm. Defer commitment for N=3-5 frames to resolve crossing ambiguities. | alt_association_methods, math_comparison_association | Association | +1.0 to +3.0 | 5 (MEDIUM) | **3.0** | Murty's K-best in O(K*N^3); MHT track score = sum log[p_D * N(z;Hx,S) / lambda_FA] | Replace `linear_assignment()` with K-best + hypothesis tree + N-scan pruning (~300 lines) | No | **TODO** |
| 6 | **MeMoSORT-style memory-augmented prediction**: Add bias correction to KF prediction using windowed mean of recent innovations. Captures persistent acceleration. | math_comparison_motion | Motion Model | +0.3 to +0.5 | 2 (LOW) | **3.0** | x_hat(k\|k-1) = F*x(k-1) + B*mean(innovations[-N:]); estimates acceleration from innovation history | Add innovation buffer per track in kalman.py; modify predict() to add bias term | No | **TODO** |
| 7 | **JPDA soft assignment**: Replace hard Hungarian with probabilistic data association. Compute marginal beta_{jt} and use combined innovation update. Hedges during crossings. | alt_association_methods, math_comparison_association, math_comparison_optimality | Association | +0.3 to +2.0 | 4 (MEDIUM) | **2.5** | beta_{jt} = sum_{theta:theta_t=j} P(theta\|Z); x_updated = x_pred + K * sum_j beta_{jt} * nu_j | Replace `data_association()` with JPDA: compute betas, combined innovation, spread-of-innovations covariance | No | **TODO** |
| 8 | **DTW for merge fragment cost**: Add Dynamic Time Warping distance on velocity sequences as additional feature in merge_fragments cost function. | alt_postprocessing | Post-Processing | +0.1 to +0.4 | 2 (LOW) | **2.5** | DTW(A,B) = min_W sum d(a_i,b_j); O(mn) dynamic programming | Add `dtw_tracklet_distance()` call in merge_fragments cost computation | No | **TODO** |
| 9 | **Mahalanobis-based merge cost**: Replace Euclidean endpoint distance in merge_fragments with Kalman-extrapolated Mahalanobis distance using saved KF states. | math_comparison_association | Post-Processing | +0.3 to +0.5 | 3 (MEDIUM) | **2.3** | cost = (z_B - H*F^gap*x_A)^T S_extrap^{-1} (z_B - H*F^gap*x_A) + log\|S_extrap\| | Save KF state/covariance at track endpoints; use extrapolated prediction in merge cost | No | **TODO** |
| 10 | **Motion-based split-merge (ReMOT-style)**: Split tracklets at motion discontinuities (velocity jumps), then re-merge fragments. Catches ID swaps missed by FB fusion. | alt_postprocessing | Post-Processing | +0.2 to +0.5 | 3 (MEDIUM) | **2.3** | Split where velocity change > threshold * mean velocity; re-merge with enhanced cost | New post-processing module: detect velocity discontinuities, split tracks, re-run merge | No | **TODO** |
| 11 | **Spectral clustering for tracklet stitching**: Build affinity matrix between all tracklets using Kalman-predicted gap distance, apply spectral clustering to merge fragments. | alt_association_methods | Post-Processing | +0.3 to +1.0 | 3 (MEDIUM) | **2.3** | Normalized spectral clustering on affinity W_{ij} = exp(-d^2/2sigma^2) with temporal constraints | New post-processing using sklearn.cluster.SpectralClustering on tracklet affinity matrix | No | **TODO** |
| 12 | **Bayesian fusion with per-frame NLL scores**: Replace length-based tiebreaker in FB fusion with total log-likelihood scores from both forward and backward passes. | math_comparison_association | Post-Processing | +0.2 to +0.5 | 3 (MEDIUM) | **2.0** | best_id = argmax_{id}[L_fwd(id,frame) + L_bwd(id,frame)] where L = sum log p(z_k\|track) | Save per-frame Mahalanobis costs during both passes; score-based conflict resolution in backward_fusion.py | No | **TODO** |
| 13 | **V-Spline interpolation**: Adaptive smoothing spline incorporating velocity observations with motion-dependent smoothness. | alt_postprocessing | Post-Processing | +0.3 to +0.6 | 4 (MEDIUM) | **2.0** | J[f] = position_fit + gamma*velocity_fit + integral lambda(t)[f''(t)]^2 dt; lambda adaptive to speed | Implement Hermite basis system with adaptive lambda in interpolation.py | No | **TODO** |
| 14 | **IMM filter (well-tuned 3-model: CV + HM-CV + Stop)**: Replace single KF with IMM using CV, high-maneuver CV, and nearly-stationary models. Avoid CT model (failed before). | alt_motion_models, math_comparison_motion, alternative_algorithms | Motion Model | +0.3 to +0.6 | 4 (MEDIUM) | **1.8** | mu_j(k) = Lambda_j(k)*c_bar_j / sum; x_combined = sum mu_j * x_j | Replace KalmanTracker with IMMTracker using FilterPy; 3 models with tuned TPM for dance | Yes (exp 80, HOTA 60.66, poorly tuned) | **RETRY with better tuning** |
| 15 | **Track quality scoring for association weighting**: Maintain running confidence score per track; dynamically reweight motion vs IoU cost based on track quality. | alt_postprocessing | Track Management | +0.1 to +0.3 | 2 (LOW) | **1.5** | C_{ij} = w_motion(s_j) * C_motion + w_iou(s_j) * C_iou; s_j updated via hit/miss EMA | Add TrackQuality class; modify cost computation in ucmc.py to weight by confidence | No | **TODO** |
| 16 | **Min-cost network flow global optimization**: Formulate full-sequence tracking as MCF problem. SSP algorithm finds globally optimal trajectories in polynomial time. | alt_association_methods, tracking_fundamentals | Association | +1.0 to +3.0 | 5 (MEDIUM-HIGH) | **1.5** | LP with totally unimodular constraint matrix -> integer optimum; c_link = 0.5*d_M^2 - log(p_D) | Build flow graph from detections, solve with muSSP (C++) or networkx, replace online assignments | Partially (mcf_linker.py, exp result: -1.80 HOTA) | **RETRY as post-processing** |
| 17 | **Ensemble tracking with parameter diversification**: Run tracker N times with diverse parameters, fuse results via detection-level majority voting. | alt_postprocessing | Post-Processing | +0.2 to +0.5 | 4 (MEDIUM) | **1.5** | Majority vote across N tracker outputs; diverse settings handle different motion regimes | Create ensemble runner with 3-5 parameter sets; implement ID-space alignment and voting | No | **TODO** |
| 18 | **GP motion prediction (Matern + Periodic kernel)**: Replace KF prediction with sliding-window GP. Captures non-linear and periodic dance patterns without training. | alt_motion_models, alternative_algorithms | Motion Model | +0.3 to +0.8 | 4 (MEDIUM) | **1.5** | f(t) ~ GP(m(t), k_matern + k_periodic); predictive: mu* = k*^T K^{-1} y | Implement GPKalmanTracker: GP for prediction, KF for uncertainty management | No | **TODO** |
| 19 | **Multi-stage cascade association (4+ stages)**: Extend 2-stage ByteTrack to 4 stages with progressively relaxed thresholds. | alt_postprocessing | Association | +0.1 to +0.3 | 2 (LOW) | **1.5** | Each stage: different det_thresh, iou_thresh, max_dist; remaining unmatched flow to next stage | Modify data_association() to add 2 more stages with relaxed thresholds | No | **TODO** |
| 20 | **Exact Q discretization (CWNA)**: Replace G*Q0*G^T approximation with exact integral Q_d = q*[dt^3/3, dt^2/2; dt^2/2, dt]. Fixes 33% position variance underestimate. | math_comparison_motion, tracking_math | Motion Model | +0.0 to +0.1 | 1 (VERY LOW) | **1.5** | Q_exact(1,1) = q*dt^3/3 vs Q_approx(1,1) = wx*dt^4/4; ratio = 1.33 | Change Q computation in kalman.py to use exact integral formula | No | **TODO** |
| 21 | **NIS threshold tuning (3.5 -> 4.0-5.0)**: Current threshold triggers on 17.4% of correct innovations. More conservative threshold (5.0) would reduce false activations. | math_comparison_motion | Motion Model | +0.0 to +0.1 | 1 (VERY LOW) | **1.5** | P(NIS>3.5) = 0.174; P(NIS>5.0) = 0.082; for dance, aggressive may be better | Change threshold in kalman.py update(); sweep 3.0-6.0 | Partially (3.5 is current best) | **SWEEP** |
| 22 | **Sage-Husa adaptive Q estimation**: Replace ad-hoc NIS scaling with principled Q estimation from innovation sequence with exponential forgetting. | math_comparison_motion | Motion Model | +0.1 to +0.3 | 4 (MEDIUM) | **1.3** | Q_hat(k) = K_k*C_hat(k)*K_k^T + P_k - F*P_{k-1}*F^T; C_hat = (1-d)*C_hat + d*v_k*v_k^T | Add windowed innovation tracker per KF; compute Q_hat with forgetting factor d~0.05-0.1 | No | **TODO** |
| 23 | **Confidence-weighted interpolation**: Weight interpolated positions by endpoint detection confidence, biasing toward more confident endpoints. | alt_postprocessing | Post-Processing | +0.0 to +0.2 | 1 (VERY LOW) | **1.0** | t_adjusted = t * w_right / (w_left*(1-t) + w_right*t); w = conf / sum(conf) | Modify dti() to accept and use confidence values at gap boundaries | No | **TODO** |
| 24 | **Tighter gate threshold (a1=34 -> ~30 for non-FB runs)**: Our gate is very permissive (d^2 budget ~26). Tighter gate could reduce spurious matches. | math_comparison_association, math_comparison_optimality | Cost Function | +/-0.1 | 1 (VERY LOW) | **1.0** | Effective d^2 limit = 34 - log\|S\| - h_cost ~ 26; chi^2(2) at 99.9% = 13.82 | Change a1 parameter; sweep 28-36 | Yes (34 is empirical optimum with FB) | **CONFIRMED OPTIMAL** |
| 25 | **Velocity-based C-BIoU expansion**: Replace death_count-based buffer with velocity-based buffer from original BoTrack. More physically motivated. | math_comparison_association | Cost Function | +0.0 to +0.2 | 2 (LOW) | **1.0** | buf = sqrt(vx^2+vy^2) * death_count * dt / sqrt(w^2+h^2); velocity-directed expansion | Modify C-BIoU code in ucmc.py to use KF velocity state for buffer direction/magnitude | No | **TODO** |
| 26 | **Log-height ratio model**: Replace (h_det-h_trk)/h_trk with log(h_det/h_trk) for scale-invariant, symmetric height cost. | math_comparison_association | Cost Function | +0.0 to +0.1 | 1 (VERY LOW) | **1.0** | cost_log = log(h_det/h_trk)^2 / (2*sigma_log^2); more permissive for large height changes | Change h_ratio formula in ucmc.py to use log ratio | No | **TODO** |
| 27 | **Track existence prior (exponential decay)**: Add -log P(exists\|coasted_d_frames) to cost function. Penalizes long-coasted tracks. | math_comparison_optimality | Cost Function | +0.0 to +0.1 | 2 (LOW) | **1.0** | P(gap>=d) decays roughly exponentially; from data: P(gap>=10)=0.251, P(gap>=50)=0.043 | Add coast-duration-based prior penalty to cost in distance() or data_association() | No | **TODO** |
| 28 | **Lifted Disjoint Paths post-processing**: Formulate offline re-optimization as LDP with base + lifted edges. Lifted edges enforce long-range identity consistency. | alt_association_methods, alt_postprocessing | Association | +0.5 to +2.0 | 8 (HIGH) | **1.0** | ILP with flow conservation + cut/path inequalities on lifted edges; LP relaxation + cutting planes | Build LDP graph from UCMCTrack output; use LifT_Solver C++ library | No | **TODO** |
| 29 | **SUSHI-inspired hierarchical post-processing**: Process tracklets at increasing temporal scales (5 -> 25 -> 75 -> 150 frames) with learned or heuristic edge scoring. | alt_association_methods, alternative_algorithms | Post-Processing | +0.5 to +1.5 | 6 (MEDIUM-HIGH) | **1.0** | Hierarchical graph with GNN/MLP edge classifier at each level; merge connected components | Build multi-level tracklet graph; train MLP on edge features; hierarchical merge | No | **TODO** |
| 30 | **Learned motion predictor (LSTM/GRU)**: Train small RNN on DanceTrack GT trajectories for single-step prediction. Replace KF predict step. | alternative_algorithms, alt_motion_models | Motion Model | +0.5 to +1.0 | 5 (MEDIUM) | **1.0** | LSTM: h_t = LSTM(h_{t-1}, e_t); pred = W_p*h_t; train on dx,dy,dw,dh deltas | Train LSTM on GT trajectories; integrate as NeuralMotionPredictor in tracker | Yes (MLP exp: 61.67, Transformer: 62.30) | **RETRY with different architecture** |
| 31 | **Multi-dimensional assignment (S=3 frames)**: Solve 3-frame joint assignment via Lagrangian relaxation. Captures trajectory consistency. | alt_association_methods, alternative_algorithms | Association | +0.5 to +1.5 | 6 (MEDIUM-HIGH) | **1.0** | min sum c_{i,j,k} * x_{ijk}; cost = motion_cost(det_i -> det_j -> det_k); Lagrangian relaxation | Implement S=3 assignment with Lagrangian relaxation using lapjv for subproblems | No | **TODO** |
| 32 | **BoostTrack-style confidence boosting**: Use first-pass tracklet info to boost detection confidence in second pass. | alt_postprocessing | Track Management | +0.1 to +0.3 | 3 (MEDIUM) | **1.0** | c_hat = max(c, alpha*c + (1-alpha)*(max_j S(D_i,T_j))^q); SBIoU expansion by uncertainty | Two-pass tracking: first pass produces tracklets, second pass boosts det confidences near tracklets | No | **TODO** |
| 33 | **FFT-based motion signature for re-ID**: Extract frequency-domain features from bbox trajectory for matching disconnected tracklets. | alt_postprocessing | Post-Processing | +0.1 to +0.3 | 3 (MEDIUM) | **1.0** | FFT on detrended cx/cy/h sequences; dominant frequencies as gait/dance signature | Add fft_motion_features() to merge_fragments cost for long-gap merges | No | **TODO** |
| 34 | **Motion signature for fragment matching**: Extract per-tracklet motion statistics (mean/std speed, direction histogram, turning frequency) for merge scoring. | alt_postprocessing | Post-Processing | +0.1 to +0.2 | 2 (LOW) | **1.0** | Feature vector: [mean_speed, std_speed, direction_hist, aspect_ratio, turning_freq]; Wasserstein distance | Add extract_motion_signature() and distance function to merge cost | No | **TODO** |
| 35 | **Lightweight temporal attention**: Attention-weighted aggregate of historical KF states for prediction instead of just last state. No training needed. | alt_postprocessing | Motion Model | +0.1 to +0.3 | 3 (MEDIUM) | **1.0** | attention = softmax(similarity * temporal_decay); pred = sum(attention * historical_predictions) | Modify predict() to use attention-weighted history rather than single KF state | No | **TODO** |
| 36 | **DiffMOT-style diffusion motion predictor**: Use denoising diffusion for multi-modal position prediction. D2MP decouples position/velocity channels (S=1 step). | alternative_algorithms | Motion Model | +0.3 to +1.0 | 6 (MEDIUM-HIGH) | **0.8** | Reverse diffusion: p_theta(x_{s-1}\|x_s,c) = N(mu_theta, sigma_s^2 I); S=1 for real-time | Integrate DiffMOT codebase; replace KF predict with D2MP | No | **TODO** |
| 37 | **Neural ODE trajectory prediction**: Parameterize continuous-time dynamics dx/dt = f_theta(x,t) with MLP. Handles irregular frame rates naturally. | alternative_algorithms, alt_motion_models | Motion Model | +0.3 to +0.8 | 7 (HIGH) | **0.6** | h(t1) = h(t0) + integral f_theta(h(t),t)dt; adjoint method for O(1) memory training | Implement Latent ODE with torchdiffeq; train on DanceTrack GT; integrate with tracker | No | **TODO** |
| 38 | **Social LSTM for inter-dancer interaction**: LSTM per dancer with social pooling layer sharing info between proximal dancers. | alternative_algorithms, alt_motion_models | Motion Model | +0.2 to +0.5 | 5 (MEDIUM) | **0.5** | H_t^i(m,n) = sum_{j in N_i} 1[j in cell]*h_{t-1}^j; captures group coordination | Train Social LSTM on DanceTrack GT; replace KF predict with social prediction | Similar concept tried (social repulsion, exp: -0.05) | **DIFFERENT APPROACH** |
| 39 | **Trajectron++ (CVAE with graph)**: Multi-modal probabilistic trajectory prediction with inter-agent attention. Min-cost over K sampled futures. | alternative_algorithms, alt_motion_models | Motion Model | +0.3 to +1.0 | 8 (HIGH) | **0.5** | CVAE: z ~ p(z\|h); decoder -> GMM at each timestep; cost = min_k d(pred_k, det)^2 | Adapt Trajectron++ codebase for bbox tracking; train on DanceTrack | No | **TODO** |
| 40 | **Multi-modal prediction with min-cost association**: Sample K future positions per track; use min cost across modes. Reduces ID switches at crossovers. | alternative_algorithms | Association | +0.3 to +1.0 | 5 (MEDIUM) | **0.8** | cost(track,det) = min_{k=1..K} \|\|predicted_k - det\|\|^2 / sigma^2 | Train CVAE or MDN for K-sample prediction; modify cost matrix to use min over samples | No | **TODO** |
| 41 | **Correlation clustering / lifted multicut**: Formulate full-sequence tracking as graph partitioning. GAEC + KL refinement for fast approximate solution. | alt_postprocessing | Post-Processing | +0.2 to +0.5 | 7 (HIGH) | **0.5** | min sum c_{ij}*y_{ij} s.t. y forms valid multicut; GAEC in O(\|E\| log \|E\|) | Build detection graph; compute pairwise costs; solve with multicut library | No | **TODO** |
| 42 | **BQP (Binary Quadratic Programming)**: Jointly optimize detection selection + association with pairwise contextual cues. | alt_postprocessing | Association | +0.0 to +0.2 | 7 (HIGH) | **0.3** | max sum u_i*x_i + sum p_{ij}*x_i*x_j s.t. flow conservation | Implement Frank-Wolfe solver for BQP on detection+association variables | No | **LOW PRIORITY** |
| 43 | **Lagrangian relaxation for global MOT**: Decompose full ILP into per-track shortest-path subproblems. Near-optimal with bounds. | alt_association_methods | Association | +0.5 to +2.0 | 8 (HIGH) | **0.5** | L(lambda) = min_x [c^T x + lambda^T(Ax-b)]; subgradient ascent on dual | Build ILP; implement Lagrangian decomposition with subgradient updates | No | **TODO** |
| 44 | **Message passing on factor graphs**: Represent MOT as factor graph; use loopy belief propagation for MAP assignment. | alternative_algorithms | Association | +0.3 to +1.0 | 8 (HIGH) | **0.4** | Max-product BP: m_{x->f}(x) = product m_{g->x}; iterate to convergence | Implement factor graph with pgmpy/libDAI; define detection/track/transition factors | No | **LOW PRIORITY** |
| 45 | **AgentFormer / PECNet for trajectory prediction**: Transformer-based CVAE for multi-agent trajectory forecasting. Endpoint-conditioned prediction. | alt_motion_models | Motion Model | +0.2 to +0.5 | 8 (HIGH) | **0.4** | Agent-aware self/cross-attention; CVAE latent z for multi-modal futures | Adapt AgentFormer codebase; train on DanceTrack GT trajectories | No | **LOW PRIORITY** |
| 46 | **Singer acceleration model**: Model acceleration as correlated OU process. State = [pos, vel, acc]. Decorrelates acceleration from velocity estimation. | math_comparison_motion, tracking_math | Motion Model | +0.1 to +0.3 | 5 (MEDIUM) | **0.6** | da/dt = -alpha*a + w; F_Singer with beta=exp(-alpha*dt); tau_m=0.1-0.2s for dance | Implement Singer 6-state KF; tune alpha and sigma_m for DanceTrack | No | **TODO** |
| 47 | **Constant Acceleration (CA) model**: Add acceleration to state [x,vx,ax,y,vy,ay]. Reduces prediction lag during maneuvers. | math_comparison_motion | Motion Model | +0.1 to +0.3 | 3 (MEDIUM) | **0.7** | F_CA with dt^2/2 terms; acceleration_displacement = 0.5*a*dt^2 = 2.915 px/frame | Implement 6-state CA KF; tune Q for jerk spectral density | No | **TODO** |
| 48 | **Information filter (dual form)**: Use Y=P^{-1}, y=P^{-1}x formulation. Additive update makes sensor fusion trivial. Handles infinite initial uncertainty. | tracking_math | Motion Model | +0.0 to +0.0 | 3 (MEDIUM) | **0.3** | Y_k = Y_k^- + H^T R^{-1} H; y_k = y_k^- + H^T R^{-1} z_k | Rewrite KF in information form in kalman.py | No | **NOT NEEDED** |
| 49 | **Sparse GP (FITC) for online motion**: O(m^2) per update instead of O(W^3). Use inducing points for scalable GP motion model. | alt_motion_models | Motion Model | +0.2 to +0.5 | 6 (MEDIUM-HIGH) | **0.5** | Q_ff = K_fu K_uu^{-1} K_uf; Lambda = diag(K_ff - Q_ff) | Implement sparse GP with GPyTorch; integrate with tracker | No | **TODO** |
| 50 | **MWIS (Maximum Weight Independent Set)**: Generate many candidate tracklets, select best non-conflicting subset. | alt_postprocessing | Post-Processing | +0.1 to +0.3 | 5 (MEDIUM) | **0.4** | max sum w(v) s.t. no two selected tracklets conflict; greedy approximation | Generate candidate tracklets; build conflict graph; solve greedy MWIS | No | **LOW PRIORITY** |

---

## Top 10 Highest-Priority Actions

### 1. RTS Smoother Post-Processing (Priority Score: 5.0)

**What**: Apply Rauch-Tung-Striebel backward smoothing to all completed tracks after forward tracking.

**Implementation Plan**:
1. After online tracking finishes, iterate through each track's saved states
2. Run forward KF pass to store x_{k|k}, P_{k|k}, x_{k+1|k}, P_{k+1|k} at each frame
3. Run backward RTS pass: C_k = P_{k|k} F^T P_{k+1|k}^{-1}; x_{k|N} = x_{k|k} + C_k(x_{k+1|N} - x_{k+1|k})
4. Replace raw track bbox outputs with smoothed states
5. This naturally handles gap interpolation better than linear DTI

**Files to modify**: New `rts_smoother.py`; call from `eval/interpolation.py` before DTI.

**Expected gain**: +0.5 to +1.0 HOTA (primarily through improved DetA/localization and smoother trajectories).

---

### 2. GP Interpolation for Track Gaps (Priority Score: 4.0)

**What**: Replace linear DTI with Gaussian Process regression using Matern 5/2 kernel.

**Implementation Plan**:
1. In `dti()` function, collect observed positions before and after each gap
2. Fit GP with Matern(nu=2.5, length_scale=10) + WhiteKernel
3. Predict gap positions using GP mean
4. Use GP variance for confidence weighting (optional)

**Files to modify**: `eval/interpolation.py` -- replace linear interpolation in `dti()`.

**Expected gain**: +0.3 to +0.8 HOTA from more accurate gap filling on curved trajectories.

---

### 3. Min-Jerk Trajectory Interpolation (Priority Score: 3.5)

**What**: Replace linear DTI with biomechanically-motivated quintic polynomial.

**Implementation Plan**:
1. Estimate boundary velocities and accelerations from 2-3 frames before/after gap
2. Solve 6x6 linear system for quintic polynomial coefficients
3. Evaluate polynomial at query frames within gap

**Files to modify**: `eval/interpolation.py` -- new `min_jerk_interpolate()` function.

**Expected gain**: +0.3 to +0.7 HOTA. Can be A/B tested against GP interpolation.

---

### 4. Cubic Spline Interpolation (Priority Score: 3.5)

**What**: Drop-in replacement using scipy's CubicSpline for gap interpolation.

**Implementation Plan**:
1. `from scipy.interpolate import CubicSpline`
2. For each gap, fit CubicSpline to surrounding observed positions
3. Evaluate at missing frames

**Files to modify**: `eval/interpolation.py` -- 5 lines of code change.

**Expected gain**: +0.2 to +0.5 HOTA. Simplest possible improvement.

---

### 5. N-Scan MHT with K-Best Assignments (Priority Score: 3.0)

**What**: Replace single-hypothesis Hungarian with K-best assignment tree, committing after N=3-5 frames.

**Implementation Plan**:
1. Implement Murty's algorithm on top of existing `lapjv` (or use `fastmurty` C library)
2. For each frame, generate K=50 best assignments
3. Maintain hypothesis tree with depth N=3
4. At each frame, commit the best hypothesis at frame k-N
5. Prune branches below score threshold

**Files to modify**: New `mht.py`; modify `data_association()` in `ucmc.py`.

**Expected gain**: +1.0 to +3.0 HOTA. This is the highest potential single improvement but requires more effort.

---

### 6. MeMoSORT-Style Innovation Memory (Priority Score: 3.0)

**What**: Add mean of recent innovations as bias correction to KF prediction.

**Implementation Plan**:
1. Add innovation buffer (deque, size N=10) to each KalmanTracker
2. After each update, store the innovation vector
3. In predict(), add B * mean(innovation_buffer) to the predicted state
4. B is a simple gain matrix (tune as scalar multiplier)

**Files to modify**: `tracker/kalman.py` -- add buffer and modify `predict()`.

**Expected gain**: +0.3 to +0.5 HOTA. Addresses persistent acceleration bias that adaptive Q cannot fix.

---

### 7. JPDA Soft Assignment (Priority Score: 2.5)

**What**: Replace hard Hungarian with probabilistic association weights during ambiguous crossings.

**Implementation Plan**:
1. After computing cost matrix, convert to likelihoods: L = exp(-0.5 * cost)
2. Cluster tracks by gate overlap (non-overlapping gates -> singleton clusters, use Hungarian)
3. For overlapping clusters (2-4 tracks), enumerate feasible joint events or use K-best approx
4. Compute marginal betas; update each track with combined innovation
5. Add spread-of-innovations term to covariance

**Files to modify**: `tracker/ucmc.py` -- new `jpda_association()` alongside existing `data_association()`.

**Expected gain**: +0.3 to +2.0 HOTA. Main benefit during crossing events (~15% of associations).

---

### 8. DTW for Merge Fragment Cost (Priority Score: 2.5)

**What**: Add DTW distance on velocity sequences as feature in fragment merge cost.

**Implementation Plan**:
1. `pip install dtw-python`
2. For each candidate merge pair, extract velocity sequences
3. Normalize velocities by average speed
4. Compute DTW normalized distance
5. Add to merge cost: `cost += w_dtw * dtw_distance * 100`

**Files to modify**: `eval/interpolation.py` -- add DTW computation in `merge_fragments()`.

**Expected gain**: +0.1 to +0.4 HOTA. Prefers merging fragments with similar motion patterns.

---

### 9. Mahalanobis-Based Merge Cost (Priority Score: 2.3)

**What**: Use Kalman-extrapolated Mahalanobis distance instead of Euclidean for fragment merging.

**Implementation Plan**:
1. Save KF state (x, P) at track start/end points alongside output bboxes
2. In merge_fragments, extrapolate ending track's KF forward by gap frames
3. Compute Mahalanobis distance between extrapolated prediction and starting track position
4. Replace Euclidean distance with Mahalanobis in merge cost

**Files to modify**: `tracker/ucmc.py` (save KF states); `eval/interpolation.py` (use in merge cost).

**Expected gain**: +0.3 to +0.5 HOTA. Uses velocity and uncertainty information for smarter merging.

---

### 10. Motion-Based Split-Merge (Priority Score: 2.3)

**What**: Split tracklets at motion discontinuities (potential ID swaps), then re-merge correctly.

**Implementation Plan**:
1. For each output track, compute frame-to-frame velocity changes
2. Flag frames where |delta_v| > threshold * mean(|v|) as potential split points
3. Cross-reference with FB fusion disagreement points
4. Split tracks at flagged points
5. Re-run merge_fragments on the split tracklets with enhanced cost function

**Files to modify**: New `split_merge.py`; call between forward-backward fusion and merge_fragments.

**Expected gain**: +0.2 to +0.5 HOTA. Catches ID swaps that FB fusion misses.

---

## Findings That Confirm Current Design is Optimal

These aspects of our implementation are mathematically proven correct or empirically confirmed optimal:

| # | Finding | Mathematical Proof | Source |
|---|---------|-------------------|--------|
| 1 | **Mahalanobis + log\|S\| cost is exact NLL**: Our `distance()` function computes `-2 log p(z|track) + const`, which is provably optimal for Gaussian observations. No better cost function exists under the Gaussian assumption. | cost = d^2 + log\|S\| = -2 log N(z; Hx, S) + const; minimizing this is equivalent to maximum-likelihood association | math_comparison_association |
| 2 | **log\|S\| prevents coasted track swallowing**: Without log\|S\|, a coasted track with inflated S would have artificially low Mahalanobis distance. The log\|S\| term correctly penalizes uncertain predictions, preventing 5-10% more ID switches. | Track A (small S, d^2=4): cost=11.82. Track B (large S, d^2=2): cost=14.43. Correct winner: A. | math_comparison_association, tracking_fundamentals |
| 3 | **Height weight w_h=32 is empirically superior to MLE-optimal 13.85**: MLE gives 13.85 but empirical sweep shows 32 is better. The over-weighting provides stronger gating against clearly wrong matches in the Hungarian context. | w_h_optimal_MLE = 1/(2*CV^2) = 13.85; but w=32 outperforms at 58.4 vs w=14 at ~57.9 | math_comparison_optimality |
| 4 | **Hungarian (JV) assignment is globally optimal**: The Jonker-Volgenant algorithm finds the minimum-cost perfect matching. No assignment algorithm can produce lower total cost for a single frame. | LP duality + total unimodularity -> integer optimum in O(n^3) | math_comparison_association, tracking_fundamentals |
| 5 | **Gate threshold a1=34 is empirical optimum**: Sweep from 30-40 shows sharp optimum at 34 with FB fusion. Our test statistic (NLL) is Neyman-Pearson optimal under Gaussian model. | a1=34: HOTA=61.99; a1=33: 61.34; a1=35: 61.71 | math_comparison_optimality |
| 6 | **Two-stage ByteTrack association is near-optimal**: When cost(high_conf, track) <= cost(low_conf, track), two-stage produces same result as joint. Cases where it is suboptimal are rare. | ByteTrack proposition: two-stage = joint when confidence correlates with precision | math_comparison_association |
| 7 | **Adaptive Q threshold of 3.5 is appropriate for dance**: With 21.5% direction reversals, the true NIS distribution is heavily right-skewed vs chi^2(2). Aggressive threshold (17.4% false trigger rate) ensures rapid maneuver response. | P(NIS>3.5\|correct model) = 0.174; but dance violates model ~22% of frames | math_comparison_motion |
| 8 | **EMA height smoothing (alpha=0.3) approximates Bayesian update**: The EMA effectively estimates recent height mean with appropriate weighting. The fixed coefficient 32 is well-calibrated to DanceTrack's within-track height CV of 19%. | sigma_h = 1/sqrt(32) = 0.177; observed CV = 0.19; good calibration | math_comparison_association |
| 9 | **Hard IoU gating (binary 0/10) is better than soft for our architecture**: The Mahalanobis cost already provides continuous spatial discrimination. Hard IoU gating avoids double-counting and prevents impossible associations. | IoU<0.01 -> 10.0 penalty = exp(-5) = 0.0067 likelihood ratio (150x less likely); appropriate rejection | math_comparison_association |
| 10 | **C-BIoU death-count expansion is a reasonable uncertainty proxy**: Buffer = min(death_count * 0.05, 0.5) approximates the growing Kalman covariance ellipse for coasted tracks. False rejection rate for correct matches < 0.1%. | For 100x200 bbox, IoU<0.01 requires ~200px displacement (>6000 px/s); effectively never rejects correct matches | math_comparison_association |
| 11 | **Ground-plane Mahalanobis (UCMC) is scale-invariant**: By projecting through homography to ground plane, the distance metric correctly handles perspective effects. Objects at different depths are compared in a common metric space. | y, R = uv2xy(uv, sigma_uv); Jacobian C propagates image-plane noise through inverse homography | math_comparison_motion, tracking_fundamentals |
| 12 | **Our system at HOTA=62.4 is within 1-2 points of motion-only ceiling**: Multiple independent motion-only approaches converge near 62 (DiffMOT=62.3, ours=62.4). Information theory shows position carries only ~0.25 bits during crossings vs several bits with appearance. | I_crossing ~ 0.25 bits/frame/pair; ceiling ~63-64 HOTA for motion-only; 334 experiments confirm diminishing returns | math_comparison_optimality, dancetrack_analysis |
| 13 | **Process noise scale (wx=5, wy=10) is well-tuned despite being lower than theoretical optimum**: Theoretical wx_optimal ~34-68 for full acceleration coverage, but large Q inflates S and weakens gating. The adaptive Q mechanism handles transient large accelerations. | sigma_a = 5.83 px/f^2 -> wx_optimal = 34; but trade-off: larger Q = more ID switches from gate inflation | math_comparison_motion |

---

## Key Strategic Insights

1. **The bottleneck is AssA (49.6), not DetA (~78.6)**. Each +1.0 AssA gives +0.63 HOTA. Focus all effort on association quality.

2. **ID switches during crossings account for ~40% of AssA loss**. The top-priority interventions (MHT, JPDA) directly target this.

3. **Fragmentation from occlusion accounts for ~35% of AssA loss**. Post-processing improvements (RTS smoother, better interpolation, spectral stitching) target this.

4. **The 3 biggest historical paradigm shifts** were: height consistency (+1.29), track merging (+1.12), and FB fusion (+0.85). All addressed crossing/fragmentation.

5. **Motion-only ceiling is ~63-64 HOTA**. Beyond requires appearance features which add several bits of identity information per frame. The gap to SOTA (73.4 MOTRv2) is 85% due to AssA.

6. **Quick wins exist in interpolation**: Replacing linear DTI with cubic spline, GP, or min-jerk is trivially easy and addresses curved trajectory gaps that currently hurt DetA.

7. **The improvement rate has dropped to 0.003 HOTA/experiment**. A paradigm shift (MHT, JPDA, or advanced post-processing) is needed rather than parameter tuning.
