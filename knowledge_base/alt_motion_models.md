# Alternative Motion Models for Multi-Object Tracking

## Context

UCMCTrack currently uses a **constant-velocity (CV) Kalman filter** with state `[x, vx, y, vy]` and adaptive process noise scaling (innovation-based). On DanceTrack (dance videos with highly non-linear motion, 21.5% of frames have >90 degree direction reversals), the best result is **HOTA=62.4**.

This document surveys advanced motion models that could replace or augment the CV Kalman filter.

---

## 1. Interacting Multiple Model (IMM) Filter

### Overview

The IMM filter runs multiple dynamic models in parallel and combines their estimates using Bayesian model probability weights. It is widely regarded as **the most cost-effective state estimator for highly maneuverable objects** in the target tracking literature.

**Key papers:**
- [Blom & Bar-Shalom, 1988 - "The Interacting Multiple Model Algorithm for Systems with Markovian Switching Coefficient"](https://www.researchgate.net/publication/3020085_The_Interacting_Multiple_Model_Algorithm_for_Systems_with_Markovian_Switching_Coefficient)
- [Genovese, 2001 - "The Interacting Multiple Model Algorithm for Accurate State Estimation"](https://secwww.jhuapl.edu/techdigest/content/techdigest/pdf/V22-N04/22-04-Genovese.pdf)
- [FilterPy IMM documentation](https://filterpy.readthedocs.io/en/latest/kalman/IMMEstimator.html)

**Implementations:**
- [FilterPy IMM (Python)](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/IMM.py) -- already a dependency of UCMCTrack
- [IMM-Filter (Python3)](https://github.com/azimuth-san/IMM-Filter) -- standalone with CV + CT models
- [IMM-PDA (Python)](https://github.com/ludvigls/IMM-PDA/blob/main/imm.py) -- IMM with probabilistic data association

### Mathematical Formulation

The IMM operates with `r` motion models `M_1, ..., M_r`. Model switching follows a Markov chain with transition probability matrix (TPM):

```
pi_ij = P(model_j at time k | model_i at time k-1)
```

The TPM is an r x r matrix where each row sums to 1.

#### Step 1: Mixing Probabilities

Compute the predicted mode probability for each model j:

```
c_bar_j = sum_i(pi_ij * mu_i(k-1))
```

where `mu_i(k-1)` is the probability of model i at time k-1.

Compute mixing weights:

```
omega_ij = (pi_ij * mu_i(k-1)) / c_bar_j
```

#### Step 2: State Mixing (Interaction)

For each model j, compute mixed initial conditions:

```
x_0j(k-1) = sum_i(omega_ij * x_i(k-1))

P_0j(k-1) = sum_i(omega_ij * [P_i(k-1) + (x_i(k-1) - x_0j(k-1))(x_i(k-1) - x_0j(k-1))^T])
```

#### Step 3: Mode-Conditioned Filtering

Run each Kalman filter j with its own dynamics model using the mixed initial state:

```
# Predict
x_j(k|k-1) = F_j * x_0j(k-1)
P_j(k|k-1) = F_j * P_0j(k-1) * F_j^T + Q_j

# Update (standard KF)
S_j = H * P_j(k|k-1) * H^T + R
K_j = P_j(k|k-1) * H^T * S_j^(-1)
x_j(k) = x_j(k|k-1) + K_j * (z - H * x_j(k|k-1))
P_j(k) = (I - K_j * H) * P_j(k|k-1)
```

Each filter also computes its likelihood:

```
Lambda_j(k) = N(z; H * x_j(k|k-1), S_j)
```

#### Step 4: Model Probability Update

```
mu_j(k) = (c_bar_j * Lambda_j(k)) / sum_j(c_bar_j * Lambda_j(k))
```

#### Step 5: State Estimate Combination

```
x(k) = sum_j(mu_j(k) * x_j(k))

P(k) = sum_j(mu_j(k) * [P_j(k) + (x_j(k) - x(k))(x_j(k) - x(k))^T])
```

### Algorithm Pseudocode

```
function IMM_Update(filters, mu, M, z, R):
    N = len(filters)
    
    # 1. Compute mixing probabilities
    c_bar = mu @ M                          # predicted mode probs [N]
    omega = (M.T * mu).T / c_bar            # mixing weights [N x N]
    
    # 2. Mix states
    for j in range(N):
        x_mixed = sum(omega[i,j] * filters[i].x for i in range(N))
        P_mixed = sum(omega[i,j] * (filters[i].P + outer(filters[i].x - x_mixed, 
                                                           filters[i].x - x_mixed))
                      for i in range(N))
        filters[j].x = x_mixed
        filters[j].P = P_mixed
    
    # 3. Mode-conditioned predict + update
    likelihoods = []
    for j in range(N):
        filters[j].predict()
        filters[j].update(z, R)
        likelihoods.append(filters[j].likelihood)
    
    # 4. Update mode probabilities
    mu = c_bar * likelihoods
    mu = mu / sum(mu)
    
    # 5. Combine estimates
    x_combined = sum(mu[j] * filters[j].x for j in range(N))
    P_combined = sum(mu[j] * (filters[j].P + outer(filters[j].x - x_combined,
                                                     filters[j].x - x_combined))
                     for j in range(N))
    
    return x_combined, P_combined, mu
```

### Model Set Design for Dance Tracking

For dance motion with frequent direction changes, stops, and spins, a 4-model IMM is recommended:

| Model | State | F Matrix | Use Case |
|-------|-------|----------|----------|
| **Constant Velocity (CV)** | [x, vx, y, vy] | Standard CV | Smooth gliding motion |
| **Constant Acceleration (CA)** | [x, vx, ax, y, vy, ay] | Includes acceleration | Speeding up / slowing down |
| **Coordinated Turn (CT)** | [x, vx, y, vy, omega] | Non-linear (use EKF/UKF) | Spinning, circular motion |
| **Nearly-Stationary (Stop)** | [x, vx, y, vy] | CV with very high Q damping | Pauses, stops between moves |

**CT Model dynamics (non-linear):**
```
x(k+1) = x(k) + (sin(omega*dt)/omega) * vx - ((1-cos(omega*dt))/omega) * vy
y(k+1) = y(k) + ((1-cos(omega*dt))/omega) * vx + (sin(omega*dt)/omega) * vy
vx(k+1) = cos(omega*dt)*vx - sin(omega*dt)*vy
vy(k+1) = sin(omega*dt)*vx + cos(omega*dt)*vy
omega(k+1) = omega(k)
```

### Transition Probability Matrix Tuning

For dance tracking with frequent maneuver changes:

```python
# Aggressive switching (dance has rapid mode changes)
M = np.array([
    # CV    CA    CT    Stop
    [0.70, 0.10, 0.15, 0.05],  # From CV
    [0.15, 0.65, 0.10, 0.10],  # From CA
    [0.15, 0.10, 0.65, 0.10],  # From CT
    [0.10, 0.15, 0.10, 0.65],  # From Stop
])

# Initial mode probabilities
mu = np.array([0.4, 0.2, 0.3, 0.1])
```

The diagonal should be lower than typical radar tracking (where 0.95+ is common) because dancers switch motion modes much more frequently than aircraft.

**Adaptive TPM:** Recent work shows the TPM can be learned from data or adapted online. See: [Learning IMM Filter Parameters from Measurements using Gradient Descent (2023)](https://arxiv.org/pdf/2307.06618)

### IMM-PDAF and IMM-MHT Variants

**IMM-PDAF (Probabilistic Data Association Filter):**
- Combines IMM with PDAF for handling measurement ambiguity in clutter
- PDAF computes association probabilities for validated measurements instead of hard assignment
- Update becomes: weighted sum of innovations from all validated measurements
- Useful when dancers are close together and detection bboxes overlap
- See: [IMM-PDA implementation](https://github.com/ludvigls/IMM-PDA/blob/main/imm.py)

**IMM-JPDA (Joint PDAF):**
- Extends to multi-target case where association probabilities are computed jointly
- Avoids track coalescence where two tracks merge onto one detection
- Computationally expensive: O(m^n) for m measurements and n targets
- See: [An Accelerated IMM JPDA Algorithm](https://link.springer.com/chapter/10.1007/3-540-36487-0_30)

**IMM-MHT (Multiple Hypothesis Tracking):**
- Most powerful theoretically but computationally explosive
- Maintains a tree of association hypotheses across time
- Pruning strategies (N-scan-back, k-best) make it tractable
- See: [Multiple hypothesis tracking for multiple target tracking](https://www.semanticscholar.org/paper/Multiple-hypothesis-tracking-for-multiple-target-Blackman/71255ceae7c78200e9c37675b39c7d3436771e6f)

### Complexity

- **Time:** O(r * KF_cost) per track per frame, where r = number of models
- **Memory:** O(r * state_dim^2) per track (r covariance matrices)
- With r=4 models and state_dim=4-5, this is roughly 4x the current KF cost
- Very tractable for real-time tracking

### Pros/Cons for Dance Tracking

**Pros:**
- Naturally handles mode switching (CV ↔ stop ↔ turn) without lag
- Well-understood theory with proven convergence properties
- FilterPy already implements it -- minimal new code needed
- Graceful degradation: if one model is wrong, others compensate
- Model probabilities provide diagnostic info about dancer motion state

**Cons:**
- Requires choosing the model set a priori (can miss novel motion patterns)
- CT model needs EKF or UKF (current code uses linear KF)
- State dimensions must match across models (or use state augmentation with zero-padding)
- TPM tuning is somewhat ad-hoc without ground truth mode labels
- Does not learn from data -- motion models are still physics-based

### How to Integrate into UCMCTrack

**Approach: Replace `KalmanTracker` with `IMMTracker`**

```python
from filterpy.kalman import IMMEstimator, KalmanFilter

class IMMTracker:
    def __init__(self, y, R, wx, wy, vmax, w, h, dt=1/30):
        # Model 1: Constant Velocity
        cv = KalmanFilter(dim_x=4, dim_z=2)
        cv.F = np.array([[1,dt,0,0],[0,1,0,0],[0,0,1,dt],[0,0,0,1]])
        cv.H = np.array([[1,0,0,0],[0,0,1,0]])
        cv.Q = # standard CV process noise
        cv.R = R
        cv.x = np.array([[y[0]],[0],[y[1]],[0]])
        cv.P = np.diag([1, vmax**2/3, 1, vmax**2/3])
        
        # Model 2: Nearly-Stationary (CV with high damping)
        stop = KalmanFilter(dim_x=4, dim_z=2)
        # same structure but Q is 100x smaller
        
        # Model 3: Constant Acceleration (pad state to match dim_x)
        # Note: all filters must have same dim_x in FilterPy IMM
        # Option A: Use 6-state for all, zero-pad CV/Stop
        # Option B: Use separate 4-state CV and maneuver models
        
        # Transition matrix
        M = np.array([[0.7, 0.15, 0.15],
                       [0.2, 0.6,  0.2],
                       [0.15, 0.15, 0.7]])
        
        mu = np.array([0.5, 0.2, 0.3])
        
        self.imm = IMMEstimator([cv, stop, maneuver], mu, M)
        # ... same interface as KalmanTracker: predict(), update(), distance()
    
    def predict(self):
        self.imm.predict()
        return self.imm.x[:2]  # observed state
    
    def update(self, y, R):
        for f in self.imm.filters:
            f.R = R
        self.imm.update(y)
    
    def distance(self, y, R):
        # Use combined state and covariance for Mahalanobis distance
        diff = y - np.dot(H, self.imm.x)
        S = H @ self.imm.P @ H.T + R
        # ... same as current
```

**Key changes to `ucmc.py`:**
1. Import `IMMTracker` instead of `KalmanTracker`
2. No changes needed to data association -- `distance()` interface is the same
3. No changes needed to track lifecycle management

**Estimated effort:** 1-2 days. Most code reuses FilterPy.

---

## 2. Gaussian Process Motion Models

### Overview

Gaussian Process (GP) regression is a **non-parametric** Bayesian approach that learns the motion function directly from trajectory data, without assuming any specific dynamic model (CV, CA, etc.). The GP provides both a prediction and a calibrated uncertainty estimate.

**Key papers:**
- [Ellis & Ferryman - "Modelling Pedestrian Trajectories with Gaussian Processes"](https://www.robots.ox.ac.uk/~dre/docs/dre_poster.pdf)
- [Kim et al., 2011 - "Gaussian Process Regression Flow for Analysis of Motion Trajectories" (NVIDIA)](https://research.nvidia.com/sites/default/files/pubs/2011-11_Gaussian-Process-Regression/gprf_iccv2011.pdf)
- [Multi-Maneuvering Target Tracking Based on a Gaussian Process (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11597941/)
- [Online Sparse GP Regression for Trajectory Modeling](https://www.ida.liu.se/divisions/aiics/publications/FUSION-2015-Online-Sparse-Gaussian.pdf)

**Implementations:**
- [scikit-learn GP](https://scikit-learn.org/stable/modules/gaussian_process.html)
- [GPyTorch](https://gpytorch.ai/) -- scalable GP with GPU support
- [GPflow](https://www.gpflow.org/) -- TensorFlow-based GP

### Mathematical Formulation

#### GP Regression Basics

A GP defines a distribution over functions:

```
f(x) ~ GP(m(x), k(x, x'))
```

where `m(x)` is the mean function and `k(x, x')` is the kernel (covariance) function.

Given training data `X = [x_1, ..., x_n]` with outputs `y = [y_1, ..., y_n]`, the predictive distribution at a new input `x*` is:

```
p(f* | X, y, x*) = N(mu*, sigma*^2)

mu* = k*^T @ K^(-1) @ y
sigma*^2 = k(x*, x*) - k*^T @ K^(-1) @ k*
```

where:
- `K` is the n x n kernel matrix, `K_ij = k(x_i, x_j)`
- `k*` is the n x 1 vector, `k*_i = k(x_i, x*)`

#### For Trajectory Prediction

The motion model learns the mapping from current state to next-state delta:

```
Training data: {(s_t, delta_t)}  where delta_t = s_{t+1} - s_t
Input: s_t = [x, vx, y, vy]  (current state)
Output: delta_t = [dx, dvx, dy, dvy]  (state change)

Prediction: s_{t+1} = s_t + GP_mean(s_t)
Uncertainty: P_{t+1} = GP_var(s_t)
```

Separate GPs can be trained for each output dimension, or a multi-output GP can be used.

### Kernel Selection

| Kernel | Formula | Properties | Dance Suitability |
|--------|---------|------------|-------------------|
| **RBF (Squared Exponential)** | `sigma_f^2 * exp(-||x-x'||^2 / (2*l^2))` | Infinitely smooth | Good for smooth trajectories, over-smooths sharp turns |
| **Matern 3/2** | `sigma_f^2 * (1 + sqrt(3)*r/l) * exp(-sqrt(3)*r/l)` | Once-differentiable | Better for abrupt direction changes |
| **Matern 5/2** | `sigma_f^2 * (1 + sqrt(5)*r/l + 5*r^2/(3*l^2)) * exp(-sqrt(5)*r/l)` | Twice-differentiable | Good balance of smoothness and flexibility |
| **Periodic** | `sigma_f^2 * exp(-2*sin^2(pi*||x-x'||/p) / l^2)` | Captures periodicity | Excellent for repetitive dance patterns |
| **RBF + Periodic** | Sum or product of above | Combines properties | **Best for dance**: captures both periodic patterns and aperiodic transitions |

**Recommended kernel for dance:**
```python
# Composite kernel: periodic component + smooth component + noise
kernel = (
    ConstantKernel() * ExpSineSquared(length_scale=1.0, periodicity=30.0)  # periodic dance
    + ConstantKernel() * Matern(length_scale=5.0, nu=1.5)  # non-periodic transitions
    + WhiteKernel(noise_level=0.1)  # observation noise
)
```

### Online GP Updates for Real-Time Tracking

Full GP regression is **O(n^3)** in the number of training points, making it impractical for online tracking. Solutions:

#### Sparse GP with Inducing Points (FITC/PITC)

- Use m << n inducing points to approximate the full GP
- **Complexity:** O(n * m^2) for batch, **O(m^2) per new observation** for online updates
- Memory: O(m^2)
- The FITC approximation adds a heteroscedastic noise correction: `diag(K_ff - Q_ff)`

```
# FITC approximation
Q_ff = K_fu @ K_uu^(-1) @ K_uf
Lambda = diag(K_ff - Q_ff)
mu* = K_*u @ (K_uu + K_uf @ Lambda^(-1) @ K_fu)^(-1) @ K_uf @ Lambda^(-1) @ y
```

#### Sliding Window GP

- Only use the last W observations as training data
- **Complexity:** O(W^3) per prediction
- W=20-30 frames captures relevant motion history
- Simple to implement, no special sparse approximation needed

### Algorithm Pseudocode

```
class GPMotionModel:
    def __init__(self, kernel, window_size=30):
        self.kernel = kernel
        self.W = window_size
        self.history_X = []  # input states
        self.history_y = []  # state deltas
    
    def update(self, state_prev, state_curr):
        delta = state_curr - state_prev
        self.history_X.append(state_prev)
        self.history_y.append(delta)
        # Keep only last W points
        if len(self.history_X) > self.W:
            self.history_X.pop(0)
            self.history_y.pop(0)
    
    def predict(self, state_curr):
        if len(self.history_X) < 3:
            # Fall back to constant velocity
            return state_curr + [0, 0, 0, 0], large_uncertainty
        
        X = np.array(self.history_X)
        y = np.array(self.history_y)
        
        # Compute kernel matrices
        K = self.kernel(X, X) + sigma_n^2 * I
        k_star = self.kernel(X, state_curr.reshape(1,-1))
        
        # GP prediction
        alpha = solve(K, y)  # K^(-1) @ y
        mu = k_star.T @ alpha
        
        v = solve(K, k_star)  # K^(-1) @ k_star
        sigma2 = self.kernel(state_curr, state_curr) - k_star.T @ v
        
        predicted_state = state_curr + mu
        uncertainty = sigma2  # use as process noise
        
        return predicted_state, uncertainty
```

### Complexity

- **Sliding window GP:** O(W^3) per track per frame, W=30 -> ~27,000 operations
- **Sparse GP (FITC):** O(m^2) per online update, m=15-20 inducing points
- **Memory:** O(W * state_dim) per track for sliding window
- Kernel hyperparameter optimization: O(n^3) but done infrequently (every N frames)

### Pros/Cons for Dance Tracking

**Pros:**
- **No predefined motion model** -- learns arbitrary non-linear dynamics from data
- Naturally handles direction reversals without lag (if recent history captures the pattern)
- Provides calibrated uncertainty -- wider uncertainty during novel motions
- Composite kernels can capture periodicity in repetitive dance moves
- Can be personalized per-track (each dancer gets their own GP)

**Cons:**
- O(W^3) is slower than Kalman filter O(state_dim^3)
- Requires a few frames of history before making good predictions (cold start)
- Kernel selection and hyperparameter tuning is non-trivial
- Does not generalize across tracks -- each track learns independently
- No principled way to handle missed detections (coasting) without a dynamics model

### How to Integrate into UCMCTrack

**Approach: Hybrid GP-KF tracker**

Use the Kalman filter for the first N frames (cold start), then switch to GP predictions once enough history accumulates. Use GP uncertainty as the process noise for a KF wrapper.

```python
class GPKalmanTracker:
    def __init__(self, y, R, wx, wy, vmax, w, h, dt=1/30):
        self.kf = KalmanTracker(y, R, wx, wy, vmax, w, h, dt)
        self.gp = GPMotionModel(kernel=Matern32() + Periodic(), window_size=30)
        self.history = []
        self.min_history = 5
    
    def predict(self):
        if len(self.history) >= self.min_history:
            state = self.kf.get_state().flatten()
            pred_state, uncertainty = self.gp.predict(state)
            # Override KF prediction with GP prediction
            self.kf.kf.x = pred_state.reshape(-1, 1)
            # Use GP uncertainty as process noise
            self.kf.kf.Q = np.diag(uncertainty.flatten()) 
        return self.kf.predict()
    
    def update(self, y, R):
        state_before = self.kf.get_state().flatten().copy()
        self.kf.update(y, R)
        state_after = self.kf.get_state().flatten()
        self.gp.update(state_before, state_after)
        self.history.append(state_after)
```

**Key changes to `ucmc.py`:** Same as IMM -- swap tracker class, interface unchanged.

**Estimated effort:** 2-3 days. Need to implement GP prediction or use scikit-learn/GPyTorch.

---

## 3. Neural Motion Models (Bbox-Only, No Images)

### 3.1 Social LSTM

**Paper:** [Alahi et al., CVPR 2016 - "Social LSTM: Human Trajectory Prediction in Crowded Spaces"](https://cvgl.stanford.edu/papers/CVPR16_Social_LSTM.pdf)

#### Architecture

Each pedestrian/object gets its own LSTM. At each time step:

1. **Coordinate Embedding:** Map position `(x_t, y_t)` to a fixed-size vector via a linear embedding layer:
   ```
   e_t^i = phi(x_t^i, y_t^i; W_e)  -- linear layer, W_e is shared across all agents
   ```

2. **Social Pooling:** Pool the hidden states of neighboring LSTMs. For agent i at time t, construct a spatial grid (e.g., 8x8) centered on agent i. For each neighboring agent j within a distance threshold, place `h_t^j` into the grid cell corresponding to j's relative position. Sum pool within each cell, then flatten:
   ```
   H_t^i(m, n) = sum_{j in N_i} 1[j in cell(m,n)] * h_{t-1}^j
   
   a_t^i = phi_pool(H_t^i; W_p)  -- linear layer on flattened grid
   ```

3. **LSTM Update:** Concatenate embedding and social pooling vector as LSTM input:
   ```
   LSTM input = concat(e_t^i, a_t^i)
   
   h_t^i = LSTM(h_{t-1}^i, input_t^i)
   ```

4. **Position Prediction:** Decode hidden state to predicted position (as bivariate Gaussian parameters):
   ```
   (mu_x, mu_y, sigma_x, sigma_y, rho) = W_out @ h_t^i
   ```

#### Loss Function

Negative log-likelihood of the ground truth under the predicted bivariate Gaussian:

```
L = -sum_t sum_i log P(x_t^i, y_t^i | mu_x, mu_y, sigma_x, sigma_y, rho)

P(x,y) = (1 / (2*pi*sigma_x*sigma_y*sqrt(1-rho^2))) * 
          exp(-z / (2*(1-rho^2)))

z = (x-mu_x)^2/sigma_x^2 + (y-mu_y)^2/sigma_y^2 - 2*rho*(x-mu_x)*(y-mu_y)/(sigma_x*sigma_y)
```

#### Complexity
- O(N^2) per frame for social pooling (N = number of agents)
- LSTM itself is O(hidden_dim^2) per agent per step
- Typical: hidden_dim=128, embedding_dim=64

### 3.2 Social GAN

**Paper:** [Gupta et al., CVPR 2018 - "Social GAN: Socially Acceptable Trajectories with Generative Adversarial Networks"](https://openaccess.thecvf.com/content_cvpr_2018/papers/Gupta_Social_GAN_Socially_CVPR_2018_paper.pdf)

#### Architecture

**Generator:**
- **Encoder:** LSTM processes observed trajectory (e.g., 8 steps)
- **Pooling Module:** Social pooling (improved over Social LSTM -- pools all agents, not just neighbors)
- **Decoder:** LSTM generates future trajectory (e.g., 12 steps), conditioned on encoder hidden state + noise vector z ~ N(0, I)

**Discriminator:**
- Separate LSTM encodes the entire trajectory (observed + predicted)
- MLP classifier outputs real/fake probability

#### Variety Loss

Key innovation -- encourages diverse predictions:

```
L_variety = min_k ||Y_gt - Y_hat_k||_2

where k = 1, ..., K are K samples from the generator (typically K=20)
```

The generator is trained to minimize the L2 distance of its BEST sample to ground truth, encouraging it to cover the multi-modal distribution.

**Total Generator Loss:**
```
L_G = L_adversarial + lambda * L_variety
```

#### Complexity
- Training: O(K * N * T * hidden_dim^2) per batch -- expensive due to K samples
- Inference: Generate K samples, can use best-of-K or all K for multi-modal prediction

### 3.3 Trajectron++

**Paper:** [Salzmann et al., ECCV 2020 - "Trajectron++: Dynamically-Feasible Trajectory Forecasting with Heterogeneous Data"](https://arxiv.org/abs/2001.03093)

**Code:** [GitHub - StanfordASL/Trajectron-plus-plus](https://github.com/StanfordASL/Trajectron-plus-plus)

#### Architecture

A graph-structured CVAE with these components:

1. **Spatiotemporal Graph:** Nodes = agents, edges = interactions. Dynamic graph updated per frame based on agent proximity.

2. **History Encoder:** Bi-directional GRU encodes each agent's past trajectory:
   ```
   h_enc = BiGRU(e_1, e_2, ..., e_T_obs)
   ```

3. **Interaction Encoder:** Edge features from graph neighbors are aggregated:
   ```
   h_edge = sum_{j in N(i)} MLP(h_enc^j, relative_pos(i,j))
   ```

4. **CVAE Latent Variable:**
   - **Prior:** `p(z | x_past) = N(mu_prior, sigma_prior)` computed from encoder
   - **Posterior (training only):** `q(z | x_past, x_future) = N(mu_post, sigma_post)` computed from encoder + future trajectory encoder

5. **Decoder:** GRU-based, conditioned on z and encoder output:
   ```
   p(x_future | z, x_past) = GRU_decoder(z, h_enc, h_edge)
   ```
   Output is GMM parameters at each future timestep.

6. **Dynamics Integration:** Optionally integrates unicycle/bicycle dynamics model to ensure dynamically feasible trajectories.

#### Training Objective (ELBO)

```
L = E_q[log p(x_future | z, x_past)] - beta * KL(q(z|x_past, x_future) || p(z|x_past))
```

#### Complexity
- O(N^2) for graph construction
- O(N * T * hidden_dim^2) for GRU encoding/decoding
- Inference: sample z multiple times for multi-modal predictions

### 3.4 AgentFormer

**Paper:** [Yuan & Weng, ICCV 2021 - "AgentFormer: Agent-Aware Transformers for Socio-Temporal Multi-Agent Forecasting"](https://arxiv.org/abs/2103.14023)

**Code:** [GitHub - Khrylx/AgentFormer](https://github.com/Khrylx/AgentFormer)

#### Architecture

A transformer-based CVAE that jointly models time and social dimensions:

1. **Sequence Representation:** Flatten all agent trajectories across time into a single sequence:
   ```
   S = [s_1^1, s_1^2, ..., s_1^N, s_2^1, ..., s_T^N]
   ```
   where `s_t^i` is the position of agent i at time t.

2. **Agent-Aware Attention:** Modified transformer attention that distinguishes self-agent from other agents:
   ```
   Attention(Q, K, V) with mask:
   - Self-agent pairs: use one set of learned attention weights
   - Cross-agent pairs: use a different set of learned attention weights
   ```
   This allows the model to weight temporal self-attention differently from social cross-attention.

3. **CVAE Structure:**
   - Encoder: Transformer processes observed sequence + future sequence -> latent z
   - Decoder: Autoregressive transformer, generates one timestep at a time
   ```
   x_{t+1}^i = Transformer_decoder(x_{1:t}, z, context)
   ```

4. **Training Objective:**
   ```
   L = E_q[log p(x_future | z, x_past)] - KL(q(z|x_past, x_future) || p(z|x_past))
   ```

#### Complexity
- O((N*T)^2) for self-attention over the flattened sequence -- quadratic in agents x timesteps
- Autoregressive decoding: T_future forward passes

### 3.5 PECNet

**Paper:** [Mangalam et al., ECCV 2020 - "It Is Not the Journey but the Destination: Endpoint Conditioned Trajectory Prediction"](https://arxiv.org/abs/2004.02025)

**Code:** [GitHub - HarshayuGirase/PECNet](https://github.com/HarshayuGirase/PECNet)

#### Architecture

Two-stage approach:

1. **Endpoint Prediction (CVAE):**
   - Encode observed trajectory with MLP
   - CVAE generates distribution over possible endpoints (final position at prediction horizon)
   ```
   z ~ q(z | x_past, endpoint_gt)  [training]
   z ~ p(z | x_past)              [inference]
   endpoint_pred = MLP_decode(z, h_past)
   ```

2. **Social Pooling + Trajectory Generation:**
   - Non-local social pooling with self-attention across agents
   - Conditioned on predicted endpoint, generate intermediate trajectory:
   ```
   trajectory = MLP(h_past, endpoint_pred, social_context)
   ```

#### Key Insight
Predicting the endpoint first constrains the trajectory, making the middle portion easier to predict. This is relevant for dance where the dancer may be heading to a specific position.

#### Complexity
- O(N^2) for social attention
- MLP-based: O(hidden_dim^2) per agent -- fast at inference

### Pros/Cons of Neural Motion Models for Dance Tracking

**Pros:**
- Can learn complex non-linear motion patterns from data
- Social pooling captures inter-dancer interactions (formation keeping, collision avoidance)
- Multi-modal predictions handle uncertainty in future motion
- Can be pre-trained on DanceTrack training set

**Cons:**
- **Require training data** -- need ground truth trajectories for supervised learning
- Operate on **trajectory snippets** (8 observed -> 12 predicted), not recursive single-step prediction
- Computationally much heavier than Kalman filter at inference
- Social models assume **all agents are visible** -- problematic with missed detections
- Models are trained with **position-only** inputs -- need adaptation for bbox (cx, cy, w, h)
- May not generalize well to unseen dance styles

### How to Integrate into UCMCTrack

**Approach A: Neural motion predictor as drop-in replacement for KF predict step**

Train a small LSTM/GRU on DanceTrack training set to predict single-step state transitions:

```python
class NeuralMotionPredictor:
    def __init__(self, model_path):
        self.model = load_model(model_path)  # trained LSTM
        self.history = deque(maxlen=8)
    
    def predict(self, state):
        self.history.append(state)
        if len(self.history) < 3:
            return linear_extrapolation(state)
        
        input_seq = torch.tensor(list(self.history)).unsqueeze(0)
        with torch.no_grad():
            pred_delta = self.model(input_seq)
        
        next_state = state + pred_delta.numpy()
        return next_state
```

**Approach B: Multi-step prediction for coasted tracks**

When a track loses detections, use a trajectory prediction model to extrapolate multiple frames ahead instead of the KF's single-step predict:

```python
def coast_track(self, tracker, num_frames=5):
    if isinstance(tracker.motion, NeuralPredictor):
        # Generate multi-step trajectory
        future_states = tracker.motion.predict_multi(tracker.history, num_frames)
        # Use predicted positions for matching with future detections
        tracker.predicted_positions = future_states
```

**Approach C: Use neural model predictions as pseudo-measurements**

Keep the Kalman filter but feed neural model predictions as additional measurements with higher noise:

```python
# Standard KF predict
kf.predict()

# Neural model prediction as soft constraint
if neural_predictor.ready():
    neural_pred = neural_predictor.predict(state_history)
    R_neural = np.eye(2) * 50.0  # high uncertainty
    kf.update(neural_pred, R_neural)
```

**Estimated effort:** 1-2 weeks (training + integration). Need DanceTrack GT trajectories for training.

---

## 4. Neural ODE for Trajectory

### Overview

Neural ODEs model continuous-time dynamics by parameterizing the derivative of the hidden state with a neural network:

```
dh/dt = f_theta(h(t), t)
```

Instead of discrete RNN steps, the trajectory evolves continuously and can be evaluated at arbitrary time points.

**Key papers:**
- [Chen et al., NeurIPS 2018 - "Neural Ordinary Differential Equations"](https://paperswithcode.com/paper/neural-ordinary-differential-equations)
- [Rubanova et al., NeurIPS 2019 - "Latent ODEs for Irregularly-Sampled Time Series"](https://arxiv.org/abs/1907.03907)
- [Continuous Dynamic Modeling via Neural ODEs for Popularity Trajectory Prediction (2024)](https://arxiv.org/abs/2410.18742)

**Implementations:**
- [torchdiffeq (PyTorch)](https://github.com/rtqichen/torchdiffeq) -- standard library for Neural ODEs
- [torchdyn](https://torchdyn.readthedocs.io/en/latest/) -- higher-level Neural ODE library

### Mathematical Formulation

#### Standard Neural ODE

Given an initial state `h(t_0)`, the state at time `t_1` is:

```
h(t_1) = h(t_0) + integral_{t_0}^{t_1} f_theta(h(t), t) dt
```

In practice, solved numerically:

```python
h_t1 = odeint(f_theta, h_t0, t=[t0, t1], method='dopri5')
```

where `f_theta` is a neural network:

```python
class ODEFunc(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, hidden_dim),
        )
    
    def forward(self, t, h):
        return self.net(h)
```

#### Adjoint Method for Training

The key computational advantage: **O(1) memory** during backpropagation, regardless of the number of ODE solver steps.

Instead of backpropagating through all solver steps (which requires storing all intermediate states), define the adjoint state:

```
a(t) = dL/dh(t)
```

The adjoint satisfies its own ODE going backward in time:

```
da/dt = -a(t)^T @ (df_theta/dh)

dL/d_theta = -integral_{t_1}^{t_0} a(t)^T @ (df_theta/d_theta) dt
```

Both the forward and adjoint ODEs are solved with the same numerical solver.

#### Latent ODE Model

The Latent ODE combines an encoder, a Neural ODE in latent space, and a decoder:

1. **Encoder:** ODE-RNN (or standard GRU) processes observed trajectory backward in time to produce initial latent state:
   ```
   Observed: (x_1, t_1), (x_2, t_2), ..., (x_T, t_T)
   h_0 = ODE_RNN_encoder(observations)
   z_0 ~ q(z_0 | h_0) = N(mu_encoder(h_0), sigma_encoder(h_0))
   ```

2. **Latent dynamics:** Neural ODE evolves z_0 forward to arbitrary times:
   ```
   z(t) = z_0 + integral_0^t f_theta(z(s), s) ds
   ```

3. **Decoder:** Maps latent state to observation space:
   ```
   x_hat(t) = g_phi(z(t))
   ```

4. **Training (VAE-style):**
   ```
   L = E_q[sum_t log p(x_t | z(t))] - KL(q(z_0 | observations) || p(z_0))
   ```

### Application to Bbox Tracking

The state is `h = [cx, cy, w, h, vcx, vcy, vw, vh]` (center, size, and velocities).

```python
class TrajectoryNeuralODE(nn.Module):
    def __init__(self, state_dim=8, latent_dim=32):
        super().__init__()
        self.encoder = nn.GRU(state_dim, 64, batch_first=True)
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_sigma = nn.Linear(64, latent_dim)
        self.ode_func = ODEFunc(latent_dim)
        self.decoder = nn.Linear(latent_dim, state_dim)
    
    def forward(self, obs_traj, pred_times):
        # Encode observed trajectory
        _, h_n = self.encoder(obs_traj)
        mu, log_sigma = self.fc_mu(h_n), self.fc_sigma(h_n)
        z_0 = mu + torch.randn_like(mu) * torch.exp(log_sigma)
        
        # Solve ODE forward to prediction times
        z_t = odeint(self.ode_func, z_0.squeeze(0), pred_times)
        
        # Decode to observation space
        x_pred = self.decoder(z_t)
        return x_pred, mu, log_sigma
```

### Algorithm Pseudocode

```
function NeuralODE_Predict(trajectory_history, pred_horizon, dt):
    # trajectory_history: list of [cx, cy, w, h] for past T frames
    
    # 1. Encode history into latent state
    obs = tensor(trajectory_history)  # [T, 4]
    z_0 = encoder(obs)                # [latent_dim]
    
    # 2. Define prediction times
    times = [0, dt, 2*dt, ..., pred_horizon*dt]
    
    # 3. Solve ODE
    z_trajectory = odeint(f_theta, z_0, times)  # [pred_horizon+1, latent_dim]
    
    # 4. Decode predictions
    predictions = decoder(z_trajectory)  # [pred_horizon+1, 4]
    
    return predictions[1:]  # exclude t=0
```

### Complexity

- **Forward pass:** O(N_steps * hidden_dim^2) where N_steps depends on the adaptive solver
  - Dopri5 (default): typically 20-50 function evaluations for smooth dynamics
  - For 30fps video with dt=1/30s, this is manageable
- **Backward pass (adjoint):** O(1) memory, same time complexity as forward
- **Training:** Slower than RNN due to ODE solver overhead
- **Inference:** Comparable to small RNN (latent_dim=32, 2 hidden layers of 128)

### Pros/Cons for Dance Tracking

**Pros:**
- **Continuous time** -- naturally handles variable frame rates, dropped frames
- Produces smooth, physically plausible trajectories
- O(1) memory training via adjoint method
- Can predict at arbitrary time points (useful for interpolation during occlusion)
- Latent ODE provides uncertainty through the VAE framework

**Cons:**
- ODE solver adds overhead compared to single matrix multiply in KF
- Adaptive solvers can be slow for stiff dynamics (rapid direction changes)
- Training requires careful tuning of ODE solver tolerances
- Less interpretable than KF -- hard to diagnose prediction failures
- Requires training data (DanceTrack GT trajectories)
- Not natively designed for multi-agent interaction (need to add social component)

### How to Integrate into UCMCTrack

**Approach: Latent ODE as motion predictor with KF as backup**

```python
class NeuralODETracker:
    def __init__(self, y, R, wx, wy, vmax, w, h, dt=1/30):
        self.kf = KalmanTracker(y, R, wx, wy, vmax, w, h, dt)
        self.model = load_pretrained_latent_ode()
        self.history = deque(maxlen=20)
        self.dt = dt
    
    def predict(self):
        if len(self.history) >= 5:
            obs = torch.tensor(list(self.history)).unsqueeze(0)
            with torch.no_grad():
                pred, _ = self.model(obs, torch.tensor([0, self.dt]))
            predicted_pos = pred[0, -1, :2].numpy()  # cx, cy at next frame
            
            # Use Neural ODE prediction but let KF handle uncertainty
            self.kf.kf.x[0] = predicted_pos[0]
            self.kf.kf.x[2] = predicted_pos[1]
        
        return self.kf.predict()
    
    def update(self, y, R):
        self.kf.update(y, R)
        state = self.kf.get_state().flatten()
        self.history.append([state[0], state[2]])  # cx, cy
```

**Estimated effort:** 1-2 weeks (model design + training + integration).

---

## 5. Recurrent Motion Models

### Overview

LSTM/GRU networks can learn temporal patterns in single-track trajectories for prediction. This is the simplest neural approach -- no social interaction, no ODE solvers, just a sequence model per track.

**Key papers:**
- [Park et al., 2018 - "Sequence-to-Sequence Prediction of Vehicle Trajectory via LSTM Encoder-Decoder Architecture"](https://arxiv.org/abs/1802.06338)
- [Multi-object Tracking with LSTM (2021)](https://dl.acm.org/doi/10.1145/3447587.3447607)
- [MALS-Net: Multi-Head Attention-Based LSTM Sequence-to-Sequence Network](https://pmc.ncbi.nlm.nih.gov/articles/PMC9824267/)
- [Keras LSTM Trajectory Prediction](https://github.com/MarlonCajamarca/Keras-LSTM-Trajectory-Prediction)

### Mathematical Formulation

#### Standard LSTM Cell

```
f_t = sigma(W_f @ [h_{t-1}, x_t] + b_f)       # forget gate
i_t = sigma(W_i @ [h_{t-1}, x_t] + b_i)       # input gate
c_tilde = tanh(W_c @ [h_{t-1}, x_t] + b_c)    # candidate cell
c_t = f_t * c_{t-1} + i_t * c_tilde            # cell state
o_t = sigma(W_o @ [h_{t-1}, x_t] + b_o)       # output gate
h_t = o_t * tanh(c_t)                           # hidden state
```

#### GRU Cell (Simpler Alternative)

```
z_t = sigma(W_z @ [h_{t-1}, x_t] + b_z)       # update gate
r_t = sigma(W_r @ [h_{t-1}, x_t] + b_r)       # reset gate
h_tilde = tanh(W_h @ [r_t * h_{t-1}, x_t] + b_h)  # candidate
h_t = (1 - z_t) * h_{t-1} + z_t * h_tilde     # hidden state
```

#### Single-Track Trajectory Predictor

```
Input: [s_{t-T+1}, ..., s_t]  where s_t = [cx, cy, w, h] or [cx, cy, vx, vy]
Output: s_{t+1} (single-step) or [s_{t+1}, ..., s_{t+H}] (multi-step)
```

**Architecture:**
```
Input Embedding:  e_t = ReLU(W_emb @ s_t + b_emb)   [state_dim -> emb_dim]
Encoder GRU:      h_t = GRU(h_{t-1}, e_t)            [emb_dim -> hidden_dim]
Output Layer:     s_{t+1} = W_out @ h_t + b_out      [hidden_dim -> state_dim]
```

Typical dimensions: emb_dim=32, hidden_dim=128.

### Sequence-to-Sequence for Multi-Step Prediction

```
Encoder:
    for t in range(T_obs):
        e_t = embed(s_t)
        h_t = GRU_encoder(h_{t-1}, e_t)
    context = h_T  # final encoder hidden state

Decoder:
    h_dec = context
    s_pred = s_T  # last observed state
    predictions = []
    for t in range(T_pred):
        e_t = embed(s_pred)
        h_dec = GRU_decoder(h_dec, e_t)
        s_pred = W_out @ h_dec + b_out
        predictions.append(s_pred)
```

### Attention Mechanism for Trajectory Forecasting

**Bahdanau-style attention** over encoder hidden states:

```
# At decoder step t:
alpha_ij = softmax(v^T @ tanh(W_a @ h_enc_j + U_a @ h_dec_t))  # attention weights
context_t = sum_j(alpha_ij * h_enc_j)                            # context vector
h_dec_t = GRU(h_dec_{t-1}, [e_t; context_t])                     # attend + decode
```

This allows the decoder to "look back" at specific past timesteps. Useful when future motion repeats a past pattern (as in periodic dance moves).

**Multi-head attention** (transformer-style):

```
Q = W_Q @ h_dec, K = W_K @ H_enc, V = W_V @ H_enc
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

### Training Details

**Loss function:** MSE or smooth-L1 on predicted positions:

```
L = (1/T_pred) * sum_{t=1}^{T_pred} ||s_{t+T_obs} - s_hat_{t+T_obs}||^2
```

**For probabilistic output:** Predict Gaussian parameters (mu, sigma) and use NLL loss:

```
L = (1/T_pred) * sum_t [log(sigma_t) + (s_t - mu_t)^2 / (2 * sigma_t^2)]
```

**Training data from DanceTrack:**
- Extract bbox center trajectories from GT annotations
- Create sliding windows: 8 observed frames -> predict 1-12 future frames
- Augment with: speed perturbation, slight spatial jitter, reversed sequences

### Algorithm Pseudocode

```python
class LSTMMotionPredictor(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, num_layers=2):
        super().__init__()
        self.embed = nn.Linear(input_dim, 32)
        self.lstm = nn.LSTM(32, hidden_dim, num_layers, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, input_dim)
        self.fc_sigma = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, obs_seq):
        # obs_seq: [batch, T_obs, input_dim]
        e = F.relu(self.embed(obs_seq))
        output, (h_n, c_n) = self.lstm(e)
        
        # Single-step prediction from last hidden state
        mu = self.fc_mu(output[:, -1, :])
        log_sigma = self.fc_sigma(output[:, -1, :])
        
        return mu, log_sigma  # predicted delta and uncertainty
    
    def predict_multistep(self, obs_seq, steps=5):
        predictions = []
        h, c = None, None
        
        # Encode observed sequence
        e = F.relu(self.embed(obs_seq))
        output, (h, c) = self.lstm(e)
        last_state = obs_seq[:, -1, :]
        
        # Autoregressive decoding
        for _ in range(steps):
            e_t = F.relu(self.embed(last_state.unsqueeze(1)))
            output, (h, c) = self.lstm(e_t, (h, c))
            delta = self.fc_mu(output[:, -1, :])
            last_state = last_state + delta
            predictions.append(last_state)
        
        return torch.stack(predictions, dim=1)
```

### Complexity

- **Training:** O(T * hidden_dim^2 * num_layers) per sequence
- **Inference (single step):** O(hidden_dim^2) ~= 16,384 ops for hidden_dim=128
- **Memory per track:** O(num_layers * hidden_dim) for LSTM state ~= 1KB
- Very fast -- comparable to a small matrix multiply

### Pros/Cons for Dance Tracking

**Pros:**
- Very fast inference -- only ~10x slower than Kalman filter
- Can learn complex temporal patterns (acceleration, deceleration, rhythm)
- LSTM/GRU state acts as a "memory" of recent motion style
- Attention mechanism can capture periodic patterns in dance
- Easy to train on DanceTrack GT data
- Probabilistic output provides uncertainty for gating

**Cons:**
- Single-track model -- no multi-agent interaction (simpler but misses formations)
- Autoregressive multi-step prediction accumulates error
- Requires training data and careful validation
- No physical constraints -- can predict impossible motions
- LSTM hidden state may not adapt fast enough to sudden direction reversals
- Teacher forcing during training vs. autoregressive at inference causes distribution shift

### How to Integrate into UCMCTrack

**Approach: LSTM as single-step predictor replacing KF predict**

This is the most practical approach -- keep the KF update step for measurement incorporation, but use an LSTM for the predict step.

```python
class LSTMKalmanTracker:
    def __init__(self, y, R, wx, wy, vmax, w, h, dt=1/30):
        self.kf = KalmanTracker(y, R, wx, wy, vmax, w, h, dt)
        self.lstm = load_pretrained_lstm_predictor()
        self.history = deque(maxlen=10)
        self.lstm_h = None  # persistent LSTM hidden state
        self.min_history = 3
    
    def predict(self):
        state = self.kf.get_state().flatten()
        self.history.append(state)
        
        if len(self.history) >= self.min_history:
            # LSTM prediction
            input_seq = torch.tensor(list(self.history)).unsqueeze(0).float()
            with torch.no_grad():
                delta_mu, delta_log_sigma, self.lstm_h = self.lstm(
                    input_seq, self.lstm_h)
            
            # Use LSTM prediction as KF state
            predicted = state + delta_mu.numpy().flatten()
            self.kf.kf.x = predicted.reshape(-1, 1)
            
            # Use LSTM uncertainty as process noise
            sigma = np.exp(delta_log_sigma.numpy().flatten())
            self.kf.kf.Q = np.diag(sigma ** 2)
        
        return self.kf.predict()
    
    def update(self, y, R):
        self.kf.update(y, R)
```

**Training pipeline:**
```python
# Extract trajectories from DanceTrack train split
trajectories = extract_gt_trajectories('data/dancetrack/train')

# Create training pairs: input = 8 frames, target = next frame delta
dataset = SlidingWindowDataset(trajectories, window=8, predict=1)

# Train with NLL loss for probabilistic output
model = LSTMMotionPredictor(input_dim=4, hidden_dim=128)
optimizer = Adam(model.parameters(), lr=1e-3)

for epoch in range(100):
    for obs, target_delta in dataloader:
        mu, log_sigma = model(obs)
        loss = gaussian_nll_loss(mu, target_delta, log_sigma.exp())
        loss.backward()
        optimizer.step()
```

**Estimated effort:** 3-5 days (training script + integration + tuning).

---

## Comparison Summary

| Model | Complexity (per track/frame) | Training Required | Handles Non-linear | Uncertainty | Implementation Effort |
|-------|------------------------------|-------------------|--------------------|-------------|----------------------|
| **CV Kalman (current)** | O(n^2), n=4 | No | No | Yes (Gaussian) | Baseline |
| **IMM Filter** | O(r * n^2), r=3-4 | No (tune TPM) | Yes (model set) | Yes (mixture) | 1-2 days |
| **Gaussian Process** | O(W^3), W=30 | No (kernel tuning) | Yes (non-parametric) | Yes (calibrated) | 2-3 days |
| **LSTM/GRU** | O(h^2), h=128 | Yes (DanceTrack GT) | Yes (learned) | Optional | 3-5 days |
| **Neural ODE** | O(S * h^2), S=steps | Yes (DanceTrack GT) | Yes (continuous) | Yes (latent) | 1-2 weeks |
| **Social LSTM** | O(N^2 + h^2) | Yes | Yes + social | Optional | 1-2 weeks |
| **Trajectron++** | O(N^2 + T*h^2) | Yes | Yes + social + dynamics | Yes (CVAE) | 2-3 weeks |
| **AgentFormer** | O((NT)^2) | Yes | Yes + social | Yes (CVAE) | 2-3 weeks |

## Recommended Priority for UCMCTrack Experiments

1. **IMM Filter (highest priority)** -- Easiest to implement using existing FilterPy dependency. CV+Stop+CT model set directly addresses the three main dance motion modes. Expected to give immediate improvement on direction reversals where the current CV model lags. Try this first.

2. **LSTM/GRU single-step predictor** -- Train on DanceTrack GT, use as KF predict replacement. The fastest neural approach with minimal overhead. Can learn dance-specific motion patterns. Second priority.

3. **Gaussian Process (sliding window)** -- Good middle ground between physics-based and learned. Periodic kernel is uniquely suited for repetitive dance patterns. Worth trying if IMM alone is insufficient.

4. **Neural ODE** -- Elegant continuous-time formulation, but complex to train and debug. Try after LSTM if continuous-time properties are needed (e.g., variable frame rate).

5. **Social models (Trajectron++, AgentFormer)** -- Only worthwhile if dancer-dancer interactions are a significant source of tracking errors. High implementation cost. Lower priority for motion-only tracking.
