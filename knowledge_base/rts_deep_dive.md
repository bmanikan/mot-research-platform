# RTS Smoother Deep Dive: Complete Implementation Guide for MOT

## Table of Contents
1. [Standard RTS Smoother](#1-standard-rts-smoother)
2. [RTS Variants](#2-rts-variants)
3. [Application to MOT Post-Processing](#3-application-to-mot-post-processing)
4. [FilterPy Implementation](#4-filterpy-implementation)
5. [Integration Strategies for UCMCTrack](#5-integration-strategies-for-ucmctrack)
6. [Potential Issues](#6-potential-issues)

---

## 1. Standard RTS Smoother

### 1.1 Bayesian Derivation

The Rauch-Tung-Striebel (RTS) smoother (1965) solves the **fixed-interval smoothing** problem: given a complete sequence of observations z_{1:T}, compute the optimal state estimate at each time step k using ALL observations (past and future).

**Problem statement**: Compute p(x_k | z_{1:T}) for k = 1, ..., T.

The key Bayesian identity is:

```
p(x_k | z_{1:T}) = p(x_k | z_{1:k}) * integral[ p(x_{k+1} | x_k) * p(x_{k+1} | z_{1:T}) / p(x_{k+1} | z_{1:k}) dx_{k+1} ]
```

This factors the smoothing distribution into:
- **Forward term**: p(x_k | z_{1:k}) -- the Kalman filter posterior
- **Backward recursion**: incorporates future information p(x_{k+1} | z_{1:T})

For linear-Gaussian systems, this yields closed-form Gaussian distributions at each step.

### 1.2 Linear-Gaussian State Space Model

```
State equation:      x_{k+1} = F_k * x_k + q_k,    q_k ~ N(0, Q_k)
Observation equation: z_k    = H_k * x_k + r_k,    r_k ~ N(0, R_k)
```

For UCMCTrack specifically:
- State: x = [gx, vx, gy, vy]^T  (ground-plane position + velocity)
- F = [[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]]
- H = [[1, 0, 0, 0], [0, 0, 1, 0]]
- dim_x = 4, dim_z = 2

### 1.3 Complete Algorithm

**FORWARD PASS** (standard Kalman filter, k = 1, ..., T):

```
Predict:
  x_{k|k-1} = F_{k-1} * x_{k-1|k-1}
  P_{k|k-1} = F_{k-1} * P_{k-1|k-1} * F_{k-1}^T + Q_{k-1}

Update (if observation z_k available):
  S_k = H_k * P_{k|k-1} * H_k^T + R_k
  K_k = P_{k|k-1} * H_k^T * S_k^{-1}
  x_{k|k} = x_{k|k-1} + K_k * (z_k - H_k * x_{k|k-1})
  P_{k|k} = (I - K_k * H_k) * P_{k|k-1}

If no observation at time k:
  x_{k|k} = x_{k|k-1}
  P_{k|k} = P_{k|k-1}

Store: x_{k|k}, P_{k|k} for all k
```

**BACKWARD PASS** (RTS smoother, k = T-1, ..., 1):

```
Initialize:
  x_{T|T}^s = x_{T|T}    (smoothed = filtered at last step)
  P_{T|T}^s = P_{T|T}

For k = T-1, T-2, ..., 1:
  (1) Predicted covariance at k+1:
      P_{k+1|k} = F_k * P_{k|k} * F_k^T + Q_k

  (2) Smoother gain:
      G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1}

  (3) Smoothed state:
      x_{k|T}^s = x_{k|k} + G_k * (x_{k+1|T}^s - F_k * x_{k|k})

  (4) Smoothed covariance:
      P_{k|T}^s = P_{k|k} + G_k * (P_{k+1|T}^s - P_{k+1|k}) * G_k^T
```

**Key insight**: The term (x_{k+1|T}^s - F_k * x_{k|k}) is the "correction from the future" -- the difference between what the smoother thinks the next state should be vs. what the filter predicted.

### 1.4 Handling Variable Time Steps (Gaps in Observations)

In MOT, tracks often have gaps where no detection was matched. The RTS smoother handles this naturally by varying F_k and Q_k per time step.

For a gap of `g` frames (dt_gap = g * dt):

```python
def make_F_for_gap(dt_gap):
    """F matrix for a gap of dt_gap seconds."""
    return np.array([
        [1, dt_gap, 0, 0],
        [0, 1,      0, 0],
        [0, 0,      1, dt_gap],
        [0, 0,      0, 1]
    ])

def make_Q_for_gap(dt_gap, wx, wy):
    """Q matrix for a gap of dt_gap seconds.
    Process noise grows with time gap."""
    G = np.zeros((4, 2))
    G[0, 0] = 0.5 * dt_gap**2
    G[1, 0] = dt_gap
    G[2, 1] = 0.5 * dt_gap**2
    G[3, 1] = dt_gap
    Q0 = np.diag([wx, wy])
    return G @ Q0 @ G.T
```

**Strategy for missing observations in the forward pass**:
- When there is no observation at frame k, perform predict-only (no update)
- The filtered state x_{k|k} = x_{k|k-1} and P_{k|k} = P_{k|k-1}
- These predict-only steps are stored for the backward pass
- The RTS backward pass then fills in the gaps using future information

This is strictly better than linear interpolation (DTI) because:
1. It uses the motion model (constant velocity) during gaps
2. It incorporates future observations, not just the endpoints
3. It provides uncertainty estimates at every interpolated point

### 1.5 Numerical Stability

**Problem 1: Matrix inversion of P_{k+1|k}**

The smoother gain G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1} requires inverting the predicted covariance. If P_{k+1|k} is near-singular, this can fail.

**Solution A: Use pseudo-inverse**
```python
G_k = P_kk @ F_k.T @ np.linalg.pinv(P_pred)
```

**Solution B: Solve via Cholesky**
```python
# Instead of computing P_pred^{-1}, solve the system
# G_k * P_pred = P_kk @ F_k.T
# => G_k = (P_pred^T \ (P_kk @ F_k.T)^T)^T
L = np.linalg.cholesky(P_pred)
G_k = scipy.linalg.cho_solve((L, True), (P_kk @ F_k.T).T).T
```

**Problem 2: P_{k|T}^s losing positive definiteness**

The update P_{k|T}^s = P_{k|k} + G_k * (P_{k+1|T}^s - P_{k+1|k}) * G_k^T can produce non-PD matrices due to floating point.

**Solution: Joseph-form analog for the smoother**
```python
# Standard form (can lose PD):
P_smooth = P_kk + G @ (P_smooth_next - P_pred) @ G.T

# More stable: force symmetry
P_smooth = 0.5 * (P_smooth + P_smooth.T)

# Or eigenvalue clipping:
eigvals, eigvecs = np.linalg.eigh(P_smooth)
eigvals = np.maximum(eigvals, 1e-10)
P_smooth = eigvecs @ np.diag(eigvals) @ eigvecs.T
```

**Problem 3: Joseph form for the FILTER update (preserves PD for smoother input)**

```python
# Standard: P = (I - KH)P  -- numerically unstable
# Joseph form: P = (I - KH)P(I - KH)^T + K*R*K^T  -- guarantees PD
IKH = np.eye(dim_x) - K @ H
P_kk = IKH @ P_pred @ IKH.T + K @ R @ K.T
```

---

## 2. RTS Variants

### 2.1 Extended RTS Smoother (ERTSS)

For nonlinear state dynamics x_{k+1} = f(x_k) + q_k, the Extended RTS Smoother uses Jacobians, analogous to the EKF.

**Forward pass**: Run Extended Kalman Filter
```
Predict:
  x_{k|k-1} = f(x_{k-1|k-1})
  F_k = df/dx |_{x=x_{k-1|k-1}}    (Jacobian of dynamics)
  P_{k|k-1} = F_k * P_{k-1|k-1} * F_k^T + Q_{k-1}

Update:
  H_k = dh/dx |_{x=x_{k|k-1}}      (Jacobian of observation)
  [standard KF update equations with linearized H_k]
```

**Backward pass**: Same structure as standard RTS but uses stored Jacobians
```
For k = T-1, ..., 1:
  F_k = df/dx |_{x=x_{k|k}}        (recompute or use stored Jacobian)
  P_{k+1|k} = F_k * P_{k|k} * F_k^T + Q_k
  G_k = P_{k|k} * F_k^T * P_{k+1|k}^{-1}
  x_{k|T}^s = x_{k|k} + G_k * (x_{k+1|T}^s - f(x_{k|k}))
  P_{k|T}^s = P_{k|k} + G_k * (P_{k+1|T}^s - P_{k+1|k}) * G_k^T
```

**Important**: Note the use of f(x_{k|k}) instead of F_k * x_{k|k} in the state update. For linear models, f(x) = Fx so these are identical.

```python
def ertss_backward(xs_filt, Ps_filt, f, jacobian_f, Q):
    """Extended RTS Smoother backward pass.

    Parameters
    ----------
    xs_filt : (T, n) filtered state means
    Ps_filt : (T, n, n) filtered state covariances
    f : callable, state transition function x_{k+1} = f(x_k)
    jacobian_f : callable, returns Jacobian df/dx at given x
    Q : (n, n) process noise (or list of T matrices)
    """
    T, n = xs_filt.shape
    xs = xs_filt.copy()
    Ps = Ps_filt.copy()

    for k in range(T - 2, -1, -1):
        F_k = jacobian_f(xs_filt[k])
        P_pred = F_k @ Ps_filt[k] @ F_k.T + Q
        G_k = Ps_filt[k] @ F_k.T @ np.linalg.inv(P_pred)

        xs[k] = xs_filt[k] + G_k @ (xs[k+1] - f(xs_filt[k]))
        Ps[k] = Ps_filt[k] + G_k @ (Ps[k+1] - P_pred) @ G_k.T

    return xs, Ps
```

**Relevance to UCMCTrack**: Since UCMCTrack uses a LINEAR constant-velocity model, the ERTSS reduces to the standard RTS smoother. However, if you add nonlinear models (e.g., coordinated turn), ERTSS becomes necessary.

### 2.2 Unscented RTS Smoother (URTSS)

The URTSS (Sarkka, 2008) avoids Jacobian computation by using sigma points, analogous to the UKF.

**Forward pass**: Run Unscented Kalman Filter (UKF)

**Backward pass**:
```
For k = T-1, ..., 1:
  (1) Generate sigma points from filtered distribution:
      chi_k^(i) = sigma_points(x_{k|k}, P_{k|k})    for i = 0,...,2n

  (2) Propagate sigma points through dynamics:
      chi_{k+1}^(i) = f(chi_k^(i))

  (3) Predicted mean and covariance (using unscented transform):
      x_{k+1|k} = sum_i w_m^(i) * chi_{k+1}^(i)
      P_{k+1|k} = sum_i w_c^(i) * (chi_{k+1}^(i) - x_{k+1|k})(chi_{k+1}^(i) - x_{k+1|k})^T + Q_k

  (4) Cross-covariance:
      C_k = sum_i w_c^(i) * (chi_k^(i) - x_{k|k})(chi_{k+1}^(i) - x_{k+1|k})^T

  (5) Smoother gain:
      G_k = C_k * P_{k+1|k}^{-1}

  (6) Smoothed state and covariance:
      x_{k|T}^s = x_{k|k} + G_k * (x_{k+1|T}^s - x_{k+1|k})
      P_{k|T}^s = P_{k|k} + G_k * (P_{k+1|T}^s - P_{k+1|k}) * G_k^T
```

**Key difference from ERTSS**: Instead of using the Jacobian F_k to compute P_{k+1|k} and the cross-covariance, URTSS uses sigma points. This avoids linearization errors for strongly nonlinear dynamics.

```python
def urtss_backward(xs_filt, Ps_filt, f, Q, points_fn, Wm, Wc):
    """Unscented RTS Smoother backward pass.

    Parameters
    ----------
    xs_filt : (T, n) filtered state means
    Ps_filt : (T, n, n) filtered state covariances
    f : callable, nonlinear state transition
    Q : process noise
    points_fn : sigma point generator (e.g., MerweScaledSigmaPoints)
    Wm, Wc : sigma point weights (mean and covariance)
    """
    T, n = xs_filt.shape
    xs = xs_filt.copy()
    Ps = Ps_filt.copy()
    num_sigmas = len(Wm)

    for k in range(T - 2, -1, -1):
        # Generate sigma points
        sigmas = points_fn.sigma_points(xs_filt[k], Ps_filt[k])

        # Propagate through dynamics
        sigmas_f = np.zeros_like(sigmas)
        for i in range(num_sigmas):
            sigmas_f[i] = f(sigmas[i])

        # Predicted mean and covariance
        x_pred = np.sum(Wm[:, None] * sigmas_f, axis=0)
        P_pred = Q.copy()
        for i in range(num_sigmas):
            d = sigmas_f[i] - x_pred
            P_pred += Wc[i] * np.outer(d, d)

        # Cross-covariance
        Pxb = np.zeros((n, n))
        for i in range(num_sigmas):
            z = sigmas[i] - xs_filt[k]
            y = sigmas_f[i] - x_pred
            Pxb += Wc[i] * np.outer(z, y)

        # Smoother gain
        G_k = Pxb @ np.linalg.inv(P_pred)

        # Update
        xs[k] = xs_filt[k] + G_k @ (xs[k+1] - x_pred)
        Ps[k] = Ps_filt[k] + G_k @ (Ps[k+1] - P_pred) @ G_k.T

    return xs, Ps
```

**FilterPy has this built-in** -- see `UnscentedKalmanFilter.rts_smoother()` (Section 4).

### 2.3 Two-Filter Smoother (Fraser-Potter)

Instead of forward-filter + backward-recursion, the two-filter smoother runs TWO independent Kalman filters:
1. **Forward filter**: standard KF from t=1 to t=T
2. **Backward filter**: KF running from t=T to t=1 with reversed dynamics

Then combines the two estimates at each time step.

**Backward filter model**:
```
x_k = F_k^{-1} * x_{k+1} - F_k^{-1} * q_k
z_k = H_k * x_k + r_k
```

**Combining rule** (information form):
```
P_{k|T}^{-1} = P_{k|k}^{-1} + P_{k|k+1:T}^{-1} - P_{k|k-1}^{-1}
x_{k|T} = P_{k|T} * (P_{k|k}^{-1} * x_{k|k} + P_{k|k+1:T}^{-1} * x_{k|k+1:T} - P_{k|k-1}^{-1} * x_{k|k-1})
```

Where P_{k|k+1:T}^{-1} and x_{k|k+1:T} come from the backward filter.

```python
def two_filter_smoother(zs, F, H, Q, R, x0, P0):
    """Two-filter smoother (Fraser-Potter formulation).

    Warning: Requires F to be invertible and careful initialization
    of the backward filter. Less commonly used than RTS.
    """
    T = len(zs)
    n = len(x0)

    # --- Forward KF ---
    xf = np.zeros((T, n))
    Pf = np.zeros((T, n, n))
    xp = np.zeros((T, n))  # predicted (prior)
    Pp = np.zeros((T, n, n))

    x, P = x0.copy(), P0.copy()
    for k in range(T):
        # Predict
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        xp[k], Pp[k] = x_pred, P_pred
        # Update
        if zs[k] is not None:
            S = H @ P_pred @ H.T + R
            K = P_pred @ H.T @ np.linalg.inv(S)
            x = x_pred + K @ (zs[k] - H @ x_pred)
            P = (np.eye(n) - K @ H) @ P_pred
        else:
            x, P = x_pred, P_pred
        xf[k], Pf[k] = x, P

    # --- Backward KF (information form) ---
    # Initialize with very large covariance (diffuse prior)
    xb = np.zeros((T, n))
    Pb = np.zeros((T, n, n))
    Finv = np.linalg.inv(F)

    x_b = np.zeros(n)
    P_b = np.eye(n) * 1e8  # diffuse
    for k in range(T - 1, -1, -1):
        # Update with observation
        if zs[k] is not None:
            S = H @ P_b @ H.T + R
            K = P_b @ H.T @ np.linalg.inv(S)
            x_b = x_b + K @ (zs[k] - H @ x_b)
            P_b = (np.eye(n) - K @ H) @ P_b
        xb[k], Pb[k] = x_b, P_b
        # Backward predict
        if k > 0:
            x_b = Finv @ x_b
            P_b = Finv @ P_b @ Finv.T + Finv @ Q @ Finv.T

    # --- Combine (information form) ---
    xs = np.zeros((T, n))
    Ps = np.zeros((T, n, n))
    for k in range(T):
        Pf_inv = np.linalg.inv(Pf[k])
        Pb_inv = np.linalg.inv(Pb[k])
        Pp_inv = np.linalg.inv(Pp[k])
        Ps_inv = Pf_inv + Pb_inv - Pp_inv
        Ps[k] = np.linalg.inv(Ps_inv)
        xs[k] = Ps[k] @ (Pf_inv @ xf[k] + Pb_inv @ xb[k] - Pp_inv @ xp[k])

    return xs, Ps
```

**Pros**: Forward and backward passes are fully independent (parallelizable).
**Cons**: Requires F to be invertible; initialization of backward filter is tricky; numerically less stable than RTS.
**Verdict for UCMCTrack**: Not recommended. Standard RTS is simpler and works well for our linear model.

### 2.4 Fixed-Lag Smoother

The fixed-lag smoother estimates x_{k-L} using observations z_{1:k}, where L is a fixed lag. This enables **online** smoothing with a delay of L steps.

**Algorithm**: At each time step k:
```
(1) Run standard KF predict + update for time k
(2) For j = k-1, k-2, ..., k-L:
      G_j = P_{j|j} * F_j^T * P_{j+1|j}^{-1}
      x_{j|k}^s = x_{j|j} + G_j * (x_{j+1|k}^s - F_j * x_{j|j})
      P_{j|k}^s = P_{j|j} + G_j * (P_{j+1|k}^s - P_{j+1|j}) * G_j^T
```

This is essentially the RTS backward pass limited to L steps.

```python
from filterpy.kalman import FixedLagSmoother

def demo_fixed_lag():
    """FilterPy provides FixedLagSmoother out of the box."""
    fls = FixedLagSmoother(dim_x=4, dim_z=2, N=10)  # lag of 10 frames

    fls.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0],
                       [0, 0, 1, dt], [0, 0, 0, 1]])
    fls.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
    fls.R = R_matrix
    fls.Q = Q_matrix
    fls.P *= 100

    for z in measurements:
        fls.smooth(z)
    # fls.xSmooth contains the smoothed states
```

**Complexity**: O(L) per measurement step (L matrix multiplications per step).

**Relevance to UCMCTrack**: Useful for near-real-time tracking where you can tolerate L frames of delay. For post-processing (our use case), the full RTS smoother is strictly better.

### 2.5 Square-Root RTS Smoother

Propagates the Cholesky factor S where P = S * S^T, avoiding explicit covariance matrix computation. This guarantees positive definiteness.

**Algorithm**:
```
Store S_{k|k} (Cholesky of P_{k|k}) from forward pass.

Backward pass:
For k = T-1, ..., 1:
  (1) QR factorization:
      [S_{k|k} * F_k^T]     = [Q_factor] * [R_upper]
      [chol(Q_k)       ]
      => S_{k+1|k} = R_upper^T  (Cholesky of P_{k+1|k})

  (2) Smoother gain:
      G_k = (P_{k|k} * F_k^T) / (S_{k+1|k} * S_{k+1|k}^T)
      (solved via back-substitution, no explicit inverse)

  (3) Smoothed mean:
      x_{k|T}^s = x_{k|k} + G_k * (x_{k+1|T}^s - F_k * x_{k|k})

  (4) Smoothed Cholesky factor via QR:
      S_{k|T}^s obtained from QR decomposition involving S_{k|k}, G_k, S_{k+1|T}^s
```

```python
def sqrt_rts_smoother(xs_filt, Ss_filt, F, Q):
    """Square-root RTS smoother.

    Parameters
    ----------
    xs_filt : (T, n) filtered means
    Ss_filt : (T, n, n) Cholesky factors of filtered covariances
    F : state transition
    Q : process noise
    """
    T, n = xs_filt.shape
    xs = xs_filt.copy()
    Ss = Ss_filt.copy()
    Sq = np.linalg.cholesky(Q)

    for k in range(T - 2, -1, -1):
        # Predicted Cholesky via QR
        M = np.vstack([Ss_filt[k] @ F.T, Sq.T])
        _, R = np.linalg.qr(M, mode='reduced')
        S_pred = R[:n, :n].T  # lower triangular

        P_kk = Ss_filt[k] @ Ss_filt[k].T
        P_pred = S_pred @ S_pred.T

        # Smoother gain via solve
        G_k = np.linalg.solve(P_pred, (P_kk @ F.T).T).T

        # Smoothed state
        xs[k] = xs_filt[k] + G_k @ (xs[k+1] - F @ xs_filt[k])

        # Smoothed covariance (use full form, then re-Cholesky)
        P_smooth_next = Ss[k+1] @ Ss[k+1].T
        P_smooth = P_kk + G_k @ (P_smooth_next - P_pred) @ G_k.T
        P_smooth = 0.5 * (P_smooth + P_smooth.T)  # symmetrize
        try:
            Ss[k] = np.linalg.cholesky(P_smooth)
        except np.linalg.LinAlgError:
            # Fall back: eigenvalue clipping
            eigvals, eigvecs = np.linalg.eigh(P_smooth)
            eigvals = np.maximum(eigvals, 1e-10)
            Ss[k] = np.linalg.cholesky(eigvecs @ np.diag(eigvals) @ eigvecs.T)

    # Reconstruct full covariances
    Ps = np.array([S @ S.T for S in Ss])
    return xs, Ps
```

**Verdict for UCMCTrack**: The standard RTS smoother is numerically fine for our 4D state. Square-root form is overkill unless you encounter numerical issues.

---

## 3. Application to MOT Post-Processing

### 3.1 StrongSORT's Gaussian Smoothed Interpolation (GSI)

StrongSORT (Du et al., 2022) uses a two-step post-processing:

**Step 1: Linear Interpolation** -- fill gaps < 20 frames with linearly interpolated bboxes.

**Step 2: Gaussian Process Smoothing** -- smooth ALL track points (original + interpolated) using Gaussian Process Regression (GPR) with an RBF kernel.

Key implementation details from `GSI.py`:
```python
# Length scale adapts to track length:
len_scale = np.clip(tau * np.log(tau**3 / len(tracks)), tau**-1, tau**2)

# Separate GPR for each bbox coordinate:
gpr = GPR(RBF(len_scale, 'fixed'))
gpr.fit(t, x)  # t = frame numbers, x = coordinate values
xx = gpr.predict(t)
# Repeat for y, w, h independently
```

**Parameters**: tau = 10 (default), interval = 20 (max interpolation gap).

**How GSI differs from RTS smoothing**:
| Aspect | GSI (StrongSORT) | RTS Smoother |
|--------|-----------------|--------------|
| Model | Gaussian Process (non-parametric) | Linear state-space (parametric) |
| Motion assumption | Smoothness prior (RBF kernel) | Constant velocity + noise |
| Velocity estimation | No (smooths positions only) | Yes (state includes velocity) |
| Uncertainty output | Yes (GP variance) | Yes (smoothed P matrix) |
| Handles gaps | After linear interpolation | Natively (predict-only steps) |
| Computational cost | O(T^3) per track (GP fitting) | O(T) per track (linear recursion) |
| Parameters | tau (smoothness) | Q (process noise) |

**Verdict**: RTS is faster and more principled for our constant-velocity model. GSI is more flexible for nonlinear motion but much slower.

### 3.2 Applying RTS to Completed Tracks (Offline Post-Processing)

After tracking is complete, we have per-track output:
```
track_id, frame, x, y, w, h, confidence, ...
```

**Approach**: For each track, reconstruct the Kalman filter forward pass using the stored detections, then run the RTS backward pass.

```python
def smooth_track_offline(track_data, dt, wx, wy, R_default):
    """Smooth a completed track using RTS.

    Parameters
    ----------
    track_data : (N, 10) array, columns: frame, id, x, y, w, h, conf, ...
    dt : 1/fps
    wx, wy : process noise intensities
    R_default : default measurement noise covariance (2x2)

    Returns
    -------
    smoothed_data : same format with smoothed x, y, w, h
    """
    frames = track_data[:, 0].astype(int)
    n_frames = len(frames)

    # Build observation sequence covering all frames (with gaps as None)
    all_frames = list(range(frames[0], frames[-1] + 1))
    T = len(all_frames)
    frame_to_idx = {f: i for i, f in enumerate(all_frames)}

    # Setup KF
    from filterpy.kalman import KalmanFilter
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])

    # Prepare per-step matrices
    Fs = []
    Qs = []
    zs = [None] * T
    Rs = [R_default] * T

    for i in range(T):
        if i == 0:
            dt_step = dt
        else:
            dt_step = (all_frames[i] - all_frames[i-1]) * dt
        F_i = np.array([[1, dt_step, 0, 0], [0, 1, 0, 0],
                         [0, 0, 1, dt_step], [0, 0, 0, 1]])
        Fs.append(F_i)

        G = np.zeros((4, 2))
        G[0, 0] = 0.5 * dt_step**2
        G[1, 0] = dt_step
        G[2, 1] = 0.5 * dt_step**2
        G[3, 1] = dt_step
        Q0 = np.diag([wx, wy])
        Qs.append(G @ Q0 @ G.T)

    # Fill in observations
    for i in range(n_frames):
        f = frames[i]
        idx = frame_to_idx[f]
        # Observation is ground-plane foot position (gx, gy)
        # or image-plane center (cx, cy) depending on strategy
        zs[idx] = np.array([[track_data[i, 2] + track_data[i, 4] / 2],
                             [track_data[i, 3] + track_data[i, 5]]])  # foot point

    # Initialize
    z0 = zs[0] if zs[0] is not None else zs[next(i for i, z in enumerate(zs) if z is not None)]
    kf.x = np.array([[z0[0, 0]], [0], [z0[1, 0]], [0]])
    vmax = 500  # pixels/sec
    kf.P = np.diag([1, vmax**2/3, 1, vmax**2/3])
    kf.F = Fs[0]
    kf.Q = Qs[0]
    kf.R = R_default

    # Forward pass (batch_filter)
    means = np.zeros((T, 4, 1))
    covs = np.zeros((T, 4, 4))
    x, P = kf.x.copy(), kf.P.copy()

    for i in range(T):
        # Predict
        F_i, Q_i = Fs[i], Qs[i]
        x = F_i @ x
        P = F_i @ P @ F_i.T + Q_i

        # Update (if observation available)
        if zs[i] is not None:
            S = kf.H @ P @ kf.H.T + Rs[i]
            K = P @ kf.H.T @ np.linalg.inv(S)
            x = x + K @ (zs[i] - kf.H @ x)
            IKH = np.eye(4) - K @ kf.H
            P = IKH @ P @ IKH.T + K @ Rs[i] @ K.T  # Joseph form

        means[i] = x
        covs[i] = P

    # RTS backward pass
    xs, Ps = means.copy(), covs.copy()
    for k in range(T - 2, -1, -1):
        F_next = Fs[k + 1] if k + 1 < T else Fs[k]
        Q_next = Qs[k + 1] if k + 1 < T else Qs[k]
        P_pred = F_next @ covs[k] @ F_next.T + Q_next
        G = covs[k] @ F_next.T @ np.linalg.inv(P_pred)
        xs[k] = means[k] + G @ (xs[k + 1] - F_next @ means[k])
        Ps[k] = covs[k] + G @ (Ps[k + 1] - P_pred) @ G.T

    return xs, Ps, all_frames
```

### 3.3 Handling Observation Gaps

When a track has gaps (coasted frames), the forward pass runs predict-only during those frames. The uncertainty P grows. Then the RTS backward pass "pulls" the state back toward the future observations, effectively interpolating with the motion model and uncertainty.

**Illustration**:
```
Frame:    10   11   12   13   14   15   16
Obs:      z10  z11  ---  ---  ---  z15  z16
Forward:  good good  -->  -->  --> good  good
                     (P grows during gap)
Backward: <--  <--  <--  <--  <-- start good
                     (corrects gap frames)
```

The smoothed estimate during the gap is a weighted blend between:
- Forward prediction (extrapolating from past)
- Backward prediction (extrapolating from future)
Weights are determined by the respective uncertainties.

### 3.4 What to Smooth: Positions, Velocities, or Bounding Boxes?

**Option A: Smooth ground-plane positions (gx, gy) and velocities (vx, vy)**
- This is what the KF state represents in UCMCTrack
- Most principled: the motion model operates in ground-plane
- Need to project back to image plane for output
- Velocities get smoothed too (bonus for motion prediction)

**Option B: Smooth image-plane bounding box center (cx, cy)**
- Simpler: no projection needed
- But the constant-velocity model is less valid in image coordinates (perspective effects)
- Doesn't benefit velocity estimates

**Option C: Smooth all 4 bbox coordinates (x, y, w, h) independently**
- Like GSI does it
- Can smooth width/height for scale changes
- But x, y, w, h are correlated -- independent smoothing ignores this

**Recommendation**: For UCMCTrack, use **Option A** (smooth the KF state in ground-plane) because:
1. The constant-velocity model is valid on the ground plane
2. We already have the KF infrastructure
3. Width/height can be smoothed separately with a simple moving average

### 3.5 Ground-Plane vs Image-Plane Smoothing

UCMCTrack's key insight is tracking in ground-plane coordinates. This matters for smoothing:

**Ground-plane smoothing** (recommended):
- Motion model (constant velocity) is physically meaningful
- Process noise Q has clear physical interpretation
- Smoothed trajectories follow physically plausible paths
- Need camera parameters to project back to image plane

**Image-plane smoothing**:
- Simpler (no projection needed)
- But perspective projection makes constant velocity invalid
- Objects far from camera move slowly in image, objects nearby move fast
- Process noise Q is hard to tune consistently

---

## 4. FilterPy Implementation

### 4.1 FilterPy's Built-in RTS Smoother

**Yes, FilterPy has a built-in RTS smoother.** It exists as:

1. **`KalmanFilter.rts_smoother(Xs, Ps, Fs=None, Qs=None, inv=np.linalg.inv)`** -- method on KalmanFilter class
2. **`filterpy.kalman.rts_smoother(Xs, Ps, Fs, Qs)`** -- standalone function
3. **`UnscentedKalmanFilter.rts_smoother(Xs, Ps, Qs=None, dts=None, UT=None)`** -- UKF variant
4. **`FixedLagSmoother`** -- separate class for online smoothing

### 4.2 Usage Pattern with batch_filter + rts_smoother

```python
from filterpy.kalman import KalmanFilter
import numpy as np

# Setup KF (matching UCMCTrack's model)
dt = 1/30
kf = KalmanFilter(dim_x=4, dim_z=2)
kf.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]])
kf.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
kf.R = np.diag([10.0, 10.0])  # measurement noise
kf.Q = ...  # process noise (same as UCMCTrack)
kf.x = np.array([[z0_x], [0], [z0_y], [0]])
kf.P = np.diag([1, 100, 1, 100])

# Observations: list of 2x1 arrays, None for missing
zs = [np.array([[obs_x], [obs_y]]) if observed else None
      for frame in all_frames]

# Forward pass
(means, covs, means_pred, covs_pred) = kf.batch_filter(zs)

# Backward pass (RTS smoother)
(xs_smooth, Ps_smooth, Ks, Pps) = kf.rts_smoother(means, covs)

# xs_smooth[k] is the smoothed state at frame k
# xs_smooth[k][0] = smoothed gx
# xs_smooth[k][1] = smoothed vx
# xs_smooth[k][2] = smoothed gy
# xs_smooth[k][3] = smoothed vy
```

### 4.3 FilterPy Source Code (Exact Implementation)

From `/home/trewq/anaconda3/lib/python3.11/site-packages/filterpy/kalman/kalman_filter.py`, lines 920-999:

```python
def rts_smoother(self, Xs, Ps, Fs=None, Qs=None, inv=np.linalg.inv):
    if len(Xs) != len(Ps):
        raise ValueError('length of Xs and Ps must be the same')

    n = Xs.shape[0]
    dim_x = Xs.shape[1]

    if Fs is None:
        Fs = [self.F] * n
    if Qs is None:
        Qs = [self.Q] * n

    # smoother gain
    K = zeros((n, dim_x, dim_x))
    x, P, Pp = Xs.copy(), Ps.copy(), Ps.copy()

    for k in range(n-2, -1, -1):
        Pp[k] = dot(dot(Fs[k+1], P[k]), Fs[k+1].T) + Qs[k+1]
        K[k]  = dot(dot(P[k], Fs[k+1].T), inv(Pp[k]))
        x[k] += dot(K[k], x[k+1] - dot(Fs[k+1], x[k]))
        P[k] += dot(dot(K[k], P[k+1] - Pp[k]), K[k].T)

    return (x, P, K, Pp)
```

**Important note on FilterPy indexing**: The backward loop uses `Fs[k+1]` (the transition from step k to k+1). This means the F at index k+1 is the one that transitions FROM step k TO step k+1. When passing variable Fs, make sure the indexing matches.

### 4.4 Using FilterPy's UKF RTS Smoother

From `filterpy/kalman/UKF.py`, lines 614-719:

```python
# After running UKF forward pass:
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints

points = MerweScaledSigmaPoints(n=4, alpha=0.1, beta=2., kappa=-1)
ukf = UnscentedKalmanFilter(dim_x=4, dim_z=2, dt=dt, fx=fx, hx=hx, points=points)

# Forward
(means, covs, _, _) = ukf.batch_filter(zs)

# RTS smooth
(xs_smooth, Ps_smooth, Ks) = ukf.rts_smoother(means, covs)
```

The UKF's rts_smoother internally:
1. Generates sigma points from xs[k], ps[k]
2. Propagates through fx to get predicted sigma points
3. Computes cross-covariance Pxb using sigma point statistics
4. Computes gain K = Pxb @ inv(Pb)
5. Updates smoothed state and covariance

### 4.5 Implementing RTS Without batch_filter (Using Stored States)

If the tracker has already run and we only have the output bboxes (not stored KF states), we must re-run the forward pass. Here is a self-contained implementation:

```python
import numpy as np

def rts_smooth_track(observations, frame_numbers, dt=1/30, wx=100, wy=100,
                     R=None, vmax=500):
    """RTS-smooth a single track from its observations.

    Parameters
    ----------
    observations : list of (gx, gy) or None for missing frames
    frame_numbers : list of frame numbers (may have gaps)
    dt : base time step (1/fps)
    wx, wy : process noise intensities
    R : 2x2 measurement noise covariance
    vmax : max expected velocity (for prior)

    Returns
    -------
    smoothed_states : (T, 4) array of [gx, vx, gy, vy]
    smoothed_covs : (T, 4, 4)
    frame_list : list of frame numbers (contiguous, including gaps)
    """
    if R is None:
        R = np.diag([10.0, 10.0])

    # Create contiguous frame range
    f_min, f_max = min(frame_numbers), max(frame_numbers)
    all_frames = list(range(f_min, f_max + 1))
    T = len(all_frames)
    frame_set = set(frame_numbers)

    # Build observation dict
    obs_dict = {}
    for f, obs in zip(frame_numbers, observations):
        if obs is not None:
            obs_dict[f] = np.array(obs).reshape(2, 1)

    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], dtype=float)

    # Initialize from first observation
    z0 = obs_dict[frame_numbers[0]]
    x = np.array([[z0[0, 0]], [0.0], [z0[1, 0]], [0.0]])
    P = np.diag([1.0, vmax**2/3.0, 1.0, vmax**2/3.0])

    # Storage
    xs_f = np.zeros((T, 4, 1))
    Ps_f = np.zeros((T, 4, 4))
    Fs = []
    Qs = []

    for i, f in enumerate(all_frames):
        # Time step
        if i == 0:
            dt_i = dt
        else:
            dt_i = (all_frames[i] - all_frames[i-1]) * dt

        F_i = np.array([[1, dt_i, 0, 0], [0, 1, 0, 0],
                         [0, 0, 1, dt_i], [0, 0, 0, 1]])
        G = np.zeros((4, 2))
        G[0, 0] = 0.5 * dt_i**2; G[1, 0] = dt_i
        G[2, 1] = 0.5 * dt_i**2; G[3, 1] = dt_i
        Q_i = G @ np.diag([wx, wy]) @ G.T
        Fs.append(F_i)
        Qs.append(Q_i)

        # Predict
        x = F_i @ x
        P = F_i @ P @ F_i.T + Q_i

        # Update if observation available
        if f in obs_dict:
            z = obs_dict[f]
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (z - H @ x)
            IKH = np.eye(4) - K @ H
            P = IKH @ P @ IKH.T + K @ R @ K.T  # Joseph form

        xs_f[i] = x
        Ps_f[i] = P

    # RTS backward pass
    xs_s = xs_f.copy()
    Ps_s = Ps_f.copy()

    for k in range(T - 2, -1, -1):
        F_next = Fs[k + 1]
        Q_next = Qs[k + 1]
        P_pred = F_next @ Ps_f[k] @ F_next.T + Q_next

        # Use pseudo-inverse for safety
        try:
            G_k = Ps_f[k] @ F_next.T @ np.linalg.inv(P_pred)
        except np.linalg.LinAlgError:
            G_k = Ps_f[k] @ F_next.T @ np.linalg.pinv(P_pred)

        xs_s[k] = xs_f[k] + G_k @ (xs_s[k+1] - F_next @ xs_f[k])
        Ps_s[k] = Ps_f[k] + G_k @ (Ps_s[k+1] - P_pred) @ G_k.T

        # Force symmetry
        Ps_s[k] = 0.5 * (Ps_s[k] + Ps_s[k].T)

    return xs_s.squeeze(-1), Ps_s, all_frames
```

---

## 5. Integration Strategies for UCMCTrack

### 5.1 Strategy A: Smooth Raw Track Output (Image-Plane Bbox)

**What**: After tracking + DTI, smooth the (x, y, w, h) bbox coordinates in image plane.

```python
def smooth_track_image_plane(track_data, fps=30, tau=10):
    """Smooth bbox coordinates using RTS in image plane.

    Treats (cx, cy) as observations in a constant-velocity model.
    Width/height smoothed independently with moving average.
    """
    frames = track_data[:, 0].astype(int)
    cx = track_data[:, 2] + track_data[:, 4] / 2  # center x
    cy = track_data[:, 3] + track_data[:, 5] / 2  # center y
    w = track_data[:, 4]
    h = track_data[:, 5]

    dt = 1.0 / fps

    # Build observations for RTS
    observations = [(cx[i], cy[i]) for i in range(len(frames))]

    # Smooth positions using RTS
    xs_smooth, _, all_frames = rts_smooth_track(
        observations, frames.tolist(), dt=dt,
        wx=50, wy=50,  # tune these
        R=np.diag([5.0, 5.0])
    )

    # Smooth w, h with simple exponential moving average
    alpha = 0.3
    w_smooth = w.copy()
    h_smooth = h.copy()
    for i in range(1, len(w)):
        w_smooth[i] = alpha * w[i] + (1 - alpha) * w_smooth[i-1]
        h_smooth[i] = alpha * h[i] + (1 - alpha) * h_smooth[i-1]

    # Reconstruct bbox
    frame_to_smooth = {f: xs_smooth[i] for i, f in enumerate(all_frames)}
    result = track_data.copy()
    for i, f in enumerate(frames):
        if f in frame_to_smooth:
            sx = frame_to_smooth[f]
            result[i, 2] = sx[0] - w_smooth[i] / 2  # x = cx - w/2
            result[i, 3] = sx[2] - h_smooth[i]       # y = cy - h (foot to top)
            result[i, 4] = w_smooth[i]
            result[i, 5] = h_smooth[i]

    return result
```

**Pros**: Simple, no camera parameters needed.
**Cons**: CV model less valid in image plane; perspective distortion.

### 5.2 Strategy B: Smooth Ground-Plane KF States, Project Back

**What**: Re-run the KF in ground-plane (as UCMCTrack does), apply RTS, then project smoothed ground-plane positions back to image-plane bboxes.

```python
def smooth_track_ground_plane(track_data, mapper, fps=30, wx=None, wy=None):
    """Smooth in ground-plane using the camera mapper.

    Parameters
    ----------
    track_data : (N, 10) MOT format
    mapper : UCMCTrack's Mapper object for image<->ground projection
    """
    frames = track_data[:, 0].astype(int)
    dt = 1.0 / fps

    # Convert image bbox to ground-plane observations
    observations = []
    for i in range(len(frames)):
        x, y, w, h = track_data[i, 2:6]
        foot_x = x + w / 2
        foot_y = y + h
        gx, gy = mapper.image_to_ground(foot_x, foot_y)
        observations.append((gx, gy))

    # Ground-plane measurement noise
    R_gp = np.diag([1.0, 1.0])  # much smaller in ground-plane

    # RTS smooth in ground-plane
    xs_smooth, Ps_smooth, all_frames = rts_smooth_track(
        observations, frames.tolist(), dt=dt,
        wx=wx or 100, wy=wy or 100,
        R=R_gp
    )

    # Project back to image plane
    result = track_data.copy()
    frame_to_idx = {f: i for i, f in enumerate(all_frames)}
    for i, f in enumerate(frames):
        idx = frame_to_idx.get(f)
        if idx is not None:
            gx_s = xs_smooth[idx, 0]
            gy_s = xs_smooth[idx, 2]
            # Project ground point back to image
            foot_x_s, foot_y_s = mapper.ground_to_image(gx_s, gy_s)
            # Keep original w, h (or smooth separately)
            w, h = track_data[i, 4], track_data[i, 5]
            result[i, 2] = foot_x_s - w / 2
            result[i, 3] = foot_y_s - h
            result[i, 4] = w
            result[i, 5] = h

    return result
```

**Pros**: Most principled; CV model valid on ground plane; consistent with UCMCTrack's design.
**Cons**: Requires camera mapper; projection errors can compound.

### 5.3 Strategy C: Smooth Only During Gaps (Replace Linear DTI)

**What**: Keep original detections untouched. Only use RTS to fill in gaps (replace the current linear interpolation in `eval/interpolation.py`).

```python
def rts_interpolate_gaps(track_data, fps=30, wx=100, wy=100):
    """Use RTS smoother to fill gaps instead of linear interpolation.

    Original detected frames keep their original bboxes.
    Only gap frames get RTS-interpolated values.
    """
    frames = track_data[:, 0].astype(int)
    dt = 1.0 / fps

    # Identify observed frames
    observed_frames = set(frames)
    f_min, f_max = frames.min(), frames.max()

    # Build observations (None for gaps)
    all_frames = list(range(f_min, f_max + 1))
    obs_list = []
    frame_to_row = {int(track_data[i, 0]): i for i in range(len(frames))}

    for f in all_frames:
        if f in frame_to_row:
            row = frame_to_row[f]
            cx = track_data[row, 2] + track_data[row, 4] / 2
            cy = track_data[row, 3] + track_data[row, 5] / 2
            obs_list.append((cx, cy))
        else:
            obs_list.append(None)

    frame_numbers_with_obs = [f for f in all_frames if f in observed_frames]
    obs_values = [o for o in obs_list if o is not None]

    # Full RTS smooth (all frames including gaps)
    xs_smooth, _, smooth_frames = rts_smooth_track(
        obs_list, all_frames, dt=dt, wx=wx, wy=wy,
        R=np.diag([5.0, 5.0])
    )

    # Build result: keep originals, add gap frames
    result = track_data.copy()
    new_rows = []
    frame_to_smooth = {f: xs_smooth[i] for i, f in enumerate(smooth_frames)}

    for f in all_frames:
        if f not in observed_frames and f in frame_to_smooth:
            sx = frame_to_smooth[f]
            # Interpolate w, h from nearest observed frames
            prev_f = max(of for of in observed_frames if of <= f) if any(of <= f for of in observed_frames) else min(observed_frames)
            next_f = min(of for of in observed_frames if of >= f) if any(of >= f for of in observed_frames) else max(observed_frames)
            prev_row = frame_to_row[prev_f]
            next_row = frame_to_row[next_f]
            alpha_t = (f - prev_f) / max(next_f - prev_f, 1)
            w_interp = (1 - alpha_t) * track_data[prev_row, 4] + alpha_t * track_data[next_row, 4]
            h_interp = (1 - alpha_t) * track_data[prev_row, 5] + alpha_t * track_data[next_row, 5]

            new_row = np.zeros(10)
            new_row[0] = f
            new_row[1] = track_data[0, 1]  # track_id
            new_row[2] = sx[0] - w_interp / 2
            new_row[3] = sx[2] - h_interp
            new_row[4] = w_interp
            new_row[5] = h_interp
            new_row[6] = 1.0  # confidence
            new_row[7:] = [-1, -1, -1]
            new_rows.append(new_row)

    if new_rows:
        result = np.vstack([result, np.array(new_rows)])
    result = result[result[:, 0].argsort()]
    return result
```

**Pros**: Preserves original detections (no LocA degradation). Better gap filling than linear DTI.
**Cons**: Leaves noise in original detections; no smoothing of jitter.

### 5.4 Strategy D: Smooth Everything (Replace Both Track Output AND DTI)

**What**: Smooth all frames (both observed and gap frames) with RTS. Replace original bbox positions with smoothed versions.

This is the most aggressive strategy and replaces the DTI function entirely:

```python
def rts_full_postprocess(txt_path, save_path, fps=30, wx=80, wy=80,
                          n_min=25, max_gap=20):
    """Full RTS post-processing: replaces DTI entirely.

    For each track:
    1. Run RTS smoother through all frames (observed + gaps)
    2. Use smoothed positions for ALL frames
    3. Interpolate w, h linearly for gap frames
    """
    import glob, os

    seq_txts = sorted(glob.glob(os.path.join(txt_path, '*.txt')))
    for seq_txt in seq_txts:
        seq_name = os.path.basename(seq_txt)
        seq_data = np.loadtxt(seq_txt, dtype=np.float64, delimiter=',')

        # Apply merge_fragments first (keep existing logic)
        from eval.interpolation import merge_fragments
        for _ in range(3):
            seq_data = merge_fragments(seq_data, max_gap=100, max_dist=250, max_h_ratio=0.18)

        track_ids = np.unique(seq_data[:, 1]).astype(int)
        all_results = []

        for tid in track_ids:
            mask = seq_data[:, 1] == tid
            tracklet = seq_data[mask]
            if len(tracklet) < n_min:
                continue

            # Sort by frame
            tracklet = tracklet[tracklet[:, 0].argsort()]
            smoothed = rts_interpolate_gaps(tracklet, fps=fps, wx=wx, wy=wy)
            all_results.append(smoothed)

        if all_results:
            result = np.vstack(all_results)
            result = result[result[:, 0].argsort()]
        else:
            result = seq_data

        save_file = os.path.join(save_path, seq_name)
        with open(save_file, 'w') as f:
            for row in result:
                f.write(f'{int(row[0])},{int(row[1])},{row[2]:.2f},{row[3]:.2f},'
                        f'{row[4]:.2f},{row[5]:.2f},{row[6]:.2f},'
                        f'{int(row[7])},{int(row[8])},{int(row[9])}\n')
```

### 5.5 Which Strategy is Best for HOTA?

HOTA = sqrt(DetA * AssA), where:
- **DetA** (Detection Accuracy) depends on LocA (localization) and detection matching
- **AssA** (Association Accuracy) depends on correct ID assignments over time

**Expected impact of each strategy:**

| Strategy | DetA Impact | AssA Impact | Risk |
|----------|------------|------------|------|
| A (image-plane smooth all) | Neutral to slightly negative (can shift bboxes) | Neutral (IDs already fixed) | LocA degradation from over-smoothing |
| B (ground-plane smooth all) | Slightly positive (denoises jittery detections) | Neutral | Requires accurate camera params |
| C (RTS gap-fill only) | Positive (better interpolation than DTI) | Neutral | Low risk -- preserves originals |
| D (smooth everything) | Mixed (smoother trajectory but may shift boxes) | Neutral | LocA risk if Q too small |

**Recommendation**: Start with **Strategy C** (RTS gap-fill only) as it is the lowest risk and most likely to improve DetA without hurting LocA. If that works, experiment with **Strategy D** using conservative Q (large process noise = less smoothing).

**Key insight**: Smoothing primarily affects LocA within DetA. AssA is determined during tracking, not post-processing. So the goal is to improve gap-frame localization without degrading detected-frame localization.

---

## 6. Potential Issues

### 6.1 Over-Smoothing During Rapid Maneuvers

**Problem**: If process noise Q is too small, the smoother assumes very smooth trajectories. During abrupt direction changes (common in DanceTrack!), the smoother will "cut corners" and shift the estimated position away from the true position.

**Illustration**:
```
True path:    ------>
                     \
                      v  (sharp turn)

Over-smoothed: ------->  (smoother cuts the corner)
                   \
                    v
```

**Solutions**:
1. **Use larger Q**: More process noise = less smoothing = more responsive to observations
2. **Adaptive Q**: Increase Q during periods of high innovation (already partially implemented in UCMCTrack's adaptive Q)
3. **Only smooth gaps**: Strategy C avoids this entirely for observed frames

**Q tuning guide for DanceTrack**:
```python
# Conservative (less smoothing, safer):
wx, wy = 200, 200

# Moderate:
wx, wy = 100, 100

# Aggressive (more smoothing):
wx, wy = 50, 50

# Very aggressive (careful -- may hurt LocA):
wx, wy = 20, 20
```

### 6.2 LocA Degradation from Smoothing

**Problem**: HOTA's LocA component measures how well predicted bboxes overlap with ground truth. If smoothing shifts bboxes even slightly, LocA can drop.

**Quantification**: For a 100-pixel-tall person, a 2-pixel shift in (x, y) changes IoU by roughly 0.02-0.04. This can matter for LocA.

**Mitigation**:
1. **Blend smoothed and original**: For observed frames, use a weighted average:
   ```python
   # alpha=0 means keep original, alpha=1 means fully smoothed
   alpha = 0.3  # conservative blend
   result = (1 - alpha) * original + alpha * smoothed
   ```
2. **Only smooth gap frames** (Strategy C)
3. **Smooth velocities only**: Keep positions from observations, but use smoothed velocities for prediction. This doesn't change bbox output but improves the motion model.

### 6.3 How Much Smoothing is Optimal?

The smoothing strength is controlled by the ratio Q/R:
- **Large Q/R**: Smoother trusts observations more (less smoothing)
- **Small Q/R**: Smoother trusts motion model more (more smoothing)

For UCMCTrack, the forward KF already has tuned Q and R. For the smoother:
- Use the SAME Q and R as the forward filter for the smoothing pass
- The smoother will automatically determine the right amount of correction
- If you want MORE smoothing than the KF implies, reduce Q in the smoother
- If you want LESS smoothing, increase Q in the smoother

**Empirical tuning approach**:
```python
# Test range of Q multipliers:
for q_scale in [0.5, 1.0, 2.0, 5.0, 10.0]:
    Q_smooth = Q_base * q_scale
    # Run smoother with Q_smooth
    # Evaluate HOTA
```

### 6.4 Interaction with Existing Post-Processing

UCMCTrack currently applies (in `eval/interpolation.py`):
1. `merge_fragments` (iterative, 3x)
2. `optimize_global_assignment`
3. Another `merge_fragments`
4. Short track removal (< 25 frames)
5. DTI (linear interpolation for gaps < 20 frames)

**Where to insert RTS smoothing**:
- **After step 5**: Replace DTI with RTS gap-fill (Strategy C)
- **After step 5**: Add smoothing on top of DTI (Strategy A or D)
- **Replace step 5 entirely**: Use RTS as the sole gap-filling + smoothing method

**Recommended integration point**: Replace the DTI loop in the `dti()` function:
```python
# In eval/interpolation.py, replace the DTI section with:
if n_frame > n_min:
    tracklet_smoothed = rts_interpolate_gaps(tracklet, fps=fps, wx=wx, wy=wy)
    tracklet_dti = tracklet_smoothed
```

### 6.5 Computational Cost

RTS smoother is O(T * n^3) per track, where T = track length and n = state dimension (4).

For DanceTrack:
- Average track length: ~200 frames
- Number of tracks per sequence: ~20-50
- Per track: 200 * 4^3 = 12,800 operations (trivial)
- Per sequence: ~640,000 operations (< 1ms)

**Conclusion**: RTS smoothing adds negligible computational cost to post-processing. The bottleneck is merge_fragments and global_opt, not smoothing.

### 6.6 Edge Cases

1. **Very short tracks** (< 5 frames): Smoother may not have enough data. Skip smoothing for tracks shorter than a minimum length.

2. **Tracks starting or ending with gaps**: The smoother handles this naturally -- the first/last observed frames anchor the estimate.

3. **Very long gaps** (> 20 frames): Process noise accumulates quadratically with gap length. For very long gaps, the smoother essentially interpolates linearly (the prior dominates), similar to DTI but with proper uncertainty.

4. **Numerical issues with near-singular P**: Use `np.linalg.pinv` instead of `np.linalg.inv`, or add a small regularization term: `P_pred += 1e-8 * np.eye(4)`.

---

## References

- Rauch, H.E., Tung, F., & Striebel, C.T. (1965). "Maximum likelihood estimates of linear dynamic systems." AIAA Journal, 3(8), 1445-1450.
- Sarkka, S. (2008). "Unscented Rauch-Tung-Striebel Smoother." IEEE Trans. Automatic Control, 53(3), 845-849.
- Du, Y., Zhao, Z., Song, Y., et al. (2023). "StrongSORT: Make DeepSORT Great Again." IEEE Trans. Multimedia.
- Labbe, R. "Kalman and Bayesian Filters in Python." Chapter 13: Smoothing. https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python
- FilterPy documentation: https://filterpy.readthedocs.io/en/latest/
- Sarkka, S. "Bayesian Filtering and Smoothing." Cambridge University Press, 2013.
- Fraser, D.C. & Potter, J.E. (1969). "The optimum linear smoother as a combination of two optimum linear filters." IEEE Trans. Automatic Control.
- Yu, B.M. "Derivation of Extended Kalman Filtering and Smoothing Equations." https://users.ece.cmu.edu/~byronyu/papers/derive_eks.pdf
