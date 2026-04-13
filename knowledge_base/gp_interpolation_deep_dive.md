# GP Interpolation & Advanced Gap-Filling for Multi-Object Tracking

**Context**: UCMCTrack on DanceTrack, motion-only (no appearance/ReID). Current pipeline uses linear DTI (Disconnected Track Interpolation) with n_dti=20 frames max gap, followed by GSI (Gaussian smoothing sigma=0.5) on final output. Best HOTA=62.482. The GP interpolation would replace the DTI step BEFORE GSI is applied.

**Key finding**: StrongSORT's GSI is literally GP regression applied AFTER linear interpolation. Our current GSI (gaussian_filter1d sigma=0.5) is a simpler Gaussian smoothing kernel, not full GP regression. This document covers replacing our linear DTI with smarter interpolation methods.

**Reference implementation**: [StrongSORT GSI.py](https://github.com/dyhBUPT/StrongSORT/blob/master/GSI.py)

---

## 1. GP Regression Fundamentals for Trajectory Interpolation

### 1.1 The GP Regression Equations

A Gaussian Process defines a distribution over functions f(t), fully specified by a mean function m(t) and a covariance (kernel) function k(t, t'):

```
f(t) ~ GP(m(t), k(t, t'))
```

Given N observed time-position pairs {(t_1, y_1), ..., (t_N, y_N)} and query times t*, the GP posterior is:

```
Mean:     mu* = K(t*, t) @ K(t, t)^{-1} @ y
Variance: sigma* = K(t*, t*) - K(t*, t) @ K(t, t)^{-1} @ K(t, t*)
```

Where K(t, t) is the N x N kernel matrix between training points, K(t*, t) is the query-to-training kernel matrix.

**For trajectory gap-filling**: t = frame numbers of observed positions (before and after gap), y = the coordinate values at those frames, t* = the missing frame numbers in the gap.

### 1.2 Kernel Selection

#### RBF (Squared Exponential)

```
k(t_i, t_j) = sigma^2 * exp(-||t_i - t_j||^2 / (2 * l^2))
```

- Infinitely differentiable -> produces VERY smooth functions
- Single hyperparameter: length scale l controls correlation range
- **Problem for tracking**: TOO smooth. Real human motion has velocity changes, accelerations. RBF over-smooths sharp direction changes common in dance.

#### Matern 3/2 (nu=1.5)

```
k(r) = sigma^2 * (1 + sqrt(3)*r/l) * exp(-sqrt(3)*r/l)
```

- Once differentiable (C1 continuity)
- Allows sharper transitions than RBF
- May be too rough for smooth dance trajectories

#### Matern 5/2 (nu=2.5) -- RECOMMENDED

```
k(r) = sigma^2 * (1 + sqrt(5)*r/l + 5*r^2/(3*l^2)) * exp(-sqrt(5)*r/l)
```

- Twice differentiable (C2 continuity) -- matches physical plausibility of human motion
- Good balance: smooth enough for natural trajectories, flexible enough for direction changes
- **This is the best kernel for dance motion interpolation** because:
  1. Human motion is smooth but NOT infinitely differentiable
  2. Dancers change direction with finite jerk (third derivative exists but is bounded)
  3. C2 continuity matches the physics of musculoskeletal systems
  4. Less prone to overfitting than RBF on sparse observations

#### Periodic Kernel

```
k(t_i, t_j) = sigma^2 * exp(-2 * sin^2(pi * |t_i - t_j| / p) / l^2)
```

- Useful if dancers have periodic motion (oscillating arms, repetitive steps)
- Could be combined with Matern as: Matern52 + Periodic
- **Probably overkill** for gap-filling of 1-20 frames

#### Composite Kernels

```
k = ConstantKernel * Matern52 + WhiteKernel  # signal + noise
k = Matern52 + ConstantKernel * RBF           # short-range + long-range
```

The WhiteKernel component models observation noise (detection jitter). This is important because bbox coordinates from detectors are noisy.

### 1.3 Which Kernel for DanceTrack?

**Recommendation: Matern 5/2 with adaptive length scale**

StrongSORT uses RBF with an adaptive length scale:
```python
len_scale = np.clip(tau * np.log(tau**3 / len(tracks)), tau**-1, tau**2)
```

This adapts the smoothing based on track length -- longer tracks get more smoothing. For our case:
- **Short gaps (1-5 frames)**: length scale ~3-5 frames. The GP will be close to linear.
- **Long gaps (5-20 frames)**: length scale ~5-15 frames. The GP can model curvature.

### 1.4 Joint GP vs Independent GPs

**Independent GPs** (fit separate GP for each of x, y, w, h):
- Simpler, faster, no cross-correlation modeling
- Works well because x, y, w, h are roughly independent conditioned on time
- **This is what StrongSORT does and what we should do**

**Joint (Multi-output) GP**:
- Models correlations between coordinates (e.g., x and y are correlated during diagonal motion)
- Uses an Intrinsic Coregionalization Model (ICM) or Linear Model of Coregionalization (LMC)
- O(n^3 * d^3) where d=4 coordinates -- much slower
- **Not worth it** for gap-filling where we have few observations

### 1.5 Computational Cost

GP regression is O(n^3) where n = number of observations used for fitting.

For our use case:
- Each gap uses observations from the SAME track only
- Typical: 5-50 observations per track near a gap (using context window)
- n=50 -> 50^3 = 125,000 operations per GP fit. Negligible.
- We fit 4 GPs per gap (one per coordinate)
- A typical DanceTrack sequence has ~50-200 gaps to fill

**Total cost**: ~200 gaps * 4 coords * O(50^3) = ~10 billion ops. At modern CPU speed (~10 GHz effective), this is ~1 second. **Completely feasible.**

**sklearn overhead warning**: sklearn's GPR has Python overhead per fit call. For many small GPs, this overhead dominates. Consider:
1. Batch processing (vectorized numpy implementation)
2. Using scipy's `cho_solve` directly instead of sklearn for speed
3. Pre-computing kernel matrices

---

## 2. Alternative Interpolation Methods (Comprehensive Comparison)

### 2.1 Linear Interpolation (Current Baseline)

```python
def linear_interp(t_obs, y_obs, t_query):
    """Current DTI method. Simple linear interpolation between endpoints."""
    # t_obs: [t_left, t_right] -- two endpoints
    # y_obs: [y_left, y_right] -- bbox coords at endpoints
    slope = (y_obs[1] - y_obs[0]) / (t_obs[1] - t_obs[0])
    return y_obs[0] + slope * (t_query - t_obs[0])
```

**Characteristics**:
- C0 continuity only (position continuous, velocity discontinuous at endpoints)
- Cannot model curvature -- assumes constant velocity through gap
- Fast: O(1) per query point
- **Best for very short gaps** (1-3 frames) where curvature is negligible

**Code for eval/interpolation.py**:
```python
# Already implemented in current DTI (lines 66-72)
curr_bbox = (curr_frame - left_frame) * (right_bbox - left_bbox) / \
            (right_frame - left_frame) + left_bbox
```

### 2.2 Cubic Spline (scipy.interpolate.CubicSpline)

```python
from scipy.interpolate import CubicSpline

def cubic_spline_interp(t_obs, y_obs, t_query):
    """
    Cubic spline through ALL observed points of the track.
    C2 continuous (position, velocity, acceleration all continuous).
    
    t_obs: array of ALL observed frame numbers for this track
    y_obs: array of coordinate values at those frames
    t_query: array of missing frame numbers to interpolate
    """
    cs = CubicSpline(t_obs, y_obs, bc_type='not-a-knot')
    return cs(t_query)
```

**Characteristics**:
- C2 continuity -- smooth velocity AND acceleration
- Uses ALL observations, not just gap endpoints
- **Can oscillate/overshoot** with noisy data (Runge phenomenon)
- Natural boundary conditions assume zero second derivative at endpoints
- `bc_type='not-a-knot'` is usually better for interior interpolation

**Suitability for tracking**: GOOD for smooth trajectories, but overshoots are dangerous for bounding boxes (could produce negative widths or heights).

### 2.3 Cubic Hermite Spline (endpoint derivatives)

```python
from scipy.interpolate import CubicHermiteSpline

def cubic_hermite_interp(t_obs, y_obs, t_query, window=3):
    """
    Cubic Hermite using estimated endpoint derivatives.
    Uses a window of observations to estimate velocity at gap boundaries.
    """
    # Estimate derivatives at gap boundaries using finite differences
    # Use 'window' observations before/after gap
    n = len(t_obs)
    
    # Forward difference for left endpoint velocity
    if n >= 2:
        dy_left = (y_obs[1] - y_obs[0]) / (t_obs[1] - t_obs[0])
        dy_right = (y_obs[-1] - y_obs[-2]) / (t_obs[-1] - t_obs[-2])
    else:
        dy_left = dy_right = 0.0
    
    chs = CubicHermiteSpline(t_obs, y_obs, 
                              dydx=np.gradient(y_obs, t_obs))
    return chs(t_query)
```

**Characteristics**:
- C1 continuity (velocity continuous, acceleration may jump)
- Uses endpoint derivative information -- velocity-aware
- No oscillation between knots (if derivatives are well-estimated)
- Requires derivative estimation, which adds noise sensitivity

### 2.4 Minimum-Jerk Trajectory (Quintic Polynomial)

```python
def minimum_jerk_interp(t_start, t_end, y_start, y_end, t_query,
                         v_start=0.0, v_end=0.0, a_start=0.0, a_end=0.0):
    """
    Minimum jerk trajectory: 5th-order polynomial minimizing integral of jerk^2.
    Biomechanically motivated -- human motion tends to minimize jerk.
    
    When v_start=v_end=a_start=a_end=0, simplifies to:
    y(tau) = y_start + (y_end - y_start) * (10*tau^3 - 15*tau^4 + 6*tau^5)
    where tau = (t - t_start) / (t_end - t_start)
    """
    tau = (t_query - t_start) / (t_end - t_start)  # Normalize to [0, 1]
    d = t_end - t_start
    
    # Simple version (zero boundary velocity/acceleration):
    # position = y_start + (y_end - y_start) * (10*tau**3 - 15*tau**4 + 6*tau**5)
    
    # Full version with boundary conditions:
    # Solve the 6-coefficient system: y(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
    # Boundary conditions: y(0), y'(0), y''(0), y(d), y'(d), y''(d)
    a0 = y_start
    a1 = v_start
    a2 = a_start / 2.0
    a3 = (20*(y_end - y_start) - (8*v_end + 12*v_start)*d - (3*a_start - a_end)*d**2) / (2*d**3)
    a4 = (30*(y_start - y_end) + (14*v_end + 16*v_start)*d + (3*a_start - 2*a_end)*d**2) / (2*d**4)
    a5 = (12*(y_end - y_start) - 6*(v_end + v_start)*d - (a_start - a_end)*d**2) / (2*d**5)
    
    t_rel = t_query - t_start
    return a0 + a1*t_rel + a2*t_rel**2 + a3*t_rel**3 + a4*t_rel**4 + a5*t_rel**5


def minimum_jerk_simple(y_start, y_end, t_query_normalized):
    """
    Simplified minimum jerk: assumes zero velocity and acceleration at endpoints.
    t_query_normalized: array in [0, 1] range.
    """
    tau = t_query_normalized
    return y_start + (y_end - y_start) * (10*tau**3 - 15*tau**4 + 6*tau**5)
```

**Characteristics**:
- C2+ continuity (smooth up to acceleration; jerk is piecewise continuous)
- **Biomechanically motivated**: Flash & Hogan (1985) showed human arm movements minimize jerk
- Produces bell-shaped velocity profiles -- matches natural dance motion
- Only uses 2 boundary points (like linear), but produces MUCH smoother paths
- **Zero-velocity version is too conservative** -- assumes stopping at gap boundaries
- **Full version needs derivative estimates** at boundaries (from adjacent observations)

**Suitability for DanceTrack**: EXCELLENT. Dance is human motion, and minimum-jerk is the gold standard for human motion modeling. The key question is whether zero-velocity boundaries or estimated-velocity boundaries work better.

### 2.5 Akima Interpolation

```python
from scipy.interpolate import Akima1DInterpolator

def akima_interp(t_obs, y_obs, t_query):
    """
    Akima interpolation: locally-determined cubic polynomials.
    Uses a weighted average of slopes from 5 neighboring points.
    Less oscillation than CubicSpline, more smooth than PCHIP.
    """
    akima = Akima1DInterpolator(t_obs, y_obs)
    return akima(t_query)
```

**Characteristics**:
- C1 continuity (first derivative continuous)
- Local method: each polynomial determined by 5 nearest data points
- **Less oscillation** than cubic spline
- More smooth than PCHIP (doesn't aggressively flatten near extrema)
- Needs at least 5 data points (may not work for very short tracks)

**Suitability for tracking**: GOOD middle ground. Works well when you have enough observations near the gap.

### 2.6 PCHIP Interpolation (Monotone-Preserving)

```python
from scipy.interpolate import PchipInterpolator

def pchip_interp(t_obs, y_obs, t_query):
    """
    Piecewise Cubic Hermite Interpolating Polynomial.
    Preserves monotonicity -- NEVER overshoots between data points.
    """
    pchip = PchipInterpolator(t_obs, y_obs)
    return pchip(t_query)
```

**Characteristics**:
- C1 continuity (velocity continuous, acceleration may jump)
- **Monotonicity-preserving**: if data increases between two points, interpolant increases too
- **No overshoot EVER** -- critical for bounding box width/height (prevents negative values)
- Aggressively flattens near local extrema (velocity goes to zero)
- Uses local information (not global like CubicSpline)

**Suitability for tracking**: EXCELLENT for w, h coordinates (which should change slowly and monotonically). May be too conservative for x, y (which can oscillate in dance motion).

### 2.7 B-Spline Interpolation

```python
from scipy.interpolate import make_interp_spline

def bspline_interp(t_obs, y_obs, t_query, degree=3):
    """
    B-spline interpolation with configurable degree.
    degree=3: cubic B-spline (C2 continuous)
    degree=5: quintic B-spline (C4 continuous)
    """
    # Need at least degree+1 points
    k = min(degree, len(t_obs) - 1)
    bspl = make_interp_spline(t_obs, y_obs, k=k)
    return bspl(t_query)
```

**Characteristics**:
- C(k-1) continuity for degree k
- Flexible degree control
- Uses all observations
- Can oscillate like CubicSpline for high degrees
- Degree 3 is equivalent to natural cubic spline with certain boundary conditions

### 2.8 Savitzky-Golay Filter

```python
from scipy.signal import savgol_filter

def savgol_smooth(y_full, window_length=7, polyorder=3):
    """
    Savitzky-Golay: fits local polynomials in a sliding window.
    This is a SMOOTHING method, not an interpolation method.
    Apply AFTER interpolation to smooth the combined trajectory.
    
    window_length: must be odd, >= polyorder + 1
    polyorder: degree of local polynomial
    """
    if len(y_full) < window_length:
        window_length = len(y_full) if len(y_full) % 2 == 1 else len(y_full) - 1
    if window_length < polyorder + 2:
        return y_full
    return savgol_filter(y_full, window_length, polyorder)
```

**Characteristics**:
- Smoothing filter, not interpolator -- requires evenly-spaced data
- Preserves higher moments (doesn't bias peaks like moving average)
- Local: each point depends only on its window of neighbors
- **Use case**: Apply after gap-filling to smooth the joint trajectory
- Could replace our current GSI (gaussian_filter1d sigma=0.5)

### 2.9 Whittaker Smoother

```python
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

def whittaker_smooth(y, lam=1.0, d=2):
    """
    Whittaker smoother: penalized least squares.
    Balances fidelity to data vs smoothness (d-th derivative penalty).
    
    y: data array (must be complete -- interpolate first)
    lam: smoothing parameter (higher = smoother)
    d: derivative order to penalize (2 = penalize curvature)
    """
    m = len(y)
    E = sparse.eye(m, format='csc')
    D = sparse.diff(E, n=d, format='csc')
    W = E  # uniform weights (could weight observed vs interpolated differently)
    Z = W + lam * D.T @ D
    return spsolve(Z, y)
```

**Characteristics**:
- Global smoother: penalizes roughness across entire trajectory
- lambda controls smoothness-fidelity tradeoff
- **Key advantage**: can weight observed points MORE than interpolated points
- d=2 penalizes acceleration (curvature), d=3 penalizes jerk
- Efficient: sparse linear solve, O(n) for banded systems
- **Use case**: Could replace GSI as the final smoothing step

### 2.10 Kalman Smoother (RTS) -- Already Tried

We already tested RTS (Rauch-Tung-Striebel) smoothing. Result was **neutral** -- no HOTA improvement. The RTS smoother assumes a linear dynamical system (constant velocity/acceleration), which is too restrictive for dance motion. See `knowledge_base/rts_deep_dive.md`.

### Comparison Table

| Method              | Continuity | Uses Context | Overshoot Risk | Speed    | Best For           |
|---------------------|-----------|-------------|---------------|----------|-------------------|
| Linear              | C0        | 2 points    | None          | O(1)     | Short gaps (1-3)   |
| CubicSpline         | C2        | All points  | HIGH          | O(n)     | Smooth trajectories|
| Cubic Hermite       | C1        | 2pt + deriv | Low           | O(1)     | Velocity-aware     |
| Minimum Jerk        | C2+       | 2pt + deriv | None          | O(1)     | Human motion       |
| Akima               | C1        | 5 nearest   | Low           | O(n)     | General purpose    |
| PCHIP               | C1        | All points  | NONE          | O(n)     | w, h coordinates   |
| B-Spline            | C(k-1)    | All points  | Medium        | O(n)     | Flexible degree    |
| GP (Matern 5/2)     | C2        | Configurable| Low           | O(n^3)   | Uncertainty-aware  |
| Savitzky-Golay      | Smoothing | Window      | Low           | O(n)     | Post-smoothing     |
| Whittaker           | Smoothing | Global      | Low           | O(n)     | Weighted smoothing |
| RTS Kalman          | C1        | All points  | None          | O(n)     | Linear dynamics    |

---

## 3. Implementation Strategies

### Strategy A: GP on (cx, cy), Linear on (w, h)

**Rationale**: Center position has complex nonlinear dynamics (dancer moves in curves). Width and height change slowly and roughly linearly (scale changes are gradual).

```python
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import numpy as np

def strategy_a_gp_center_linear_wh(tracklet, gap_frames, context_window=10):
    """
    GP interpolation on (cx, cy), linear interpolation on (w, h).
    
    tracklet: (N, 10) array of observed detections for this track, sorted by frame
    gap_frames: array of frame numbers to fill
    context_window: number of observations before/after gap to use
    """
    frames = tracklet[:, 0]
    x1, y1, w, h = tracklet[:, 2], tracklet[:, 3], tracklet[:, 4], tracklet[:, 5]
    
    # Convert to center coordinates
    cx = x1 + w / 2
    cy = y1 + h / 2
    
    # Select context: observations near the gap
    gap_start = gap_frames[0]
    gap_end = gap_frames[-1]
    before_mask = frames < gap_start
    after_mask = frames > gap_end
    
    # Take up to context_window observations from each side
    before_idx = np.where(before_mask)[0][-context_window:]
    after_idx = np.where(after_mask)[0][:context_window]
    ctx_idx = np.concatenate([before_idx, after_idx])
    
    t_obs = frames[ctx_idx].reshape(-1, 1)
    t_query = gap_frames.reshape(-1, 1)
    
    # GP on cx, cy
    kernel = ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(noise_level=1.0)
    
    gpr = GPR(kernel=kernel, n_restarts_optimizer=2, normalize_y=True)
    
    gpr.fit(t_obs, cx[ctx_idx])
    cx_interp = gpr.predict(t_query)
    
    gpr.fit(t_obs, cy[ctx_idx])
    cy_interp = gpr.predict(t_query)
    
    # Linear on w, h (just use gap endpoints)
    left_idx = before_idx[-1]
    right_idx = after_idx[0]
    t_left, t_right = frames[left_idx], frames[right_idx]
    
    frac = (gap_frames - t_left) / (t_right - t_left)
    w_interp = w[left_idx] + frac * (w[right_idx] - w[left_idx])
    h_interp = h[left_idx] + frac * (h[right_idx] - h[left_idx])
    
    # Convert back to (x1, y1, w, h)
    x1_interp = cx_interp - w_interp / 2
    y1_interp = cy_interp - h_interp / 2
    
    return x1_interp, y1_interp, w_interp, h_interp
```

**Pros**: Models the most complex dynamics (center motion) with GP. Keeps w, h simple and safe.
**Cons**: Still linear for w, h which is fine since they change slowly.

### Strategy B: GP on All 4 Coordinates Independently

```python
def strategy_b_gp_all_coords(tracklet, gap_frames, context_window=10, tau=10):
    """
    GP interpolation on all 4 bbox coordinates independently.
    This is closest to the StrongSORT GSI approach.
    """
    frames = tracklet[:, 0]
    
    gap_start = gap_frames[0]
    gap_end = gap_frames[-1]
    before_idx = np.where(frames < gap_start)[0][-context_window:]
    after_idx = np.where(frames > gap_end)[0][:context_window]
    ctx_idx = np.concatenate([before_idx, after_idx])
    
    t_obs = frames[ctx_idx].reshape(-1, 1)
    t_query = gap_frames.reshape(-1, 1)
    
    # Adaptive length scale a la StrongSORT
    n_ctx = len(ctx_idx)
    len_scale = np.clip(tau * np.log(tau**3 / n_ctx), tau**-1, tau**2)
    
    # Use RBF like StrongSORT or Matern 5/2
    kernel = Matern(length_scale=len_scale, length_scale_bounds='fixed', nu=2.5)
    gpr = GPR(kernel=kernel)
    
    results = {}
    for col, name in [(2, 'x1'), (3, 'y1'), (4, 'w'), (5, 'h')]:
        gpr.fit(t_obs, tracklet[ctx_idx, col])
        results[name] = gpr.predict(t_query)
    
    return results['x1'], results['y1'], results['w'], results['h']
```

**Pros**: Full GP treatment of all coordinates. Adaptive smoothing.
**Cons**: GP may over-smooth w, h. More computation (4x GP fits).

### Strategy C: GP on (cx, cy), Cubic Spline on (w, h)

```python
from scipy.interpolate import PchipInterpolator

def strategy_c_gp_center_pchip_wh(tracklet, gap_frames, context_window=10):
    """
    GP on center coordinates, PCHIP on width/height.
    PCHIP is monotone-preserving: prevents w, h from going negative.
    """
    frames = tracklet[:, 0]
    x1, y1, w, h = tracklet[:, 2], tracklet[:, 3], tracklet[:, 4], tracklet[:, 5]
    cx = x1 + w / 2
    cy = y1 + h / 2
    
    gap_start, gap_end = gap_frames[0], gap_frames[-1]
    before_idx = np.where(frames < gap_start)[0][-context_window:]
    after_idx = np.where(frames > gap_end)[0][:context_window]
    ctx_idx = np.concatenate([before_idx, after_idx])
    
    t_obs = frames[ctx_idx].reshape(-1, 1)
    t_query = gap_frames.reshape(-1, 1)
    
    # GP on cx, cy
    kernel = ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(noise_level=1.0)
    gpr = GPR(kernel=kernel, n_restarts_optimizer=2, normalize_y=True)
    
    gpr.fit(t_obs, cx[ctx_idx])
    cx_interp = gpr.predict(t_query)
    gpr.fit(t_obs, cy[ctx_idx])
    cy_interp = gpr.predict(t_query)
    
    # PCHIP on w, h (monotone-preserving, no overshoot)
    t_obs_flat = frames[ctx_idx]
    pchip_w = PchipInterpolator(t_obs_flat, w[ctx_idx])
    pchip_h = PchipInterpolator(t_obs_flat, h[ctx_idx])
    w_interp = pchip_w(gap_frames)
    h_interp = pchip_h(gap_frames)
    
    # Clamp w, h to be positive
    w_interp = np.maximum(w_interp, 1.0)
    h_interp = np.maximum(h_interp, 1.0)
    
    x1_interp = cx_interp - w_interp / 2
    y1_interp = cy_interp - h_interp / 2
    
    return x1_interp, y1_interp, w_interp, h_interp
```

**Pros**: Best method for each coordinate type. PCHIP guarantees safe w, h values.
**Cons**: Slightly more complex pipeline.

### Strategy D: Gap-Length Adaptive Interpolation

```python
def strategy_d_adaptive(tracklet, gap_frames, context_window=10):
    """
    Different interpolation for different gap lengths.
    Short gaps: simple methods (less data to work with, less error from linear).
    Long gaps: complex methods (more curvature to model).
    """
    gap_len = len(gap_frames)
    
    if gap_len <= 3:
        # Short gap: linear is fine, curvature is negligible
        return linear_interp_endpoints(tracklet, gap_frames)
    
    elif gap_len <= 8:
        # Medium gap: minimum jerk (smooth but endpoint-only)
        return minimum_jerk_fill(tracklet, gap_frames)
    
    else:
        # Long gap: GP with context (need curvature modeling)
        return strategy_a_gp_center_linear_wh(tracklet, gap_frames, context_window)


def linear_interp_endpoints(tracklet, gap_frames):
    """Linear interpolation using just the two endpoints around the gap."""
    frames = tracklet[:, 0]
    left_idx = np.where(frames < gap_frames[0])[0][-1]
    right_idx = np.where(frames > gap_frames[-1])[0][0]
    
    t_left, t_right = frames[left_idx], frames[right_idx]
    frac = (gap_frames - t_left) / (t_right - t_left)
    
    interp = np.zeros((len(gap_frames), 4))
    for i, col in enumerate([2, 3, 4, 5]):
        interp[:, i] = tracklet[left_idx, col] + frac * (tracklet[right_idx, col] - tracklet[left_idx, col])
    
    return interp[:, 0], interp[:, 1], interp[:, 2], interp[:, 3]


def minimum_jerk_fill(tracklet, gap_frames):
    """Minimum jerk interpolation with velocity estimation at endpoints."""
    frames = tracklet[:, 0]
    left_idx = np.where(frames < gap_frames[0])[0][-1]
    right_idx = np.where(frames > gap_frames[-1])[0][0]
    
    t_start = frames[left_idx]
    t_end = frames[right_idx]
    
    # Estimate velocities from adjacent observations
    v_start = np.zeros(4)
    v_end = np.zeros(4)
    
    if left_idx > 0:
        dt = frames[left_idx] - frames[left_idx - 1]
        if dt > 0 and dt < 10:  # reasonable gap
            for i, col in enumerate([2, 3, 4, 5]):
                v_start[i] = (tracklet[left_idx, col] - tracklet[left_idx-1, col]) / dt
    
    if right_idx < len(frames) - 1:
        dt = frames[right_idx + 1] - frames[right_idx]
        if dt > 0 and dt < 10:
            for i, col in enumerate([2, 3, 4, 5]):
                v_end[i] = (tracklet[right_idx+1, col] - tracklet[right_idx, col]) / dt
    
    results = []
    for i, col in enumerate([2, 3, 4, 5]):
        interp = minimum_jerk_interp(
            t_start, t_end,
            tracklet[left_idx, col], tracklet[right_idx, col],
            gap_frames,
            v_start=v_start[i], v_end=v_end[i]
        )
        results.append(interp)
    
    return results[0], results[1], results[2], results[3]
```

**Pros**: Optimal method for each gap size. Avoids GP overhead for short gaps.
**Cons**: Three code paths to maintain. Thresholds (3, 8) need tuning.

### Strategy E: Multi-Observation Context Window

```python
def strategy_e_context_window(tracklet, gap_frames, n_before=5, n_after=5):
    """
    Use MULTIPLE observations before and after the gap, not just 1.
    This is the KEY improvement over basic DTI which only uses 2 endpoints.
    
    Even with simple CubicSpline, using 5 observations on each side
    captures the trajectory curvature much better than 2 endpoints.
    """
    frames = tracklet[:, 0]
    
    gap_start, gap_end = gap_frames[0], gap_frames[-1]
    before_idx = np.where(frames < gap_start)[0][-n_before:]
    after_idx = np.where(frames > gap_end)[0][:n_after]
    ctx_idx = np.concatenate([before_idx, after_idx])
    
    if len(ctx_idx) < 4:
        # Not enough context, fall back to linear
        return linear_interp_endpoints(tracklet, gap_frames)
    
    t_obs = frames[ctx_idx]
    
    results = []
    for col in [2, 3, 4, 5]:
        y_obs = tracklet[ctx_idx, col]
        # CubicSpline with multiple observations
        cs = CubicSpline(t_obs, y_obs, bc_type='not-a-knot')
        results.append(cs(gap_frames))
    
    return results[0], results[1], results[2], results[3]
```

**Pros**: Biggest conceptual improvement -- current DTI uses only 2 points!
**Cons**: CubicSpline can oscillate. Need to validate context window sizes.

### Strategy F: Velocity-Aware Interpolation

```python
def strategy_f_velocity_aware(tracklet, gap_frames, method='hermite'):
    """
    Use endpoint velocities estimated from nearby observations.
    The velocity provides critical information about trajectory direction.
    """
    frames = tracklet[:, 0]
    left_idx = np.where(frames < gap_frames[0])[0][-1]
    right_idx = np.where(frames > gap_frames[-1])[0][0]
    
    # Estimate velocity at left endpoint (use 3-point backward difference)
    v_left = np.zeros(4)
    v_right = np.zeros(4)
    
    # Left velocity: use up to 3 observations before gap
    before_idx = np.where(frames < gap_frames[0])[0]
    if len(before_idx) >= 2:
        # Linear regression on last few points for robust velocity
        t_before = frames[before_idx[-3:]]
        for i, col in enumerate([2, 3, 4, 5]):
            y_before = tracklet[before_idx[-3:], col]
            if len(t_before) >= 2:
                # Simple linear fit: y = a + b*t, velocity = b
                coeffs = np.polyfit(t_before, y_before, 1)
                v_left[i] = coeffs[0]
    
    # Right velocity: use up to 3 observations after gap
    after_idx = np.where(frames > gap_frames[-1])[0]
    if len(after_idx) >= 2:
        t_after = frames[after_idx[:3]]
        for i, col in enumerate([2, 3, 4, 5]):
            y_after = tracklet[after_idx[:3], col]
            if len(t_after) >= 2:
                coeffs = np.polyfit(t_after, y_after, 1)
                v_right[i] = coeffs[0]
    
    t_start = frames[left_idx]
    t_end = frames[right_idx]
    
    if method == 'hermite':
        # Cubic Hermite with estimated velocities
        from scipy.interpolate import CubicHermiteSpline
        results = []
        for i, col in enumerate([2, 3, 4, 5]):
            t_pts = np.array([t_start, t_end])
            y_pts = np.array([tracklet[left_idx, col], tracklet[right_idx, col]])
            dy_pts = np.array([v_left[i], v_right[i]])
            chs = CubicHermiteSpline(t_pts, y_pts, dy_pts)
            results.append(chs(gap_frames))
        return results[0], results[1], results[2], results[3]
    
    elif method == 'min_jerk':
        # Minimum jerk with estimated velocities
        results = []
        for i, col in enumerate([2, 3, 4, 5]):
            interp = minimum_jerk_interp(
                t_start, t_end,
                tracklet[left_idx, col], tracklet[right_idx, col],
                gap_frames,
                v_start=v_left[i], v_end=v_right[i]
            )
            results.append(interp)
        return results[0], results[1], results[2], results[3]
```

**Pros**: Uses derivative info for better trajectory shape. No extra observations needed.
**Cons**: Velocity estimation is noisy. Polynomial blow-up possible with bad estimates.

---

## 4. sklearn GP API: Practical Details

### 4.1 Basic Usage

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, ConstantKernel, WhiteKernel, DotProduct
)
import numpy as np

# Training data: frame numbers and coordinate values
t_train = np.array([1, 2, 3, 10, 11, 12]).reshape(-1, 1)  # gap from 4-9
y_train = np.array([100, 103, 108, 145, 148, 150])  # x-coordinate

# Query: frames in the gap
t_query = np.arange(4, 10).reshape(-1, 1)

# Define kernel
kernel = ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(noise_level=1.0)

# Fit and predict
gpr = GaussianProcessRegressor(
    kernel=kernel,
    n_restarts_optimizer=3,  # restart optimization 3 times to avoid local minima
    normalize_y=True,        # subtract mean of y before fitting (important!)
    alpha=1e-6               # numerical stability (added to diagonal of K)
)
gpr.fit(t_train, y_train)
y_pred, y_std = gpr.predict(t_query, return_std=True)

# y_pred: predicted coordinates at gap frames
# y_std: uncertainty (useful for detecting unreliable interpolations)
```

### 4.2 Kernel Choices for 1D Time Series

```python
# Option 1: RBF (StrongSORT default) -- very smooth
kernel_rbf = RBF(length_scale=5.0, length_scale_bounds=(1.0, 50.0))

# Option 2: Matern 5/2 (recommended) -- smooth but allows sharp turns
kernel_m52 = Matern(length_scale=5.0, nu=2.5, length_scale_bounds=(1.0, 50.0))

# Option 3: Matern 3/2 -- rougher, for very jerky motion
kernel_m32 = Matern(length_scale=5.0, nu=1.5, length_scale_bounds=(1.0, 50.0))

# Option 4: Signal + noise (most realistic)
kernel_full = (
    ConstantKernel(100.0, (1.0, 1e4)) *  # signal variance
    Matern(length_scale=5.0, nu=2.5, length_scale_bounds=(1.0, 50.0)) +
    WhiteKernel(noise_level=2.0, noise_level_bounds=(0.1, 10.0))  # detection noise
)

# Option 5: Fixed kernel (no optimization -- faster, deterministic)
kernel_fixed = Matern(length_scale=5.0, length_scale_bounds='fixed', nu=2.5)
```

### 4.3 Hyperparameter Optimization vs Fixed

**Optimized (default sklearn behavior)**:
- `n_restarts_optimizer=3`: restarts log-marginal-likelihood optimization 3 times
- Learns length_scale and noise_level from data
- **Slower**: Each GP fit involves multiple L-BFGS iterations
- **Better for long tracks** with many observations

**Fixed (StrongSORT approach)**:
- Set `length_scale_bounds='fixed'` on all kernel components
- Manually compute length scale from track properties (like StrongSORT's adaptive formula)
- **Much faster**: No optimization, just matrix solve
- **Better for our use case**: Many small GP fits, deterministic behavior

**Recommendation**: Use FIXED kernels with adaptive length scale for speed. Optimize only as a second experiment if fixed works.

### 4.4 Efficient Implementation for Many Small GPs

sklearn's GPR has significant Python overhead per `fit()` call. For hundreds of gaps:

```python
def fast_gp_predict(t_obs, y_obs, t_query, length_scale=5.0, noise=1.0):
    """
    Direct numpy implementation of GP prediction -- avoids sklearn overhead.
    Uses Matern 5/2 kernel.
    """
    # Matern 5/2 kernel
    def matern52(t1, t2, l):
        r = np.abs(t1[:, None] - t2[None, :])
        sqrt5r_l = np.sqrt(5) * r / l
        return (1 + sqrt5r_l + 5 * r**2 / (3 * l**2)) * np.exp(-sqrt5r_l)
    
    t_obs = t_obs.flatten()
    t_query = t_query.flatten()
    
    K = matern52(t_obs, t_obs, length_scale) + noise * np.eye(len(t_obs))
    K_star = matern52(t_query, t_obs, length_scale)
    
    # Solve K @ alpha = y using Cholesky
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
    
    return K_star @ alpha


def fast_gp_predict_with_variance(t_obs, y_obs, t_query, length_scale=5.0, noise=1.0):
    """Same as above but also returns predictive variance."""
    def matern52(t1, t2, l):
        r = np.abs(t1[:, None] - t2[None, :])
        sqrt5r_l = np.sqrt(5) * r / l
        return (1 + sqrt5r_l + 5 * r**2 / (3 * l**2)) * np.exp(-sqrt5r_l)
    
    t_obs = t_obs.flatten()
    t_query = t_query.flatten()
    
    K = matern52(t_obs, t_obs, length_scale) + noise * np.eye(len(t_obs))
    K_star = matern52(t_query, t_obs, length_scale)
    K_ss = matern52(t_query, t_query, length_scale)
    
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
    v = np.linalg.solve(L, K_star.T)
    
    mean = K_star @ alpha
    var = np.diag(K_ss) - np.sum(v**2, axis=0)
    
    return mean, np.sqrt(np.maximum(var, 0))
```

This is ~10-50x faster than sklearn for small (n < 50) problems.

---

## 5. Interaction with GSI Smoothing

### 5.1 Current Pipeline

```
Raw tracks -> merge_fragments -> global_opt -> merge_fragments ->
short track removal -> Linear DTI (fill gaps up to 20 frames) ->
GSI (gaussian_filter1d sigma=0.5) -> Final output
```

### 5.2 Should GP Replace DTI Entirely?

**Yes, GP should REPLACE linear DTI, not add another layer.**

The pipeline should be:
```
Raw tracks -> merge_fragments -> global_opt -> merge_fragments ->
short track removal -> GP/Advanced DTI (fill gaps) ->
GSI (gaussian_filter1d sigma=0.5) -> Final output
```

The GP interpolation produces gap-filled values. Then GSI smooths the ENTIRE trajectory (observed + interpolated) to reduce detection noise. These are complementary:
- GP/Advanced DTI: fills missing frames with better-than-linear estimates
- GSI: reduces high-frequency noise from the detector across all frames

### 5.3 Does GP + GSI Give Better Results Than Either Alone?

**Expected: Yes.**

- GP alone fills gaps more accurately than linear DTI, but doesn't smooth observed frames
- GSI alone smooths everything but with equal treatment of observed and interpolated
- GP + GSI: GP provides better gap fills, then GSI globally smooths

However, there's a subtlety: if GP already produces very smooth interpolants (e.g., with large length scale), then GSI on top might over-smooth. Consider:
1. **GP (rougher kernel) + GSI**: GP handles curvature, GSI smooths noise
2. **GP (smooth kernel) + no GSI**: GP does both jobs
3. **GP (moderate) + lighter GSI (sigma=0.3)**: balanced approach

### 5.4 Should GP Parameters Change When Followed by GSI?

**Yes.** When GSI follows:
- Use a **slightly rougher** GP kernel (smaller length scale or Matern 3/2 instead of 5/2)
- This lets GP capture curvature without worrying about high-frequency noise
- GSI then handles the noise reduction
- **Think of it as separation of concerns**: GP handles trajectory shape, GSI handles noise

When GP is the ONLY post-processing:
- Use a **smoother** kernel (larger length scale or RBF)
- GP must both interpolate AND denoise
- Set WhiteKernel noise_level higher to absorb detection noise

### 5.5 StrongSORT's Approach (for reference)

StrongSORT does BOTH in sequence:
1. **Linear interpolation** first (fill the gaps)
2. **GP smoothing** on the entire track (observed + interpolated)

This is different from our proposal. StrongSORT's GP operates on the COMPLETE track as a smoother, not as an interpolator. The GP sees the linearly-interpolated points as "observations" and smooths through all of them.

Our approach is more principled: use GP for interpolation (where it can model curvature), then Gaussian smoothing for denoising.

---

## 6. Potential Issues

### 6.1 Overfitting with Too Few Observations Near Gap

**Problem**: If there are only 2-3 observations before/after a gap, GP has very few training points. With hyperparameter optimization, the GP might fit noise.

**Mitigation**:
- Use fixed kernel hyperparameters (no optimization) for short tracks
- Fall back to linear interpolation when context window < 4 points
- Add a prior mean function (e.g., linear trend) to GP

```python
# Minimum context check
if len(ctx_idx) < 4:
    # Fall back to linear
    return linear_interp_endpoints(tracklet, gap_frames)
```

### 6.2 GP Extrapolation at Track Start/End

**Problem**: GP predictions outside the training data range are unreliable. If a track starts with a gap (no observations before), or ends with one (no observations after), GP extrapolates poorly.

**Mitigation**:
- Never use GP for extrapolation -- only interpolation (observations on both sides)
- For start/end gaps, use linear extrapolation from nearest observations
- Set confidence threshold: reject GP interpolation if predictive std > threshold

```python
# Check for one-sided gaps (extrapolation)
if len(before_idx) == 0 or len(after_idx) == 0:
    # This is extrapolation, not interpolation -- use linear
    return linear_interp_endpoints(tracklet, gap_frames)
```

### 6.3 Computational Cost for Long Tracks

**Problem**: O(n^3) per GP fit. With context_window=50, this is 125K ops. But with context_window=200, it's 8M ops per fit.

**Mitigation**:
- Cap context window at 10-20 observations per side (sufficient for curvature estimation)
- Use the direct numpy implementation (Section 4.4) instead of sklearn
- The total cost is still small: ~200 gaps * 4 coords * O(20^3) = ~6.4M ops

### 6.4 Numerical Stability of GP Covariance Matrix

**Problem**: The kernel matrix K can become ill-conditioned (nearly singular) when observations are very close in time or when the length scale is very large relative to the data range.

**Mitigation**:
- Always add a noise term: `alpha=1e-6` in sklearn, or `noise * I` in custom implementation
- Use WhiteKernel to explicitly model observation noise
- Use Cholesky decomposition (more stable than matrix inverse)
- Check condition number: if `cond(K) > 1e12`, increase noise

```python
# Stability check
K = matern52(t_obs, t_obs, length_scale) + noise * np.eye(len(t_obs))
if np.linalg.cond(K) > 1e12:
    noise *= 10  # increase noise for stability
    K = matern52(t_obs, t_obs, length_scale) + noise * np.eye(len(t_obs))
```

### 6.5 Bounding Box Validity

**Problem**: Interpolated w, h could become negative or very small.

**Mitigation**:
- Use PCHIP for w, h (monotone-preserving, no overshoot)
- Clamp minimum: `w = max(w, 1.0)`, `h = max(h, 1.0)`
- Sanity check: if interpolated bbox area > 2x or < 0.5x average of track, use linear fallback

### 6.6 Interaction with merge_fragments

**Problem**: merge_fragments runs BEFORE DTI. If it merges two fragments with a 50-frame gap, the DTI (n_dti=20) won't fill the entire gap. But if we change n_dti, we might fill gaps that shouldn't be filled.

**Current behavior**: merge_fragments merges tracks with max_gap=100 but DTI only fills gaps up to 20 frames. This means merged tracks can have unfilled gaps of 21-100 frames.

**Recommendation**: Keep n_dti=20 for now. The GP interpolation improves QUALITY of fills, not quantity.

---

## 7. Complete Drop-In Replacement for eval/interpolation.py

Here is the complete function that replaces the DTI loop (lines 56-72 of the current code):

```python
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline, Akima1DInterpolator

def advanced_dti(tracklet, n_dti=20, method='gp_matern', context_window=10):
    """
    Advanced Disconnected Track Interpolation.
    Drop-in replacement for the linear DTI loop in eval/interpolation.py.
    
    Parameters
    ----------
    tracklet : np.ndarray, shape (N, 10)
        Track data sorted by frame number. Columns: frame, id, x1, y1, w, h, score, -1, -1, -1
    n_dti : int
        Maximum gap (in frames) to interpolate.
    method : str
        One of: 'linear', 'cubic_spline', 'pchip', 'akima', 'min_jerk', 'min_jerk_vel',
                'gp_rbf', 'gp_matern', 'gp_matern_fixed', 'hermite', 'adaptive'
    context_window : int
        Number of observations before/after gap to use for context-aware methods.
    
    Returns
    -------
    frames_dti : dict mapping frame_number -> np.array([x1, y1, w, h])
    """
    n_frame = tracklet.shape[0]
    frames = tracklet[:, 0]
    frames_dti = {}
    
    # Find all gaps
    gaps = []
    for i in range(1, n_frame):
        left_frame = frames[i - 1]
        right_frame = frames[i]
        if 1 < right_frame - left_frame < n_dti:
            gaps.append((i - 1, i, int(left_frame), int(right_frame)))
    
    if not gaps:
        return frames_dti
    
    for left_idx, right_idx, left_frame, right_frame in gaps:
        gap_frames = np.arange(left_frame + 1, right_frame)
        num_bi = len(gap_frames)
        
        if method == 'linear':
            # Current baseline
            right_bbox = tracklet[right_idx, 2:6]
            left_bbox = tracklet[left_idx, 2:6]
            for j, f in enumerate(gap_frames, 1):
                curr_bbox = (f - left_frame) * (right_bbox - left_bbox) / (right_frame - left_frame) + left_bbox
                frames_dti[f] = curr_bbox
        
        elif method == 'min_jerk':
            # Minimum jerk with zero boundary velocity
            tau = (gap_frames - left_frame) / (right_frame - left_frame)
            weight = 10*tau**3 - 15*tau**4 + 6*tau**5
            for col_i in range(4):
                col = col_i + 2
                y_start = tracklet[left_idx, col]
                y_end = tracklet[right_idx, col]
                for j, f in enumerate(gap_frames):
                    if f not in frames_dti:
                        frames_dti[f] = np.zeros(4)
                    frames_dti[f][col_i] = y_start + (y_end - y_start) * weight[j]
        
        elif method == 'min_jerk_vel':
            # Minimum jerk with estimated boundary velocities
            v_left = np.zeros(4)
            v_right = np.zeros(4)
            
            # Estimate left velocity
            if left_idx > 0:
                dt = frames[left_idx] - frames[left_idx - 1]
                if 0 < dt < 10:
                    v_left = (tracklet[left_idx, 2:6] - tracklet[left_idx - 1, 2:6]) / dt
            
            # Estimate right velocity
            if right_idx < n_frame - 1:
                dt = frames[right_idx + 1] - frames[right_idx]
                if 0 < dt < 10:
                    v_right = (tracklet[right_idx + 1, 2:6] - tracklet[right_idx, 2:6]) / dt
            
            d = right_frame - left_frame
            for col_i in range(4):
                col = col_i + 2
                y_s = tracklet[left_idx, col]
                y_e = tracklet[right_idx, col]
                vs = v_left[col_i]
                ve = v_right[col_i]
                
                # Fifth-order polynomial coefficients
                a0 = y_s
                a1 = vs
                a2 = 0.0  # zero initial acceleration
                a3 = (20*(y_e - y_s) - (8*ve + 12*vs)*d) / (2*d**3)
                a4 = (30*(y_s - y_e) + (14*ve + 16*vs)*d) / (2*d**4)
                a5 = (12*(y_e - y_s) - 6*(ve + vs)*d) / (2*d**5)
                
                for j, f in enumerate(gap_frames):
                    if f not in frames_dti:
                        frames_dti[f] = np.zeros(4)
                    t_rel = f - left_frame
                    frames_dti[f][col_i] = a0 + a1*t_rel + a2*t_rel**2 + a3*t_rel**3 + a4*t_rel**4 + a5*t_rel**5
        
        elif method in ('cubic_spline', 'pchip', 'akima'):
            # Context-aware spline methods
            before_idx = np.arange(max(0, left_idx - context_window + 1), left_idx + 1)
            after_idx = np.arange(right_idx, min(n_frame, right_idx + context_window))
            ctx_idx = np.concatenate([before_idx, after_idx])
            
            t_obs = frames[ctx_idx]
            
            # Need minimum points
            min_pts = {'cubic_spline': 4, 'pchip': 2, 'akima': 5}
            if len(ctx_idx) < min_pts.get(method, 2):
                # Fall back to linear
                right_bbox = tracklet[right_idx, 2:6]
                left_bbox = tracklet[left_idx, 2:6]
                for j, f in enumerate(gap_frames, 1):
                    curr_bbox = (f - left_frame) * (right_bbox - left_bbox) / (right_frame - left_frame) + left_bbox
                    frames_dti[f] = curr_bbox
                continue
            
            for col_i in range(4):
                col = col_i + 2
                y_obs = tracklet[ctx_idx, col]
                
                if method == 'cubic_spline':
                    interp_fn = CubicSpline(t_obs, y_obs, bc_type='not-a-knot')
                elif method == 'pchip':
                    interp_fn = PchipInterpolator(t_obs, y_obs)
                elif method == 'akima':
                    interp_fn = Akima1DInterpolator(t_obs, y_obs)
                
                vals = interp_fn(gap_frames)
                
                for j, f in enumerate(gap_frames):
                    if f not in frames_dti:
                        frames_dti[f] = np.zeros(4)
                    frames_dti[f][col_i] = vals[j]
        
        elif method == 'hermite':
            # Cubic Hermite with estimated endpoint velocities
            from scipy.interpolate import CubicHermiteSpline
            
            v_left = np.zeros(4)
            v_right = np.zeros(4)
            if left_idx > 0:
                dt = frames[left_idx] - frames[left_idx - 1]
                if 0 < dt < 10:
                    v_left = (tracklet[left_idx, 2:6] - tracklet[left_idx - 1, 2:6]) / dt
            if right_idx < n_frame - 1:
                dt = frames[right_idx + 1] - frames[right_idx]
                if 0 < dt < 10:
                    v_right = (tracklet[right_idx + 1, 2:6] - tracklet[right_idx, 2:6]) / dt
            
            for col_i in range(4):
                col = col_i + 2
                t_pts = np.array([left_frame, right_frame], dtype=float)
                y_pts = np.array([tracklet[left_idx, col], tracklet[right_idx, col]])
                dy_pts = np.array([v_left[col_i], v_right[col_i]])
                chs = CubicHermiteSpline(t_pts, y_pts, dy_pts)
                vals = chs(gap_frames.astype(float))
                
                for j, f in enumerate(gap_frames):
                    if f not in frames_dti:
                        frames_dti[f] = np.zeros(4)
                    frames_dti[f][col_i] = vals[j]
        
        elif method in ('gp_rbf', 'gp_matern', 'gp_matern_fixed'):
            # Gaussian Process interpolation
            before_idx = np.arange(max(0, left_idx - context_window + 1), left_idx + 1)
            after_idx = np.arange(right_idx, min(n_frame, right_idx + context_window))
            ctx_idx = np.concatenate([before_idx, after_idx])
            
            if len(ctx_idx) < 4:
                # Fall back to linear
                right_bbox = tracklet[right_idx, 2:6]
                left_bbox = tracklet[left_idx, 2:6]
                for j, f in enumerate(gap_frames, 1):
                    curr_bbox = (f - left_frame) * (right_bbox - left_bbox) / (right_frame - left_frame) + left_bbox
                    frames_dti[f] = curr_bbox
                continue
            
            t_obs = frames[ctx_idx].reshape(-1, 1)
            t_query = gap_frames.reshape(-1, 1).astype(float)
            
            if method == 'gp_matern_fixed':
                # Fast: fixed kernel, no optimization (like StrongSORT)
                n_ctx = len(ctx_idx)
                tau = 10
                len_scale = np.clip(tau * np.log(tau**3 / n_ctx), tau**-1, tau**2)
                
                # Direct numpy implementation for speed
                def matern52(t1, t2, l):
                    r = np.abs(t1.flatten()[:, None] - t2.flatten()[None, :])
                    sqrt5r_l = np.sqrt(5) * r / l
                    return (1 + sqrt5r_l + 5 * r**2 / (3 * l**2)) * np.exp(-sqrt5r_l)
                
                K = matern52(t_obs, t_obs, len_scale) + 1e-4 * np.eye(len(t_obs))
                K_star = matern52(t_query, t_obs, len_scale)
                
                try:
                    L = np.linalg.cholesky(K)
                    for col_i in range(4):
                        col = col_i + 2
                        y_obs = tracklet[ctx_idx, col]
                        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_obs))
                        vals = K_star @ alpha
                        
                        for j, f in enumerate(gap_frames):
                            if f not in frames_dti:
                                frames_dti[f] = np.zeros(4)
                            frames_dti[f][col_i] = vals[j]
                except np.linalg.LinAlgError:
                    # Cholesky failed, fall back to linear
                    right_bbox = tracklet[right_idx, 2:6]
                    left_bbox = tracklet[left_idx, 2:6]
                    for j, f in enumerate(gap_frames, 1):
                        curr_bbox = (f - left_frame) * (right_bbox - left_bbox) / (right_frame - left_frame) + left_bbox
                        frames_dti[f] = curr_bbox
            
            else:
                # sklearn GP with hyperparameter optimization
                from sklearn.gaussian_process import GaussianProcessRegressor as GPR
                from sklearn.gaussian_process.kernels import RBF, Matern, ConstantKernel, WhiteKernel
                
                if method == 'gp_rbf':
                    kernel = ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(noise_level=1.0)
                else:  # gp_matern
                    kernel = ConstantKernel(1.0) * Matern(length_scale=5.0, nu=2.5) + WhiteKernel(noise_level=1.0)
                
                gpr = GPR(kernel=kernel, n_restarts_optimizer=2, normalize_y=True, alpha=1e-6)
                
                for col_i in range(4):
                    col = col_i + 2
                    y_obs = tracklet[ctx_idx, col]
                    gpr.fit(t_obs, y_obs)
                    vals = gpr.predict(t_query)
                    
                    for j, f in enumerate(gap_frames):
                        if f not in frames_dti:
                            frames_dti[f] = np.zeros(4)
                        frames_dti[f][col_i] = vals[j]
        
        elif method == 'adaptive':
            # Strategy D: gap-length adaptive
            gap_len = len(gap_frames)
            if gap_len <= 3:
                sub_method = 'linear'
            elif gap_len <= 8:
                sub_method = 'min_jerk_vel'
            else:
                sub_method = 'gp_matern_fixed'
            
            # Recursive call with sub-method
            sub_result = advanced_dti(
                tracklet, n_dti=n_dti, method=sub_method, context_window=context_window
            )
            frames_dti.update(sub_result)
            continue  # skip the gap since we handled it recursively
    
    # Clamp w, h to be positive
    for f in frames_dti:
        frames_dti[f][2] = max(frames_dti[f][2], 1.0)  # w >= 1
        frames_dti[f][3] = max(frames_dti[f][3], 1.0)  # h >= 1
    
    return frames_dti
```

### Integration into eval/interpolation.py

Replace the DTI loop (lines 56-72) in the `dti()` function with:

```python
# Replace lines 56-72 with:
frames_dti = advanced_dti(tracklet, n_dti=n_dti, 
                           method='min_jerk',  # or any method
                           context_window=10)
```

The rest of the function (building data_dti, vstack, GSI smoothing) stays the same.

---

## 8. StrongSORT GSI Reference Implementation (Annotated)

For reference, here is the complete StrongSORT GSI code with annotations:

```python
# From https://github.com/dyhBUPT/StrongSORT/blob/master/GSI.py

def LinearInterpolation(input_, interval):
    """Step 1: Standard linear interpolation to fill gaps up to 'interval' frames."""
    # Sort by track ID then frame number
    input_ = input_[np.lexsort([input_[:, 0], input_[:, 1]])]
    output_ = input_.copy()
    
    id_pre, f_pre, row_pre = -1, -1, np.zeros((10,))
    for row in input_:
        f_curr, id_curr = row[:2].astype(int)
        if id_curr == id_pre:
            if f_pre + 1 < f_curr < f_pre + interval:
                for i, f in enumerate(range(f_pre + 1, f_curr), start=1):
                    step = (row - row_pre) / (f_curr - f_pre) * i
                    row_new = row_pre + step
                    output_ = np.append(output_, row_new[np.newaxis, :], axis=0)
        else:
            id_pre = id_curr
        row_pre = row
        f_pre = f_curr
    output_ = output_[np.lexsort([output_[:, 0], output_[:, 1]])]
    return output_

def GaussianSmooth(input_, tau):
    """
    Step 2: GP smoothing on the ENTIRE track (observed + interpolated).
    
    Key insight: tau controls adaptive length scale.
    len_scale = clip(tau * log(tau^3 / n), tau^-1, tau^2)
    
    - Longer tracks -> smaller len_scale -> less smoothing (more data to trust)
    - Shorter tracks -> larger len_scale -> more smoothing (less data, need GP to fill in)
    """
    output_ = list()
    ids = set(input_[:, 1])
    for id_ in ids:
        tracks = input_[input_[:, 1] == id_]
        # ADAPTIVE LENGTH SCALE: this is the secret sauce
        len_scale = np.clip(tau * np.log(tau**3 / len(tracks)), tau**-1, tau**2)
        
        # RBF kernel with FIXED length scale (no optimization)
        gpr = GPR(RBF(len_scale, 'fixed'))
        
        t = tracks[:, 0].reshape(-1, 1)
        # Fit and predict each coordinate independently
        for col, arr_name in [(2, 'x'), (3, 'y'), (4, 'w'), (5, 'h')]:
            gpr.fit(t, tracks[:, col].reshape(-1, 1))
            tracks[:, col] = gpr.predict(t)[:, 0]  # Replace with smoothed values
        
        output_.extend([...])  # Collect results
    return output_

def GSInterpolation(path_in, path_out, interval, tau):
    """Full pipeline: Linear interpolation -> GP smoothing."""
    input_ = np.loadtxt(path_in, delimiter=',')
    li = LinearInterpolation(input_, interval)  # Step 1
    gsi = GaussianSmooth(li, tau)                # Step 2
    np.savetxt(path_out, gsi, fmt='...')
```

**Key observation**: StrongSORT's "GSI" is actually two steps:
1. Linear interpolation (same as our DTI)
2. GP smoothing on the complete track (replaces our `gaussian_filter1d`)

Our proposal is different and arguably better:
1. **Smart interpolation** (GP/spline/minimum-jerk) to fill gaps (replacing linear DTI)
2. **Simple Gaussian smoothing** (our current sigma=0.5) for denoising

---

## 9. Validation Checklist

Every variation to test experimentally, ordered by expected impact and ease of implementation:

### Tier 1: Quick Wins (1-2 line changes, test first)

- [ ] **Exp 1**: `method='min_jerk'` (zero velocity boundaries) -- simplest improvement over linear
- [ ] **Exp 2**: `method='min_jerk_vel'` (estimated endpoint velocities) -- should be better than Exp 1
- [ ] **Exp 3**: `method='pchip'` with `context_window=5` -- monotone-preserving, no overshoot
- [ ] **Exp 4**: `method='pchip'` with `context_window=10`
- [ ] **Exp 5**: `method='cubic_spline'` with `context_window=5`
- [ ] **Exp 6**: `method='cubic_spline'` with `context_window=10`
- [ ] **Exp 7**: `method='akima'` with `context_window=10` (needs >= 5 context points)

### Tier 2: GP Methods (moderate complexity)

- [ ] **Exp 8**: `method='gp_matern_fixed'` with `context_window=5`, tau=10
- [ ] **Exp 9**: `method='gp_matern_fixed'` with `context_window=10`, tau=10
- [ ] **Exp 10**: `method='gp_matern_fixed'` with `context_window=10`, tau=5
- [ ] **Exp 11**: `method='gp_matern_fixed'` with `context_window=10`, tau=20
- [ ] **Exp 12**: `method='gp_rbf'` with `context_window=10` (sklearn, slower)
- [ ] **Exp 13**: `method='gp_matern'` with `context_window=10` (sklearn, slower)

### Tier 3: Hybrid Methods

- [ ] **Exp 14**: `method='hermite'` -- cubic Hermite with endpoint velocities
- [ ] **Exp 15**: `method='adaptive'` with thresholds (3, 8) -- linear/min_jerk/GP
- [ ] **Exp 16**: `method='adaptive'` with thresholds (2, 5) -- more aggressive GP usage
- [ ] **Exp 17**: GP on (cx, cy) only, PCHIP on (w, h) -- Strategy C
- [ ] **Exp 18**: GP on (cx, cy) only, linear on (w, h) -- Strategy A

### Tier 4: GSI Interaction

- [ ] **Exp 19**: Best method from Tier 1-3 WITH GSI sigma=0.5 (current)
- [ ] **Exp 20**: Best method from Tier 1-3 WITH GSI sigma=0.3 (lighter smoothing)
- [ ] **Exp 21**: Best method from Tier 1-3 WITH GSI sigma=0.7 (heavier smoothing)
- [ ] **Exp 22**: Best method from Tier 1-3 WITHOUT GSI (GP only, no post-smoothing)
- [ ] **Exp 23**: StrongSORT-style: linear DTI + GP smoothing (tau=10) replacing gaussian_filter1d
- [ ] **Exp 24**: StrongSORT-style: linear DTI + GP smoothing (tau=5)

### Tier 5: Smoothing Alternatives (replace GSI)

- [ ] **Exp 25**: Best DTI method + Savitzky-Golay (window=7, order=3) instead of GSI
- [ ] **Exp 26**: Best DTI method + Savitzky-Golay (window=5, order=2) instead of GSI
- [ ] **Exp 27**: Best DTI method + Whittaker smoother (lam=1.0, d=2) instead of GSI
- [ ] **Exp 28**: Best DTI method + Whittaker smoother (lam=0.5, d=2) instead of GSI

### Tier 6: Context Window Ablation

- [ ] **Exp 29**: Best spline/GP method with context_window=3
- [ ] **Exp 30**: Best spline/GP method with context_window=15
- [ ] **Exp 31**: Best spline/GP method with context_window=20
- [ ] **Exp 32**: Best spline/GP method with context_window=ALL (use entire track)

### Tier 7: Edge Cases

- [ ] **Exp 33**: Best method with n_dti=10 (only fill short gaps)
- [ ] **Exp 34**: Best method with n_dti=30 (fill longer gaps)
- [ ] **Exp 35**: Best method with n_dti=50 (fill very long gaps -- risky)

### Priority Order for Experiments

**Start with these 5** (highest expected impact, lowest effort):
1. Exp 1 (min_jerk) -- drop-in, no parameters to tune
2. Exp 2 (min_jerk_vel) -- slightly better, uses velocity
3. Exp 5 (cubic_spline ctx=5) -- uses multiple observations
4. Exp 3 (pchip ctx=5) -- safer than cubic spline
5. Exp 8 (gp_matern_fixed ctx=5) -- full GP approach

If any of these show improvement, THEN test interaction with GSI (Exp 19-22).

---

## Sources

- [StrongSORT GSI.py](https://github.com/dyhBUPT/StrongSORT/blob/master/GSI.py) -- Reference GP smoothing implementation
- [StrongSORT paper (arXiv:2202.13514)](https://arxiv.org/abs/2202.13514) -- GSI algorithm description
- [sklearn Gaussian Processes documentation](https://scikit-learn.org/stable/modules/gaussian_process.html) -- GP regression API
- [sklearn Matern kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html) -- Kernel math
- [sklearn RBF kernel](https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.RBF.html) -- Kernel math
- [scipy CubicSpline](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html) -- Cubic spline API
- [scipy PchipInterpolator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html) -- PCHIP API
- [scipy Akima1DInterpolator](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.Akima1DInterpolator.html) -- Akima API
- [Minimum jerk trajectory generation](https://mika-s.github.io/python/control-theory/trajectory-generation/2017/12/06/trajectory-generation-with-a-minimum-jerk-trajectory.html) -- Fifth-order polynomial
- [Gaussian Process for Trajectories (arXiv:2110.03712)](https://arxiv.org/abs/2110.03712) -- GP trajectory modeling
- [Comparison of GP vs Linear for Time Series Imputation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6561479/) -- GP vs spline comparison
- [Cross-Comparison of Cubic Splines and GP](https://fse.studenttheses.ub.rug.nl/20487/1/bMATH_2019_LeckaA.pdf) -- Theoretical comparison
- [Matérn kernel properties](https://andrewcharlesjones.github.io/journal/matern-kernels.html) -- Smoothness analysis
- [PCHIP vs Spline comparison](https://matthodges.com/posts/2024-08-08-spline-pchip/) -- Overshoot analysis
- [GP Time Series Forecasting with sklearn](https://juanitorduz.github.io/gaussian_process_time_series/) -- Practical GP tutorial
