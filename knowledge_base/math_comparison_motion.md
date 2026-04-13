# Mathematical Comparison: UCMCTrack Implementation vs. Theory

A rigorous, line-by-line comparison of our Kalman filter implementation against
theoretical derivations and alternative approaches. Every claim is grounded in
exact code references and standard textbook results.

**Our system:** UCMCTrack on DanceTrack, fps=20 (dt=0.05s), wx=5, wy=10, best HOTA=62.4.

**DanceTrack motion statistics (from dancetrack_analysis.md):**
- Mean acceleration: 5.83 px/frame^2
- 21.5% of frames have >90-degree direction reversals
- Frequent stops, spins, and coordinated group motion

---

## 1. Kalman Filter State Space Model

### 1.1 Our Implementation

**File:** `tracker/kalman.py`, lines 16-18

```python
self.kf = KalmanFilter(dim_x=4, dim_z=2)
self.kf.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, 0, 1]])
self.kf.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]])
```

**State vector:**

```
x = [x, vx, y, vy]^T    (4-dimensional)
```

**State transition matrix** (constant velocity, dt = 1/20 = 0.05):

```
F = | 1   0.05   0   0    |
    | 0   1      0   0    |
    | 0   0      1   0.05 |
    | 0   0      0   1    |
```

**Observation matrix** (observe position only):

```
H = | 1  0  0  0 |
    | 0  0  1  0 |
```

This is the **Constant Velocity (CV)** model. The dynamics assume:

```
x(k+1) = x(k) + vx(k) * dt
vx(k+1) = vx(k)
y(k+1) = y(k) + vy(k) * dt
vy(k+1) = vy(k)
```

Velocity is assumed constant between frames. All acceleration is modeled as
process noise (section 2).

### 1.2 Theoretical: What the Optimal State Model Should Be

For dance tracking with mean acceleration 5.83 px/frame^2 and frequent direction
reversals, the CV model is fundamentally mismatched. The acceleration contribution
per frame is:

```
acceleration_displacement = 0.5 * a * dt^2 = 0.5 * 5.83 * 1 = 2.915 px/frame
```

(Here we work in frame-units where dt=1 frame.) This is a significant fraction
of typical inter-frame displacements for dancers (10-30 px/frame at 20 fps).

**Constant Acceleration (CA) model:**

State vector: x = [x, vx, ax, y, vy, ay]^T (6-dimensional)

```
F_CA = | 1   dt   dt^2/2   0   0    0      |
       | 0   1    dt       0   0    0      |
       | 0   0    1        0   0    0      |
       | 0   0    0        1   dt   dt^2/2 |
       | 0   0    0        0   1    dt     |
       | 0   0    0        0   0    1      |
```

With dt = 0.05:

```
F_CA = | 1   0.05   0.00125   0   0      0       |
       | 0   1      0.05      0   0      0       |
       | 0   0      1         0   0      0       |
       | 0   0      0         1   0.05   0.00125 |
       | 0   0      0         0   1      0.05    |
       | 0   0      0         0   0      1       |
```

```
H_CA = | 1  0  0  0  0  0 |
       | 0  0  0  1  0  0 |
```

**What's missing from our CV model:**

| Feature | CV (ours) | CA | Singer | CT |
|---------|-----------|-----|--------|-----|
| Acceleration state | No | Yes | Yes (correlated) | No (but captures turning) |
| Heading angle | No | No | No | Yes |
| Jerk | No | No | No | No |
| State dimension | 4 | 6 | 6 | 5 |

The CV model absorbs all acceleration into process noise. This means:

1. **Prediction lag:** When a dancer accelerates, the CV prediction always lags
   behind the true position by approximately `0.5 * a * dt^2` per frame. The
   filter must "catch up" through the innovation update.

2. **Velocity estimate noise:** Since acceleration is not modeled, the velocity
   estimate fluctuates rapidly as the filter tries to track acceleration through
   velocity corrections. This increases the innovation variance and the
   Mahalanobis gate size.

3. **Coasting failure:** When a track coasts (no measurement), the CV model
   extrapolates at constant velocity. A dancer who is decelerating or turning
   will diverge from the prediction rapidly, making re-association difficult.

### 1.3 MeMoSORT's Memory-Augmented KF

MeMoSORT (2025) augments the standard Kalman filter with a memory mechanism:

**Key idea:** Store the last N innovations and use their statistics to adjust
the prediction.

**Standard KF prediction:**

```
x_hat(k|k-1) = F * x_hat(k-1|k-1)
```

**MeMoSORT prediction:**

```
x_hat(k|k-1) = F * x_hat(k-1|k-1) + B * mean(innovations[-N:])
```

where B is a gain matrix that maps the average recent innovation back into
a state correction. This is equivalent to adding a bias term estimated from
recent tracking errors.

**Comparison to our approach:**
- Our adaptive Q (section 3) increases uncertainty when innovations are large
  but does not correct the prediction direction.
- MeMoSORT directly corrects the prediction mean, which is more powerful for
  persistent acceleration bias.
- MeMoSORT's memory essentially estimates acceleration from innovation history,
  similar to a degenerate CA model where the acceleration state is replaced by
  a windowed innovation mean.

### 1.4 IMM: Three-Model Design with Our State Vector

A 3-model IMM for dance tracking using our state conventions:

**Model 1: Constant Velocity (CV)**
Same as our current model. For smooth gliding motion.

```
F_CV = | 1   dt   0   0  |       Q_CV: standard (wx_cv=2, wy_cv=4)
       | 0   1    0   0  |
       | 0   0    1   dt |
       | 0   0    0   1  |
```

**Model 2: High-Maneuver CV (HM)**
Same F matrix but much larger process noise. For rapid acceleration/turns.

```
F_HM = F_CV                        Q_HM: (wx_hm=50, wy_hm=100)
```

**Model 3: Nearly-Stationary (Stop)**
Same F matrix but with velocity damping and very small Q. For pauses.

```
F_Stop = | 1    dt    0    0   |    Q_Stop: (wx_stop=0.1, wy_stop=0.1)
         | 0    0.5   0    0   |    (velocity damped by factor 0.5)
         | 0    0     1    dt  |
         | 0    0     0    0.5 |
```

The damping factor 0.5 means velocity decays exponentially: v(k) = 0.5^k * v(0).
After 3 frames, velocity is 12.5% of initial -- effectively stopped.

**Transition Probability Matrix:**

```
        CV    HM    Stop
M = | 0.70  0.20  0.10 |   From CV
    | 0.25  0.60  0.15 |   From HM
    | 0.20  0.15  0.65 |   From Stop
```

Diagonal values are lower than typical radar tracking (0.95+) because dancers
switch motion modes far more frequently.

**Initial mode probabilities:** mu = [0.5, 0.3, 0.2]

**Combined estimate (IMM output):**

```
x_combined = mu_CV * x_CV + mu_HM * x_HM + mu_Stop * x_Stop

P_combined = sum_j mu_j * [P_j + (x_j - x_combined)(x_j - x_combined)^T]
```

The model probabilities mu_j adapt online. When a dancer suddenly stops:
- NIS for CV and HM models spike (large innovations)
- NIS for Stop model is small
- Bayes update shifts probability mass to Stop model
- Combined estimate tracks the stop without lag

**Advantage over our adaptive Q:** The IMM naturally provides multiple prediction
hypotheses. Our adaptive Q only scales uncertainty post-hoc; it cannot shift the
prediction mean toward a different motion mode.

### 1.5 Exact F, H, Q Matrices for Each Alternative Model

**Constant Acceleration (CA) with dt=0.05:**

```
F_CA = | 1     0.05    0.00125    0     0       0       |
       | 0     1       0.05       0     0       0       |
       | 0     0       1          0     0       0       |
       | 0     0       0          1     0.05    0.00125 |
       | 0     0       0          0     1       0.05    |
       | 0     0       0          0     0       1       |

H_CA = | 1  0  0  0  0  0 |
       | 0  0  0  1  0  0 |

G_CA = | dt^3/6    0       |     | 2.08e-5    0       |
       | dt^2/2    0       |  =  | 1.25e-3    0       |
       | dt        0       |     | 0.05       0       |
       | 0         dt^3/6  |     | 0          2.08e-5 |
       | 0         dt^2/2  |     | 0          1.25e-3 |
       | 0         dt      |     | 0          0.05    |

Q_CA = G_CA * diag(q_jx, q_jy) * G_CA^T
```

where q_jx, q_jy are jerk spectral densities. For dance: q_jx ~ 1000, q_jy ~ 2000
(based on the observed acceleration variability).

**Singer Model (correlated acceleration) with dt=0.05, alpha=5 (tau_m=0.2s):**

Define beta = exp(-alpha * dt) = exp(-0.25) = 0.7788

```
F_Singer = | 1  dt  (alpha*dt - 1 + beta)/alpha^2    0   0   0                          |
           | 0  1   (1 - beta)/alpha                  0   0   0                          |
           | 0  0   beta                              0   0   0                          |
           | 0  0   0                                 1   dt  (alpha*dt - 1 + beta)/alpha^2 |
           | 0  0   0                                 0   1   (1 - beta)/alpha              |
           | 0  0   0                                 0   0   beta                          |
```

Evaluating numerically (alpha=5, dt=0.05):
- (alpha*dt - 1 + beta)/alpha^2 = (0.25 - 1 + 0.7788)/25 = 0.02788/25 = 0.001115
- (1 - beta)/alpha = 0.2212/5 = 0.04424
- beta = 0.7788

```
F_Singer = | 1     0.05    0.001115    0     0       0         |
           | 0     1       0.04424     0     0       0         |
           | 0     0       0.7788      0     0       0         |
           | 0     0       0           1     0.05    0.001115  |
           | 0     0       0           0     1       0.04424   |
           | 0     0       0           0     0       0.7788    |
```

**Singer Q matrix:**

```
sigma_a^2 = 2 * alpha * sigma_m^2
```

where sigma_m is the acceleration standard deviation. From DanceTrack data:
sigma_m ~ 5.83 px/frame^2. Converting to continuous time:
sigma_m_cont = sigma_m * fps^2 = 5.83 * 400 = 2332 px/s^2.

```
sigma_a^2 = 2 * 5 * 2332^2 = 54,385,880 px^2/s^4
```

The full Q_Singer involves integrals of exp(-alpha*tau) (Bar-Shalom eq. 6.2.3-8).
The key elements for one axis:

```
Q_Singer(3,3) = sigma_a^2 * (1 - exp(-2*alpha*dt)) / (2*alpha)
             = 54.4e6 * (1 - exp(-0.5)) / 10
             = 54.4e6 * 0.3935 / 10
             = 2.14e6
```

This enormous value reflects the high acceleration variability in dance.

**Coordinated Turn (CT) model:**

State: x = [x, vx, y, vy, omega]^T (5-dimensional, nonlinear)

```
f(x, dt) = | x + sin(omega*dt)/omega * vx - (1-cos(omega*dt))/omega * vy |
           | cos(omega*dt) * vx - sin(omega*dt) * vy                      |
           | y + (1-cos(omega*dt))/omega * vx + sin(omega*dt)/omega * vy  |
           | sin(omega*dt) * vx + cos(omega*dt) * vy                      |
           | omega                                                         |
```

The Jacobian (for EKF) at state x with omega != 0:

```
F_CT = | 1   sin(w*dt)/w      0   -(1-cos(w*dt))/w   df1/dw |
       | 0   cos(w*dt)         0   -sin(w*dt)          df2/dw |
       | 0   (1-cos(w*dt))/w   1   sin(w*dt)/w         df3/dw |
       | 0   sin(w*dt)         0   cos(w*dt)            df4/dw |
       | 0   0                 0   0                    1      |
```

where the partial derivatives with respect to omega are:

```
df1/dw = (w*dt*cos(w*dt) - sin(w*dt))/w^2 * vx - (w*dt*sin(w*dt) - 1 + cos(w*dt))/w^2 * vy
df2/dw = -dt*sin(w*dt)*vx - dt*cos(w*dt)*vy
df3/dw = (w*dt*sin(w*dt) - 1 + cos(w*dt))/w^2 * vx + (w*dt*cos(w*dt) - sin(w*dt))/w^2 * vy
df4/dw = dt*cos(w*dt)*vx - dt*sin(w*dt)*vy
```

```
H_CT = | 1  0  0  0  0 |
       | 0  0  1  0  0 |
```

Q_CT requires tuning for the turn rate noise. Typical:

```
Q_CT = diag(q_pos, q_vel, q_pos, q_vel, q_omega)
```

where q_omega ~ (10 deg/s)^2 = (0.175 rad/s)^2 = 0.0306 for dance.

---

## 2. Process Noise Q Design

### 2.1 Our Implementation

**File:** `tracker/kalman.py`, lines 23-29

```python
G = np.zeros((4, 2))
G[0,0] = 0.5*dt*dt
G[1,0] = dt
G[2,1] = 0.5*dt*dt
G[3,1] = dt
Q0 = np.array([[wx, 0], [0, wy]])
self.kf.Q = np.dot(np.dot(G, Q0), G.T)
```

With our parameters (dt=0.05, wx=5, wy=10):

```
G = | 0.00125    0       |
    | 0.05       0       |
    | 0          0.00125 |
    | 0          0.05    |

Q0 = | 5    0  |
     | 0   10  |
```

**Expanding Q = G * Q0 * G^T:**

```
Q = | 5*(0.00125)^2      5*(0.00125)(0.05)     0                      0                     |
    | 5*(0.00125)(0.05)   5*(0.05)^2            0                      0                     |
    | 0                   0                      10*(0.00125)^2         10*(0.00125)(0.05)    |
    | 0                   0                      10*(0.00125)(0.05)     10*(0.05)^2           |

  = | 7.8125e-6     3.125e-4      0              0             |
    | 3.125e-4      1.25e-2       0              0             |
    | 0             0             1.5625e-5      6.25e-4       |
    | 0             0             6.25e-4        2.5e-2        |
```

### 2.2 Physical Interpretation: What Does wx=5 Mean?

The G * Q0 * G^T formulation models discrete white noise acceleration (DWNA).
The parameter wx is the **variance of the acceleration noise** in the x-axis,
in units of (ground-plane-units/frame^2)^2. But because of the homography
mapping (detector/mapper.py), the state is in **ground-plane coordinates**, not
pixel coordinates.

**Interpreting as acceleration standard deviation:**

```
sigma_ax = sqrt(wx) = sqrt(5) = 2.236 ground-plane-units per frame^2
```

Per second:

```
sigma_ax_per_sec = sigma_ax * fps^2 = 2.236 * 400 = 894.4 ground-plane-units/s^2
```

Per frame (the relevant timescale for tracking):

```
sigma_ax_per_frame = sqrt(wx) = 2.236 ground-plane-units/frame^2
```

The **position uncertainty added per frame** from Q:

```
Q(0,0) = wx * dt^4 / 4 = 5 * (0.05)^4 / 4 = 7.8125e-6 ground-plane-units^2
sigma_pos_per_frame = sqrt(7.8125e-6) = 0.0028 ground-plane-units
```

The **velocity uncertainty added per frame**:

```
Q(1,1) = wx * dt^2 = 5 * 0.0025 = 0.0125 ground-plane-units^2
sigma_vel_per_frame = sqrt(0.0125) = 0.112 ground-plane-units/frame
```

### 2.3 Theoretical: CWNA Spectral Density to Q Derivation

The **Continuous White Noise Acceleration (CWNA)** model treats acceleration as
continuous-time white noise with power spectral density q [units^2/s^3].

**Continuous-time state-space (1D):**

```
d/dt [pos] = [0  1] [pos] + [0]
     [vel]   [0  0] [vel]   [1] * w(t)

where E[w(t) w(s)] = q * delta(t-s)
```

**Exact discretization:**

The discrete process noise covariance is obtained by integrating the
continuous-time covariance propagation:

```
Q_exact = integral_0^dt exp(A*tau) * B * q * B^T * exp(A*tau)^T d(tau)
```

where A = [0 1; 0 0], B = [0; 1].

```
exp(A*tau) * B = [tau; 1]

Q_exact = q * integral_0^dt [tau^2  tau] d(tau)
                              [tau    1  ]

        = q * [dt^3/3    dt^2/2]
              [dt^2/2    dt    ]
```

**Our G*Q0*G^T approximation:**

```
Q_approx = wx * [dt^4/4    dt^3/2]
                 [dt^3/2    dt^2  ]
```

**Comparison:**

| Element | Exact (q) | G*Q0*G^T (wx) | Ratio |
|---------|-----------|---------------|-------|
| Q(1,1) position | q * dt^3/3 | wx * dt^4/4 | q*dt^3/3 vs wx*dt^4/4 |
| Q(2,2) velocity | q * dt | wx * dt^2 | q*dt vs wx*dt^2 |
| Q(1,2) cross | q * dt^2/2 | wx * dt^3/2 | q*dt^2/2 vs wx*dt^3/2 |

**Relationship between q and wx:**

Setting Q(2,2) equal: q * dt = wx * dt^2, so q = wx * dt = 5 * 0.05 = 0.25.

But checking Q(1,1): exact gives 0.25 * (0.05)^3/3 = 1.042e-5, while ours gives
5 * (0.05)^4/4 = 7.8125e-6. The ratio is 1.33, meaning the exact formulation
gives 33% more position variance for the same velocity variance.

**Gap analysis:** The G*Q0*G^T approximation underestimates position noise relative
to velocity noise by a factor of dt/1 compared to the exact formulation. At dt=0.05,
this is a 33% difference in the position variance element. In practice this is minor
because the update step dominates the covariance evolution.

### 2.4 Singer Model: Q for Maneuvering Targets

The Singer model treats acceleration as a first-order Gauss-Markov (Ornstein-Uhlenbeck)
process:

```
da(t)/dt = -alpha * a(t) + w(t)
```

where alpha = 1/tau_m (maneuver time constant reciprocal) and w(t) has PSD
sigma_a^2 = 2 * alpha * sigma_m^2.

**State vector (1D):** x = [pos, vel, acc]^T

**Discrete F (derived from matrix exponential):**

```
F_Singer = | 1   dt   phi_1 |
           | 0   1    phi_2 |
           | 0   0    beta  |
```

where:
- beta = exp(-alpha * dt)
- phi_1 = (alpha*dt - 1 + beta) / alpha^2
- phi_2 = (1 - beta) / alpha

**Q_Singer for one axis:**

Defining beta = exp(-alpha*dt), the exact Q (Bar-Shalom, eq. 6.2.3-8):

```
Q_Singer = (2 * alpha * sigma_m^2) * Q_tilde
```

where Q_tilde is a 3x3 matrix with elements involving polynomials in dt and
exponentials in beta. The key diagonal elements:

```
Q_tilde(1,1) = [dt^5/20 - dt^4/(8*alpha) + dt^3/(6*alpha^2)
                - dt^2/(4*alpha^3) + dt/(2*alpha^4)
                - (1-beta^2)/(4*alpha^5) + ...]
              (position variance -- very small for small dt)

Q_tilde(2,2) = [dt^3/3 - dt^2/(2*alpha) + dt/alpha^2
                - (1-beta^2)/(2*alpha^3)]
              (velocity variance)

Q_tilde(3,3) = (1 - beta^2) / (2*alpha)
              (acceleration variance)
```

**For DanceTrack parameters:**

Let alpha = 10 s^-1 (tau_m = 0.1s, fast maneuver switching appropriate for dance),
sigma_m = 2332 px/s^2 (from acceleration stats), dt = 0.05s:

```
beta = exp(-10 * 0.05) = exp(-0.5) = 0.6065

Q_tilde(3,3) = (1 - 0.6065^2) / (2 * 10) = (1 - 0.3678) / 20 = 0.03161

sigma_a^2 = 2 * 10 * 2332^2 = 108,771,680

Q_Singer(3,3) = 108,771,680 * 0.03161 = 3,438,268 px^2/s^4
```

**Comparison to our wx=5:**

Our process noise adds velocity variance of Q(2,2) = wx * dt^2 = 0.0125 per frame.
The Singer model's velocity variance element would be significantly larger, reflecting
the explicit modeling of acceleration autocorrelation.

**Key insight:** The Singer model's advantage is that it decorrelates acceleration
from velocity estimation. In our CV model, any sustained acceleration contaminates
the velocity estimate, causing oscillation. The Singer model isolates the
acceleration component, allowing the velocity estimate to be cleaner during maneuvers.

### 2.5 Optimal Q for Dance

Given DanceTrack statistics (mean acceleration = 5.83 px/frame^2):

**Method 1: Match acceleration variance**

The process noise should account for the expected acceleration. For the G*Q0*G^T
formulation:

```
sigma_a = 5.83 px/frame^2  (mean acceleration magnitude)

wx_optimal = sigma_a^2 = 5.83^2 = 33.99 ~ 34
```

But this would be the variance for the full acceleration, not just the unpredicted
component. Since the CV model predicts zero acceleration, the process noise must
cover the full acceleration range:

```
wx_optimal_CV = (mean_accel)^2 + (std_accel)^2
```

If we assume std_accel is comparable to mean_accel (common for dance):

```
wx_optimal_CV ~ 2 * 34 ~ 68
```

**But:** Our best empirical result uses wx=5. This is much smaller because:
1. The state is in ground-plane coordinates (after homography), not pixels.
2. Large Q inflates the innovation covariance S, weakening the Mahalanobis gate
   and causing more ID switches. There is a trade-off between prediction accuracy
   and association precision.
3. The adaptive Q mechanism (section 3) handles transient large accelerations
   without permanently inflating the base Q.

**Method 2: NIS-based estimation**

The optimal Q can be estimated by requiring the NIS to have the correct chi-squared
distribution. If the average observed NIS (before adaptation) is NIS_avg with
measurement dimension m=2:

```
E[NIS] = m = 2   (if filter is consistent)

If NIS_avg > 2:  Q is too small
If NIS_avg < 2:  Q is too large
```

A principled approach (Innovation-Based Adaptive Estimation):

```
Q_hat = (1/N) * sum_{k=1}^{N} [K_k * v_k * v_k^T * K_k^T + P_k - F * P_{k-1} * F^T]
```

where v_k is the innovation and K_k is the Kalman gain. This is the Sage-Husa
approach (see section 3.4).

---

## 3. Adaptive Q (NIS-Based)

### 3.1 Our Implementation

**File:** `tracker/kalman.py`, lines 49-64

```python
def update(self, y, R):
    # Compute innovation before update for adaptive Q
    innov = y - np.dot(self.kf.H, self.kf.x)
    S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
    # Normalized innovation squared
    try:
        SI = np.linalg.inv(S)
        nis = float(np.dot(innov.T, np.dot(SI, innov)))
    except np.linalg.LinAlgError:
        nis = 0.0
    # Adapt Q: if innovation is large, increase process noise
    if nis > 3.5:  # chi-squared threshold for 2 DOF
        scale = min(nis / 4.0, 8.0)
        self.kf.Q = self.Q_base * scale
    else:
        self.kf.Q = self.Q_base.copy()
    self.kf.update(y, R)
```

**Key parameters:**
- Threshold: 3.5 (chi-squared test for 2 DOF)
- Scale formula: scale = min(nis / 4.0, 8.0)
- Maximum scale: 8.0

**Timing issue:** The adaptive Q is computed BEFORE `self.kf.update(y, R)` but
AFTER `self.kf.predict()` (which was called in `predict()` at line 68). The Q
modification takes effect on the NEXT prediction, not the current update. This
is the correct ordering: the current innovation tells us the process noise was
too small, so we inflate Q for the next prediction step.

### 3.2 Chi-Squared Distribution for 2-DOF

Under correct model assumptions, NIS ~ chi^2(m) where m=2 (measurement dimension).

The chi^2(2) distribution has PDF and CDF:

```
f(x) = (1/2) * exp(-x/2)
F(x) = 1 - exp(-x/2)
```

**Probability calculations for our threshold 3.5:**

```
P(NIS > 3.5) = exp(-3.5/2) = exp(-1.75) = 0.1738
```

This means **17.38% of correctly-modeled innovations exceed our threshold**.

**Is 3.5 optimal? Chi-squared percentile table for m=2:**

| Percentile | Threshold | P(NIS > threshold) | Interpretation |
|------------|-----------|-------------------|----------------|
| 80%        | 3.219     | 0.200             | Triggers on 20% of correct innovations |
| 82.62%     | **3.500** | **0.174**         | **Our threshold** |
| 90%        | 4.605     | 0.100             | Common gating threshold |
| 95%        | 5.991     | 0.050             | Standard significance level |
| 97.5%      | 7.378     | 0.025             | |
| 99%        | 9.210     | 0.010             | Conservative |

**Gap analysis:** Our threshold of 3.5 is quite aggressive. It triggers Q-scaling
on 17.4% of innovations even when the model is correct. This means:

1. **False activation rate is high:** Nearly 1 in 6 correctly-predicted updates
   will unnecessarily inflate Q.
2. **But for dance tracking, the model is usually wrong:** With 21.5% of frames
   having >90-degree direction reversals, the true distribution of NIS is heavily
   right-skewed compared to chi^2(2). An aggressive threshold ensures rapid
   response to maneuvers.
3. **A more conservative threshold (5.991 at 95%)** would miss more true maneuvers,
   leaving the filter sluggish. For dance, aggressive is likely better.

**Recommendation:** 3.5 is reasonable for dance. A value between 3.0 and 4.0 is
defensible. The exact optimum depends on the ratio of correct-model frames to
maneuvering frames.

### 3.3 What Does scale = nis/4.0 Physically Do?

The scale factor inflates Q:

```
Q_adapted = Q_base * scale = Q_base * min(nis/4.0, 8.0)
```

**Effect on prediction covariance:**

```
P_predicted = F * P_updated * F^T + Q_adapted
            = F * P_updated * F^T + Q_base * (nis/4.0)
```

Compared to the nominal case:

```
P_predicted_nominal = F * P_updated * F^T + Q_base
```

The difference:

```
Delta_P = Q_base * (nis/4.0 - 1)
```

For the position element (with wx=5, dt=0.05):

```
Delta_P(0,0) = 7.8125e-6 * (nis/4.0 - 1)
```

At nis=16 (extreme maneuver): scale = 4.0

```
Delta_P(0,0) = 7.8125e-6 * 3 = 2.34e-5
```

This is a modest increase in absolute terms but significant relative to the base
Q(0,0) = 7.8125e-6.

**Effect on innovation covariance and Mahalanobis gate:**

```
S = H * P_predicted * H^T + R
```

Inflating Q inflates P_predicted, which inflates S, which:
1. **Widens the Mahalanobis gate** (lower d_M^2 for the same physical distance)
2. **Increases log|S|** (higher total cost for uncertain tracks)
3. **Increases the Kalman gain** K = P * H^T * S^{-1} (more trust in measurement)

The net effect is that the filter becomes more responsive: it trusts the new
measurement more and adjusts its state estimate more aggressively. This is
exactly what you want during a maneuver.

**The divisor 4.0:** Dividing NIS by 4.0 (rather than by m=2, the expected
NIS under correct modeling) provides a dampened response. If we used nis/2.0
(the "correct" expected value), the scaling would be more aggressive:

- At nis=8: scale = 8/4 = 2.0 (ours) vs 8/2 = 4.0 (expected-value normalization)
- At nis=16: scale = 16/4 = 4.0 (ours) vs 16/2 = 8.0 (capped at 8.0 anyway)

The choice of 4.0 is conservative, providing about half the theoretically
"correct" scaling. This prevents over-reaction to occasional large innovations
that are not due to maneuvers (e.g., detection noise).

### 3.4 Sage-Husa Adaptive Filter: Full Derivation

The Sage-Husa adaptive filter (1969) estimates Q and R online from the innovation
sequence. It is the principled alternative to our ad-hoc scaling.

**Innovation sequence:**

```
v_k = z_k - H * x_hat(k|k-1)
```

Under correct modeling: E[v_k] = 0, E[v_k * v_k^T] = S_k = H * P_k^- * H^T + R.

**Sage-Husa Q estimation:**

Define the innovation outer product:

```
C_v(k) = v_k * v_k^T
```

The expected value is:

```
E[C_v(k)] = H * P_k^- * H^T + R = H * (F * P_{k-1} * F^T + Q) * H^T + R
```

Solving for Q:

```
H * Q * H^T = E[C_v(k)] - H * F * P_{k-1} * F^T * H^T - R
```

For our system where H selects positions, this simplifies to:

```
Q_hat_pos_block = C_v(k) - H * F * P_{k-1} * F^T * H^T - R
```

But Q has 4x4 elements and H*Q*H^T is only 2x2, so Q is not uniquely
determined from the innovations alone. The standard approach is to assume Q
has the G*Q0*G^T structure and estimate Q0:

```
Q0_hat = G^+ * [K_k * C_v(k) * K_k^T + P_k - F * P_{k-1} * F^T] * (G^+)^T
```

where G^+ is the pseudoinverse of G and K_k is the Kalman gain.

**Exponential forgetting:**

To make the estimator adaptive (not just converging to a fixed Q), use
exponential weighting:

```
C_hat(k) = (1 - d) * C_hat(k-1) + d * v_k * v_k^T
```

where d is the forgetting factor (d ~ 0.05-0.1 for fast adaptation).

Then:

```
Q_hat(k) = K_k * C_hat(k) * K_k^T + P_k - F * P_{k-1} * F^T
```

**Comparison to our approach:**

| Aspect | Our Approach | Sage-Husa |
|--------|-------------|-----------|
| Q structure preserved | Yes (scalar scaling of Q_base) | No (full matrix estimated) |
| Memory | Stateless (single NIS check) | Exponential window (C_hat history) |
| Theoretical basis | Heuristic threshold + scaling | MMSE estimation of Q |
| Computational cost | O(m^2) for NIS | O(n^2) for Q update |
| Risk of divergence | Low (capped at 8x) | Can diverge if P becomes ill-conditioned |
| Speed of adaptation | Instantaneous (1 frame) | Gradual (controlled by d) |

**Our approach is simpler and more robust** but theoretically sub-optimal.
The Sage-Husa estimator can estimate the Q structure (e.g., different scaling
for x vs y axes) but requires careful numerical safeguards.

### 3.5 Effect on Prediction Covariance: Quantified

After an adaptive Q trigger with scale = s, the prediction covariance becomes:

```
P^-(k+1) = F * P(k) * F^T + s * Q_base
```

For a well-tracked target where P(k) has converged to steady-state P_ss:

```
P_ss satisfies: P_ss = (I - K*H) * (F * P_ss * F^T + Q_base)
```

The steady-state position variance can be computed from the Discrete Algebraic
Riccati Equation. For our system with typical R values (say R = diag(1, 1)):

The Kalman gain at steady state:

```
K_ss = P_ss^- * H^T * (H * P_ss^- * H^T + R)^{-1}
```

When Q is scaled by s, the new steady-state P increases, but the single-frame
transient is the important quantity. After one prediction with scaled Q:

```
P^-(k+1) = F * P_ss * F^T + s * Q_base
```

The position block of the innovation covariance:

```
S(k+1) = H * P^-(k+1) * H^T + R
        = [P_ss_predicted_pos + s*Q_base_pos] + R
```

For s=4 (nis=16):

```
S(k+1)_pos = S_nominal_pos + 3 * Q_base(0,0)
           = S_nominal_pos + 3 * 7.8125e-6
           = S_nominal_pos + 2.34e-5
```

This is a small absolute change. The more significant effect is on the velocity
components of P, which propagate into future predictions:

```
P^-(k+1)(1,1) = P_ss(1,1) + 2*dt*P_ss(1,2) + dt^2*P_ss(2,2) + s*Q_base(1,1)
```

The velocity variance element Q_base(1,1) = 0.0125 is much larger relative to
steady-state P(1,1), so the scaling effect is more pronounced for velocity
tracking.

---

## 4. Measurement Noise R

### 4.1 Our Implementation

**File:** `detector/mapper.py`, lines 6-17 (getUVError) and lines 131-137 (mapto)

```python
def getUVError(box):
    u = 0.05*box[3]    # 5% of bbox height
    v = 0.05*box[3]    # 5% of bbox height
    if u>13:
        u = 13
    elif u<2:
        u = 2
    if v>10:
        v = 10
    elif v<2:
        v = 2
    return u,v
```

```python
def mapto(self, box):
    uv = np.array([[box[0]+box[2]/2], [box[1]+box[3]]])  # foot point (center-bottom)
    u_err, v_err = getUVError(box)
    sigma_uv = np.identity(2)
    sigma_uv[0,0] = u_err*u_err
    sigma_uv[1,1] = v_err*v_err
    y, R = self.uv2xy(uv, sigma_uv)
    return y, R
```

**Measurement point:** The foot point (center of bottom edge) of the bounding box:

```
uv = [box_left + box_width/2, box_top + box_height]
```

**Image-plane measurement noise:**

```
sigma_u = max(2, min(0.05 * box_height, 13))  pixels
sigma_v = max(2, min(0.05 * box_height, 10))  pixels

sigma_uv = | sigma_u^2    0         |
            | 0            sigma_v^2 |
```

The noise scales with bbox height (proxy for distance), clamped to [2, 13] for u
and [2, 10] for v.

**Ground-plane R (via homography):**

The `uv2xy` function (lines 106-118) projects through the inverse homography
matrix A^{-1} and propagates uncertainty via the Jacobian C:

```python
def uv2xy(self, uv, sigma_uv):
    uv1 = [uv; 1]
    b = A^{-1} * uv1
    gamma = 1 / b[2]
    C = gamma * A^{-1}[:2,:2] - gamma^2 * b[:2] * A^{-1}[2,:2]
    xy = b[:2] * gamma
    sigma_xy = C * sigma_uv * C^T
    return xy, sigma_xy
```

The Jacobian C accounts for the nonlinear perspective projection:

```
C = d(xy)/d(uv) = gamma * A^{-1}[:2,:2] - gamma^2 * b[:2] * A^{-1}[2,:2]
```

where gamma = 1/b[2] is the inverse depth and b = A^{-1} * [u, v, 1]^T.

### 4.2 Theoretical: What R Should Be

The measurement noise R should capture all sources of error in the foot-point
position projected to the ground plane:

1. **Detection localization error** (bbox jitter): ~2-5 pixels std in image plane
2. **Foot-point approximation error**: The true foot position may not be at the
   center-bottom of the bbox, especially when dancers lean, jump, or crouch.
   Error: ~5-15 pixels.
3. **Homography projection error**: The ground-plane assumption (z=0) may be
   violated when dancers jump. A 30cm jump with typical camera geometry could
   cause ~10-20 pixel projection error.
4. **Temporal misalignment**: Rolling shutter and motion blur affect the
   effective measurement time.

**Current model accounts for:**
- (1) Detection localization: Yes, via the 5% of height scaling
- (2) Foot-point error: Partially (the 5% heuristic is a rough proxy)
- (3) Homography error: No (assumed flat ground)
- (4) Temporal error: No

**Improved R model:**

```
R_improved = C * (sigma_det^2 + sigma_footpoint^2 + sigma_homography^2) * C^T
```

where each source is modeled independently:

```
sigma_det = 0.03 * height    (3% for well-tuned detector)
sigma_foot = 0.08 * height   (8% for dance -- larger due to non-standard poses)
sigma_homo = f(height, camera_tilt)  (depends on camera geometry)
```

### 4.3 Gap Analysis

**The R model is reasonable but has specific weaknesses:**

1. **Isotropic assumption partially wrong:** sigma_u and sigma_v use the same
   formula (5% of height) but with different clamps (13 vs 10). In practice,
   horizontal localization error (u) is often larger than vertical (v) because
   bboxes are less precise horizontally. The different clamps partially address
   this.

2. **No correlation modeled:** sigma_uv is diagonal, but bbox localization errors
   can be correlated (e.g., a shifted bbox moves both u and v). This is a minor
   issue since the correlation is typically weak.

3. **Height-only scaling:** The noise scales only with bbox height, not with
   detection confidence score. A low-confidence detection should have larger R.
   This could be added:

   ```
   sigma_u = (0.05 / score) * height   (inversely proportional to confidence)
   ```

4. **Static camera assumption:** The homography A is fixed for each sequence.
   Camera motion (if present) is handled by CMC but the R model does not account
   for CMC residual error.

**Quantified impact:** The R model primarily affects the Kalman gain and the
Mahalanobis gate size. An R that is 2x too small would make the filter
over-trust measurements (Kalman gain too large), causing state estimates to
be noisy. An R that is 2x too large would make the filter sluggish.

For association, an incorrect R affects the gate width by sqrt(R_error). A 2x
error in R changes the effective gate by ~41%, which could cause ~5-10% of
associations to change.

---

## 5. Prediction and Update Equations

### 5.1 Our Implementation: Predict

**File:** `tracker/kalman.py`, lines 67-70

```python
def predict(self):
    self.kf.predict()
    self.age += 1
    return np.dot(self.kf.H, self.kf.x)
```

This calls FilterPy's `predict()`, which implements:

```
x^- = F * x
P^- = F * P * F^T + Q
```

No control input (B*u = 0). The predicted measurement H*x^- is returned for
potential use by the caller.

### 5.2 Our Implementation: Update

**File:** `tracker/kalman.py`, lines 49-65

```python
def update(self, y, R):
    innov = y - np.dot(self.kf.H, self.kf.x)
    S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
    try:
        SI = np.linalg.inv(S)
        nis = float(np.dot(innov.T, np.dot(SI, innov)))
    except np.linalg.LinAlgError:
        nis = 0.0
    if nis > 3.5:
        scale = min(nis / 4.0, 8.0)
        self.kf.Q = self.Q_base * scale
    else:
        self.kf.Q = self.Q_base.copy()
    self.kf.update(y, R)
```

The `self.kf.update(y, R)` call passes R to FilterPy, which computes:

```
S = H * P^- * H^T + R
K = P^- * H^T * S^{-1}
x = x^- + K * (z - H * x^-)
P = (I - K * H) * P^-
```

FilterPy uses the standard form P = (I - K*H)*P^-, not the Joseph form
P = (I - K*H)*P^-*(I - K*H)^T + K*R*K^T. The Joseph form is more numerically
stable but the standard form is adequate for 4-dimensional state.

### 5.3 Our Implementation: Distance (Cost)

**File:** `tracker/kalman.py`, lines 75-81

```python
def distance(self, y, R):
    diff = y - np.dot(self.kf.H, self.kf.x)
    S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
    SI = np.linalg.inv(S)
    mahalanobis = np.dot(diff.T, np.dot(SI, diff))
    logdet = np.log(np.linalg.det(S))
    return mahalanobis[0,0] + logdet
```

This computes the UCMC cost:

```
cost = (z - Hx)^T * S^{-1} * (z - Hx) + log|S|
     = d_M^2 + log|S|
```

This is the negative log-likelihood (up to constant):

```
-2 * log p(z | track) = m*log(2*pi) + log|S| + d_M^2
```

Dropping the constant m*log(2*pi) and the factor of 2 gives our cost.

### 5.4 Theoretical: Standard KF Predict and Update

**Predict:**

```
x_hat(k|k-1) = F * x_hat(k-1|k-1)                    [state prediction]
P(k|k-1)     = F * P(k-1|k-1) * F^T + Q              [covariance prediction]
```

**Update:**

```
v_k = z_k - H * x_hat(k|k-1)                          [innovation]
S_k = H * P(k|k-1) * H^T + R                          [innovation covariance]
K_k = P(k|k-1) * H^T * S_k^{-1}                       [Kalman gain]
x_hat(k|k) = x_hat(k|k-1) + K_k * v_k                [state update]
P(k|k) = (I - K_k * H) * P(k|k-1)                    [covariance update]
```

**Joseph form (numerically stable):**

```
P(k|k) = (I - K_k * H) * P(k|k-1) * (I - K_k * H)^T + K_k * R * K_k^T
```

### 5.5 Comparison: Deviations and Correctness

**1. Order of operations -- CORRECT.**

Our code calls `predict()` first (in the tracker loop at `ucmc.py` line 70),
then `distance()` for cost computation, then `update()` for matched tracks.
This is the standard predict-then-update cycle.

**2. Adaptive Q timing -- CORRECT but subtle.**

The Q adaptation in `update()` modifies `self.kf.Q`, which takes effect on
the NEXT call to `predict()`. The current update uses the current P^-
(computed with the old Q). This is correct: the innovation tells us the
*previous* Q was inadequate, so we fix it for the next step.

**3. R passed per-measurement -- CORRECT.**

Each detection has its own R (from the homography projection). The update
uses the detection-specific R, and the distance computation also uses it.
This is more correct than using a fixed global R.

**4. No process noise in update -- CORRECT.**

Some implementations erroneously add Q during the update step. Our code
correctly only adds Q during prediction.

**5. Initial velocity = 0 -- SUB-OPTIMAL.**

**File:** `tracker/kalman.py`, lines 32-35

```python
self.kf.x[0] = y[0]
self.kf.x[1] = 0       # initial vx = 0
self.kf.x[2] = y[1]
self.kf.x[3] = 0       # initial vy = 0
```

New tracks start with zero velocity. The initial P has velocity variance
= vmax^2/3 (line 21), which represents a uniform prior over [-vmax, vmax].
This is standard but sub-optimal for dance: if we know the average motion
direction from the detection sequence, we could initialize velocity from a
two-frame estimate.

**Quantified impact:** For a dancer moving at 20 px/frame, the first prediction
after initialization will be off by 20 px. The velocity variance of vmax^2/3
means the Kalman gain will be high (~0.7-0.9), so the filter corrects quickly
(2-3 frames). But during those frames, the Mahalanobis distance is inflated,
potentially causing association failures for the tentative track.

**6. Covariance update form -- ADEQUATE but not optimal.**

FilterPy uses P = (I - K*H)*P^-, which can lose positive-definiteness due to
roundoff. For our 4x4 system this is unlikely to be an issue, but the Joseph
form would be safer. The computational overhead of Joseph form for a 4x4 system
is negligible.

### 5.6 EKF and UKF for Nonlinear Dance Motion

**EKF prediction step (for a nonlinear motion model f):**

```
x_hat(k|k-1) = f(x_hat(k-1|k-1))
F_k = df/dx |_{x=x_hat(k-1|k-1)}     [Jacobian]
P(k|k-1) = F_k * P(k-1|k-1) * F_k^T + Q
```

For the Coordinated Turn model:

```
f(x) = [x + sin(w*dt)/w * vx - (1-cos(w*dt))/w * vy,
        cos(w*dt)*vx - sin(w*dt)*vy,
        y + (1-cos(w*dt))/w * vx + sin(w*dt)/w * vy,
        sin(w*dt)*vx + cos(w*dt)*vy,
        w]
```

The Jacobian F_k is the 5x5 matrix derived in section 1.5.

**EKF limitation for dance:** The linearization error is proportional to the
curvature of f around the operating point. For large turn rates (dancers spinning),
sin(w*dt) and cos(w*dt) are highly nonlinear in w, making the EKF approximation
poor.

**UKF prediction step:**

1. Compute 2n+1 sigma points (n=5 for CT model):

```
X_0 = x_hat
X_i = x_hat + sqrt((n+lambda)*P)_i     for i = 1..n
X_{i+n} = x_hat - sqrt((n+lambda)*P)_i  for i = 1..n
```

where lambda = alpha^2*(n+kappa) - n (typical: alpha=0.001, kappa=0, beta=2).

2. Propagate each sigma point through f:

```
Y_i = f(X_i)   for i = 0..2n
```

3. Reconstruct predicted mean and covariance:

```
x_hat^- = sum_i w_m_i * Y_i
P^- = sum_i w_c_i * (Y_i - x_hat^-)(Y_i - x_hat^-)^T + Q
```

**UKF advantage for dance:** The sigma-point approach captures second-order
statistics without computing Jacobians. For the CT model, it handles large
turn rates without the linearization error that plagues the EKF. The
computational cost is (2n+1) = 11 propagations per track per frame, which
is modest.

**However:** The dominant error source for dance tracking is not linearization
(which EKF/UKF address) but model mismatch (CV model cannot represent turns
at all). Switching to an IMM with CT model would address the root cause, and
within the IMM, using UKF for the CT sub-filter would handle the nonlinearity
correctly.

---

## 6. Summary: Gap Analysis and Estimated Impact

| Gap | Severity | Estimated HOTA Impact | Effort |
|-----|----------|----------------------|--------|
| **CV model cannot represent turns** | High | +2-5 HOTA (from IMM with CT) | 2-3 days |
| **No acceleration state** | High | +1-3 HOTA (from CA model or IMM) | 1-2 days |
| **Adaptive Q is heuristic** | Medium | +0.5-1 HOTA (from Sage-Husa or IMM) | 1 day |
| **Threshold 3.5 may be suboptimal** | Low | +0-0.5 HOTA (tune between 3.0-5.0) | Hours |
| **Initial velocity = 0** | Medium | +0.5-1 HOTA (two-frame init) | Hours |
| **R doesn't use confidence score** | Low | +0-0.5 HOTA | Hours |
| **G*Q0*G^T vs exact discretization** | Negligible | ~0 HOTA (dt=0.05 is small) | N/A |
| **Standard vs Joseph form** | Negligible | ~0 HOTA (4x4 system is small) | Minutes |

**Priority ranking by expected HOTA gain per effort:**

1. **IMM (CV + high-maneuver + stop):** Highest expected gain. FilterPy already
   has IMMEstimator. Addresses the fundamental model mismatch.
2. **Two-frame velocity initialization:** Quick win. Use the first two detections
   of a tentative track to estimate initial velocity.
3. **Confidence-scaled R:** Quick win. Scale R inversely with detection confidence.
4. **Sage-Husa adaptive Q:** Replaces heuristic with principled estimation.
   More complex but theoretically cleaner.

---

## Appendix A: Numerical Verification of Q Matrix

Verifying the Q matrix computation for our parameters (wx=5, wy=10, dt=0.05):

```
G = | 0.00125    0       |
    | 0.05       0       |
    | 0          0.00125 |
    | 0          0.05    |

Q0 = | 5  0  |
     | 0  10 |

G * Q0 = | 0.00625    0       |
         | 0.25       0       |
         | 0          0.0125  |
         | 0          0.5     |

Q = (G * Q0) * G^T:

Q[0,0] = 0.00625 * 0.00125 + 0 * 0     = 7.8125e-6
Q[0,1] = 0.00625 * 0.05    + 0 * 0     = 3.125e-4
Q[0,2] = 0                               = 0
Q[0,3] = 0                               = 0
Q[1,0] = 0.25 * 0.00125    + 0 * 0     = 3.125e-4
Q[1,1] = 0.25 * 0.05       + 0 * 0     = 1.25e-2
Q[1,2] = 0                               = 0
Q[1,3] = 0                               = 0
Q[2,2] = 0 + 0.0125 * 0.00125          = 1.5625e-5
Q[2,3] = 0 + 0.0125 * 0.05            = 6.25e-4
Q[3,2] = 0 + 0.5 * 0.00125            = 6.25e-4
Q[3,3] = 0 + 0.5 * 0.05              = 2.5e-2

Q = | 7.8125e-6   3.125e-4    0           0         |
    | 3.125e-4    1.25e-2     0           0         |
    | 0           0           1.5625e-5   6.25e-4   |
    | 0           0           6.25e-4     2.5e-2    |
```

Note: The y-axis (rows 2-3) has exactly 2x the variance of the x-axis (rows 0-1)
because wy = 2 * wx. This reflects the assumption that vertical motion (in
ground-plane coordinates) is more variable than horizontal, which is reasonable for
DanceTrack where dancers often move in the depth direction (appearing as vertical
motion in the image).

## Appendix B: Chi-Squared Quantile Table for NIS Threshold Selection

For measurement dimension m=2, chi^2(2) has CDF F(x) = 1 - exp(-x/2).

```
Threshold    P(NIS <= threshold)    P(NIS > threshold)    Use case
---------    -------------------    ------------------    --------
2.000        0.6321                 0.3679                Very aggressive
2.500        0.7135                 0.2865                Aggressive
3.000        0.7769                 0.2231                Moderate-aggressive
3.500        0.8262                 0.1738                Our implementation
4.000        0.8647                 0.1353                Moderate
4.605        0.9000                 0.1000                90% confidence
5.000        0.9179                 0.0821                Standard
5.991        0.9500                 0.0500                95% confidence
7.378        0.9750                 0.0250                97.5% confidence
9.210        0.9900                 0.0100                99% confidence
```

For dance tracking where ~21.5% of frames involve >90-degree direction changes,
the filter's NIS distribution is a **mixture**:

```
p(NIS) = (1 - p_maneuver) * chi^2(2) + p_maneuver * chi^2_noncentral(2, lambda)
```

where lambda is the non-centrality parameter reflecting the model mismatch during
maneuvers. With p_maneuver ~ 0.215 and lambda ~ 10-20 (large mismatch), the
effective "correct" threshold should be lower than for a well-modeled system.
Our choice of 3.5 (17.4% false positive rate under correct modeling) is therefore
well-calibrated: it catches most of the ~21.5% maneuvering frames while not
over-triggering on the ~78.5% smooth-motion frames.

## Appendix C: Initial Covariance P Design

**File:** `tracker/kalman.py`, lines 20-21

```python
self.kf.P = np.zeros((4, 4))
np.fill_diagonal(self.kf.P, np.array([1, vmax**2/3.0, 1, vmax**2/3.0]))
```

```
P_0 = | 1           0              0           0              |
      | 0           vmax^2/3       0           0              |
      | 0           0              1           vmax^2/3       |
      | 0           0              0           vmax^2/3       |
```

**Position variance = 1:** The initial position is known from the detection,
so the variance represents the measurement uncertainty in ground-plane units.
This is consistent with a detection localization error of 1 ground-plane unit.

**Velocity variance = vmax^2/3:** This represents a **uniform prior** over
[-vmax, vmax]. The variance of a uniform distribution U(a, b) is (b-a)^2/12.
For U(-vmax, vmax): variance = (2*vmax)^2/12 = vmax^2/3. This is a standard
non-informative prior for velocity when we have no initial velocity estimate.

**No cross-covariance (P is diagonal):** The initial position and velocity
estimates are uncorrelated, which is correct since we have no velocity
information from a single detection.

**Potential improvement:** If the track is initialized from a second detection
(after tentative matching), we could compute initial velocity and set:

```
v_init = (y_2 - y_1) / dt
P_v_init = (R_1 + R_2) / dt^2   (velocity variance from two noisy positions)
```

This would dramatically reduce the initial velocity uncertainty and improve
early-track association.
