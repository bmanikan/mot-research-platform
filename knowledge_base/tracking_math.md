# Mathematical Foundations of Multi-Object Tracking

A rigorous mathematical reference for the filtering, association, and estimation
theory underlying UCMCTrack and related MOT algorithms.

**Primary references:**
- Bar-Shalom, Li, Kirubarajan. *Estimation with Applications to Tracking and Navigation*. Wiley, 2001.
- Anderson & Moore. *Optimal Filtering*. Prentice-Hall, 1979 (Dover reprint 2005).
- Blackman & Popoli. *Design and Analysis of Modern Tracking Systems*. Artech House, 1999.
- Bertsekas. *Network Optimization: Continuous and Discrete Models*. Athena Scientific, 1998.

---

## 1. Optimal Filtering Theory

### 1.1 Bayesian Recursive Estimation

The foundational problem: given a sequence of noisy observations z_1, z_2, ..., z_k,
estimate the hidden state x_k of a dynamic system.

**System model (discrete-time):**

```
x_k = f(x_{k-1}, w_{k-1})    (state transition)
z_k = h(x_k, v_k)             (observation)
```

where w_k ~ (0, Q_k) is process noise and v_k ~ (0, R_k) is measurement noise,
mutually independent and independent of the initial state x_0.

**The Bayesian recursion** proceeds in two stages:

**Prediction (Chapman-Kolmogorov equation):**

```
p(x_k | z_{1:k-1}) = integral p(x_k | x_{k-1}) p(x_{k-1} | z_{1:k-1}) dx_{k-1}
```

This propagates the posterior through the dynamics. The transition density
p(x_k | x_{k-1}) encodes the motion model. The integral marginalizes over
all possible previous states, weighted by their posterior probability.

**Update (Bayes' theorem):**

```
p(x_k | z_{1:k}) = p(z_k | x_k) * p(x_k | z_{1:k-1}) / p(z_k | z_{1:k-1})
```

where the normalizing constant is:

```
p(z_k | z_{1:k-1}) = integral p(z_k | x_k) p(x_k | z_{1:k-1}) dx_k
```

**Combined form (the "master equation" of recursive Bayesian estimation):**

```
p(x_k | z_{1:k}) is proportional to p(z_k | x_k) * integral p(x_k | x_{k-1}) p(x_{k-1} | z_{1:k-1}) dx_{k-1}
```

This is exact but generally intractable. The Kalman filter gives the closed-form
solution for the special case of linear dynamics and Gaussian noise.

### 1.2 The Kalman Filter as MMSE Estimator

**Theorem (Kalman, 1960):** For the linear Gaussian system

```
x_k = F_k x_{k-1} + G_k w_{k-1},    w_{k-1} ~ N(0, Q_{k-1})
z_k = H_k x_k + v_k,                  v_k ~ N(0, R_k)
```

the conditional distribution p(x_k | z_{1:k}) is Gaussian for all k, and the
Kalman filter provides the exact minimum mean-square error (MMSE) estimate.

**Proof sketch:** By induction. If p(x_{k-1} | z_{1:k-1}) = N(x_hat_{k-1}, P_{k-1}),
then:

1. **Prediction:** Since x_k = F_k x_{k-1} + G_k w_{k-1} is an affine
   transformation of jointly Gaussian variables:

   ```
   p(x_k | z_{1:k-1}) = N(x_k^-, P_k^-)
   ```

   where:
   ```
   x_k^- = F_k x_hat_{k-1}
   P_k^- = F_k P_{k-1} F_k^T + G_k Q_{k-1} G_k^T
   ```

2. **Update:** The joint distribution of (x_k, z_k) given z_{1:k-1} is:

   ```
   [x_k]       [x_k^-  ]   [P_k^-        P_k^- H_k^T    ]
   [    ] ~ N ( [        ] , [                              ] )
   [z_k ]       [H_k x_k^-]   [H_k P_k^-    H_k P_k^- H_k^T + R_k]
   ```

   By the Gaussian conditioning formula (Schur complement), the posterior is:

   ```
   p(x_k | z_{1:k}) = N(x_hat_k, P_k)
   ```

   with:
   ```
   x_hat_k = x_k^- + K_k (z_k - H_k x_k^-)
   P_k = (I - K_k H_k) P_k^-
   ```

   where K_k is the Kalman gain (derived below).

**Why MMSE:** For Gaussian distributions, the mean equals the mode equals the
conditional expectation. The MMSE estimator is E[x_k | z_{1:k}], which for a
Gaussian posterior is exactly x_hat_k. No other estimator can achieve lower MSE.

### 1.3 Derivation of the Kalman Gain

The Kalman gain K_k is derived by minimizing the trace of the posterior
covariance P_k = E[(x_k - x_hat_k)(x_k - x_hat_k)^T | z_{1:k}].

**Setup:** Define the estimator as:

```
x_hat_k = x_k^- + K (z_k - H_k x_k^-)
```

for some gain matrix K (we seek the optimal K). Define the errors:

```
e_k^- = x_k - x_k^-    (prior error)
e_k   = x_k - x_hat_k   (posterior error)
```

Then:

```
e_k = x_k - x_k^- - K(z_k - H_k x_k^-)
    = e_k^- - K(H_k x_k + v_k - H_k x_k^-)
    = e_k^- - K(H_k e_k^- + v_k)
    = (I - K H_k) e_k^- - K v_k
```

**Posterior covariance:**

```
P_k = E[e_k e_k^T]
    = (I - K H_k) P_k^- (I - K H_k)^T + K R_k K^T
```

(using the fact that e_k^- and v_k are independent). This is the
**Joseph form**, which is numerically stable and valid for any K.

**Minimization:** Take the derivative of tr(P_k) with respect to K and set to zero.

Expand P_k:

```
P_k = P_k^- - K H_k P_k^- - P_k^- H_k^T K^T + K(H_k P_k^- H_k^T + R_k)K^T
```

Using matrix calculus (d/dK tr(AKB) = A^T B^T, d/dK tr(KCK^T) = 2KC for symmetric C):

```
d tr(P_k) / dK = -2 P_k^- H_k^T + 2 K (H_k P_k^- H_k^T + R_k)
```

Setting to zero:

```
K_k (H_k P_k^- H_k^T + R_k) = P_k^- H_k^T
```

Define the **innovation covariance**:

```
S_k = H_k P_k^- H_k^T + R_k
```

Then:

```
K_k = P_k^- H_k^T S_k^{-1}
```

**This is the Kalman gain.** It has a beautiful interpretation:
- P_k^- H_k^T is the cross-covariance between state prediction error and innovation
- S_k^{-1} normalizes by the total innovation uncertainty
- When R_k is large (noisy measurements), K_k is small (trust the prediction)
- When P_k^- is large (uncertain prediction), K_k is large (trust the measurement)

Substituting back:

```
P_k = (I - K_k H_k) P_k^-
```

**Second-order sufficiency:** The Hessian d^2 tr(P_k)/dK^2 = 2 S_k, which is
positive definite, confirming this is indeed a minimum.

### 1.4 Steady-State Kalman Filter and Algebraic Riccati Equation

For time-invariant systems (constant F, H, Q, R), the prediction covariance
P^- converges to a steady-state value P_inf satisfying the **Discrete Algebraic
Riccati Equation (DARE)**:

```
P_inf = F P_inf F^T + G Q G^T - F P_inf H^T (H P_inf H^T + R)^{-1} H P_inf F^T
```

**Conditions for convergence** (Anderson & Moore, 1979):
1. (F, H) is detectable (observability of unstable modes)
2. (F, G sqrt(Q)) is stabilizable (controllability of unstable modes)

Under these conditions, P_inf is the unique positive semi-definite solution,
and the steady-state gain K_inf = P_inf H^T (H P_inf H^T + R)^{-1}
makes (I - K_inf H) F a stable matrix (all eigenvalues inside the unit circle).

**Practical significance for tracking:** After a few updates, the covariance
settles. This means:
- The Kalman gain converges: track responsiveness becomes predictable
- Computational cost reduces: no need to propagate P
- The innovation covariance S becomes constant, simplifying gating

### 1.5 Information Filter (Dual Form)

Define the **information matrix** Y_k = P_k^{-1} and **information state**
y_k = P_k^{-1} x_hat_k. The Kalman filter equations transform to:

**Prediction:**

```
M_k = F_k^{-T} Y_{k-1} F_k^{-1}
Y_k^- = M_k - M_k G_k (G_k^T M_k G_k + Q_{k-1}^{-1})^{-1} G_k^T M_k
y_k^- = Y_k^- F_k Y_{k-1}^{-1} y_{k-1}
```

(The prediction step is more complex due to the matrix inversion lemma.)

**Update:**

```
Y_k = Y_k^- + H_k^T R_k^{-1} H_k
y_k = y_k^- + H_k^T R_k^{-1} z_k
```

**Key advantage:** The update is additive in information. This makes sensor fusion
trivial -- just sum the information contributions from each sensor. For tracking,
this means multiple observations can be fused without iterated matrix inversions.

**When to use:** The information filter is preferred when:
- The initial uncertainty is infinite (P_0^{-1} = 0 is easy; P_0 = inf is not)
- Multiple sensors observe the same state
- Decentralized/distributed tracking architectures

---

## 2. Process Noise Design

### 2.1 Continuous White Noise Acceleration (CWNA) Model

The most common motion model for tracking assumes the target moves with
**nearly constant velocity**, perturbed by white noise acceleration.

**Continuous-time model:**

```
dx(t)/dt = [0 1] x(t) + [0] w(t)
            [0 0]         [1]
```

where x(t) = [position, velocity]^T and w(t) is continuous-time white noise
with power spectral density (PSD) q [m^2/s^3].

The continuous-time state transition matrix is:

```
A_c = [0 1]
      [0 0]

exp(A_c * dt) = [1  dt]
                [0   1]
```

This gives the discrete-time transition F = exp(A_c * dt).

**Discretizing the process noise:**

The discrete-time process noise covariance is:

```
Q_d = integral from 0 to dt of: exp(A_c * tau) * B_c * q * B_c^T * exp(A_c * tau)^T d(tau)
```

where B_c = [0; 1]. Computing the integral:

```
exp(A_c * tau) * B_c = [tau]
                        [ 1 ]
```

So:

```
Q_d = q * integral from 0 to dt of [tau^2  tau] d(tau)
                                     [tau     1 ]

    = q * [dt^3/3   dt^2/2]
          [dt^2/2   dt    ]
```

This is the "exact" discretization. For small dt, it ensures the velocity
random walk accumulates correctly.

### 2.2 The G * Q0 * G^T Formulation

An alternative (and common) approximation treats the process noise as a
**discrete white noise acceleration** applied at each time step.

**Model:** At each step, an independent acceleration impulse a_k ~ N(0, sigma_a^2)
is applied:

```
x_k = F x_{k-1} + G a_k
```

where for 2D tracking (as in UCMCTrack), the state is [px, vx, py, vy]^T:

```
F = [1  dt  0   0 ]      G = [dt^2/2   0    ]
    [0   1  0   0 ]          [dt       0    ]
    [0   0  1  dt ]          [0        dt^2/2]
    [0   0  0   1 ]          [0        dt    ]
```

The process noise covariance is:

```
Q = G * Q0 * G^T

where Q0 = [wx   0 ]   (spectral density matrix)
            [0   wy]
```

**Expanding G * Q0 * G^T:**

```
Q = [wx*dt^4/4    wx*dt^3/2    0             0           ]
    [wx*dt^3/2    wx*dt^2      0             0           ]
    [0            0            wy*dt^4/4     wy*dt^3/2   ]
    [0            0            wy*dt^3/2     wy*dt^2     ]
```

**Physical interpretation of wx, wy:** These are the **power spectral densities
of the acceleration noise** in each axis, with units [m^2/s^4] (or equivalently,
[m^2/s^3] for the continuous PSD).

- wx = 100 means the x-acceleration standard deviation is roughly sqrt(100) = 10 m/s^2,
  scaled by the time factors in G.
- In pixel coordinates (as used in UCMCTrack), wx represents the "jitter budget"
  for horizontal motion.

**Comparison of the two formulations:**

| Property | Exact (integral) | G*Q0*G^T |
|----------|-----------------|----------|
| Q(1,1) position variance | q*dt^3/3 | wx*dt^4/4 |
| Q(2,2) velocity variance | q*dt | wx*dt^2 |
| Exact for | any dt | small dt |
| Relationship | q = sigma_a^2 | wx = sigma_a^2 |

For typical tracking frame rates (30 fps, dt = 1/30), the difference is negligible.
The G*Q0*G^T form is preferred for its simplicity and direct physical interpretation.

### 2.3 Singer Acceleration Model

For **maneuvering targets** (dancers, athletes), constant-velocity is insufficient.
The Singer model (1970) treats acceleration as a correlated random process:

```
da(t)/dt = -alpha * a(t) + w(t)
```

where alpha = 1/tau_m is the reciprocal of the **maneuver time constant** and
w(t) is white noise. This is an Ornstein-Uhlenbeck process for acceleration.

**State vector:** [position, velocity, acceleration]^T

**Continuous transition matrix:**

```
A_c = [0  1  0   ]
      [0  0  1   ]
      [0  0  -alpha]
```

**Discrete transition (exact):**

```
F = [1  dt  (alpha*dt - 1 + exp(-alpha*dt))/alpha^2]
    [0   1  (1 - exp(-alpha*dt))/alpha               ]
    [0   0  exp(-alpha*dt)                            ]
```

**Process noise covariance Q_Singer:**

The Q matrix involves integrals of exp(-alpha*tau) terms. The full expression
(Bar-Shalom, eq. 6.2.3-8) is lengthy but the key parameter is:

```
sigma_a^2 = 2 * alpha * sigma_m^2
```

where sigma_m is the standard deviation of the acceleration.

**When to use Singer vs. CWNA:**
- CWNA (2-state): Good for slowly maneuvering targets, low computational cost
- Singer (3-state): Better for targets that accelerate/decelerate frequently
- For DanceTrack: Singer could help with the rapid direction changes in dance,
  but at the cost of 50% more state dimensions and tuning tau_m

### 2.4 Process Noise and Prediction Uncertainty Growth

The prediction covariance grows as:

```
P_k^- = F P_{k-1} F^T + Q
```

For the constant-velocity model with state [x, v]^T:

```
P_k^-(1,1) = P_{k-1}(1,1) + 2*dt*P_{k-1}(1,2) + dt^2*P_{k-1}(2,2) + Q(1,1)
```

**For a coasted track** (no updates), after n steps without measurement:

```
P_position(n) ~ P_position(0) + n * dt^2 * P_velocity(0) + n * Q(1,1) + n^2 * terms...
```

The position uncertainty grows **quadratically** with time when velocity is
uncertain, and **linearly** from process noise alone if velocity is well-known.

**Implication for tracking:** After max_age frames of coasting:
- The Mahalanobis gate expands, accepting more distant detections
- This is the mechanism by which lost tracks can be recovered
- But if Q is too large, the gate expands too fast, causing ID switches

---

## 3. Mahalanobis Distance Theory

### 3.1 Definition and Statistical Interpretation

The **Mahalanobis distance** (Mahalanobis, 1936) between an observation z and
a predicted observation z_hat with innovation covariance S is:

```
d^2 = (z - z_hat)^T S^{-1} (z - z_hat)
```

where:
```
z_hat = H x^-         (predicted measurement)
S = H P^- H^T + R     (innovation covariance)
```

**Interpretation:** d^2 measures how many "standard deviations" the observation
is from the prediction, accounting for correlations. In the 1D case:

```
d^2 = (z - z_hat)^2 / sigma^2
```

which is simply the squared z-score.

### 3.2 Chi-Squared Distribution of d^2

**Theorem:** If x ~ N(mu, Sigma), then:

```
(x - mu)^T Sigma^{-1} (x - mu) ~ chi^2(n)
```

where n = dim(x).

**Proof:** Let Sigma = L L^T (Cholesky). Define y = L^{-1}(x - mu). Then
y ~ N(0, I_n), and:

```
(x - mu)^T Sigma^{-1} (x - mu) = y^T y = sum_{i=1}^{n} y_i^2
```

Each y_i ~ N(0,1) independently, so the sum of squares follows chi^2(n)
by definition.

**Application to tracking:** If the filter is consistent (i.e., the assumed
noise models are correct), then the innovation epsilon_k = z_k - H x_k^-
is distributed as N(0, S_k), so:

```
d_k^2 = epsilon_k^T S_k^{-1} epsilon_k ~ chi^2(n_z)
```

where n_z is the measurement dimension.

### 3.3 Gating Thresholds

For **n_z = 2** (2D position measurements, as in UCMCTrack):

The CDF of chi^2(2) has the simple closed form:

```
P(d^2 <= t) = 1 - exp(-t/2)
```

Key gating thresholds:

| Threshold t | P(d^2 <= t) | Interpretation |
|------------|-------------|----------------|
| 4.605 | 0.90 | 90% of true associations |
| 5.991 | 0.95 | 95% (common choice) |
| 9.210 | 0.99 | 99% (conservative) |
| 13.816 | 0.999 | 99.9% (very conservative) |

For **n_z = 4** (e.g., position + size):

| Threshold t | P(d^2 <= t) |
|------------|-------------|
| 7.779 | 0.90 |
| 9.488 | 0.95 |
| 13.277 | 0.99 |

**In UCMCTrack:** The gating thresholds a1 and a2 in the cost matrix are applied
to the total cost (Mahalanobis + log|S| + height penalty). The "natural" gate
for chi^2(2) at 95% is about 6, but the log-determinant term shifts the effective
threshold.

### 3.4 Log-Determinant Normalization: Why It Matters

The cost function in UCMCTrack's `distance()` method is:

```
cost = d^2 + log|S|
     = epsilon^T S^{-1} epsilon + log(det(S))
```

This is (up to a constant) the **negative log-likelihood** of the Gaussian
innovation distribution:

```
-log p(z | track) = (n_z/2) log(2*pi) + (1/2) log|S| + (1/2) epsilon^T S^{-1} epsilon
```

Dropping the constant (n_z/2)log(2*pi), multiplying by 2:

```
cost = epsilon^T S^{-1} epsilon + log|S|
```

**Why log|S| is critical:**

Consider two tracks predicting the same z_hat for a detection z:
- Track A: small S (confident prediction), d^2 = 4.0
- Track B: large S (uncertain prediction), d^2 = 2.0

Without log|S|, Track B wins (lower d^2). But Track B only has lower d^2
because its gate is wider -- it's less informative. The log|S| term
penalizes this "uncertainty inflation":

- Track A: cost = 4.0 + log|S_A| (small S => small log term)
- Track B: cost = 2.0 + log|S_B| (large S => large log term)

This correctly implements **likelihood-based comparison** across tracks with
different uncertainty levels.

**Mathematical justification:** This is the Bayesian scoring rule. Among all
scoring rules for probability assessments, the log-likelihood is the unique
proper scoring rule that is local (depends only on the probability assigned
to the realized event). Using d^2 alone is an improper scoring rule that
incentivizes uncertainty inflation.

### 3.5 Connection to Negative Log-Likelihood

For a Gaussian observation model z ~ N(H x^-, S):

```
p(z | x^-, S) = (2*pi)^{-n/2} |S|^{-1/2} exp(-1/2 (z - Hx^-)^T S^{-1} (z - Hx^-))
```

```
-2 log p(z | x^-, S) = n*log(2*pi) + log|S| + epsilon^T S^{-1} epsilon
```

The Mahalanobis distance plus log-determinant is therefore:

```
d^2 + log|S| = -2 log p(z | track) + const
```

**Minimizing this cost is equivalent to maximum likelihood association.**

This connects the Kalman filter's distance metric directly to probabilistic
data association. It is the foundation of methods like JPDA (Joint Probabilistic
Data Association) and MHT (Multiple Hypothesis Tracking).

---

## 4. Assignment Problem Mathematics

### 4.1 Bipartite Matching as Integer Linear Program

The **assignment problem**: given an m x n cost matrix C, find a matching
that minimizes total cost.

**Integer Linear Program (ILP) formulation:**

```
minimize    sum_{i,j} c_{ij} x_{ij}
subject to  sum_j x_{ij} <= 1   for all i  (each track matched at most once)
            sum_i x_{ij} <= 1   for all j  (each detection matched at most once)
            x_{ij} in {0, 1}    for all i,j
```

For the **balanced** case (m = n, requiring perfect matching):
replace <= with = in the constraints.

### 4.2 Total Unimodularity and LP Relaxation

**Theorem (Birkhoff-von Neumann):** The constraint matrix of the assignment
problem is **totally unimodular (TU)**.

A matrix A is TU if every square submatrix has determinant in {-1, 0, 1}.

**Consequence:** When A is TU and b is integral, the LP relaxation
(replacing x in {0,1} with 0 <= x <= 1) always has an integral optimal solution.

**Proof that the assignment constraint matrix is TU:**

The constraint matrix has the form A = [I_m (x) 1_n^T; 1_m^T (x) I_n] where
each column has exactly two 1's (one in the row-sum block, one in the column-sum
block). This is the incidence matrix of a bipartite graph, which is TU by the
Ghouila-Houri characterization: the rows can be partitioned into two sets
(row constraints and column constraints) such that for every column, the sum
of entries in each set differs by at most 1.

**Practical significance:** We can solve the assignment problem by the simplex
method (or any LP solver) and get integer solutions for free. This is why the
Hungarian algorithm, which exploits this structure, runs in polynomial time.

### 4.3 The Hungarian Algorithm

The Hungarian algorithm (Kuhn, 1955; Munkres, 1957) solves the assignment
problem in O(n^3) time. It operates on the **dual** of the LP.

**Dual problem:**

```
maximize    sum_i u_i + sum_j v_j
subject to  u_i + v_j <= c_{ij}   for all i,j
```

where u_i, v_j are the dual variables (row and column potentials).

**Complementary slackness:** A primal-dual pair (x, u, v) is optimal iff:

```
x_{ij} > 0  implies  u_i + v_j = c_{ij}   (tight constraint)
```

**Algorithm steps:**

1. **Initialize potentials:** u_i = min_j c_{ij}, v_j = min_i (c_{ij} - u_i)

2. **Build equality subgraph:** Include edge (i,j) iff u_i + v_j = c_{ij}

3. **Find maximum matching** in the equality subgraph (e.g., via augmenting paths)

4. **If matching is perfect:** Done -- the matching is optimal by complementary slackness.

5. **If not:** Find a minimum vertex cover of the equality subgraph (by Konig's theorem,
   this equals the maximum matching size). Let:
   - S = set of unmatched row vertices + row vertices reachable via alternating paths
   - T = column vertices reachable via alternating paths

   Update potentials:
   ```
   delta = min { c_{ij} - u_i - v_j : i in S, j not in T }
   u_i += delta  for i in S
   v_j -= delta  for j in T
   ```

   This increases the equality subgraph while maintaining dual feasibility.

6. **Repeat** from step 2.

**Termination:** Each iteration either increases the matching size or adds edges
to the equality subgraph. At most n iterations of potential updates between
each matching increase, and at most n matching increases, giving O(n^3) total.

### 4.4 Augmenting Path Interpretation

An **augmenting path** is a path in the bipartite graph that:
- Starts at an unmatched row vertex
- Alternates between unmatched and matched edges
- Ends at an unmatched column vertex

**Berge's theorem:** A matching M is maximum iff there is no M-augmenting path.

**How augmentation works:** Given augmenting path P, flip all edges:
matched edges become unmatched and vice versa. This increases |M| by exactly 1.

**In the tracking context:** An augmenting path represents a chain of
re-assignments: "give track A's detection to track B, give track B's old
detection to track C, and assign the new detection to track A." This is
why Hungarian finds globally optimal assignments, not just greedily optimal ones.

### 4.5 Jonker-Volgenant Algorithm (LAPJV)

UCMCTrack uses `lap.lapjv`, which implements the Jonker-Volgenant algorithm.
This is a shortest augmenting path method that is faster in practice than
the classical Hungarian:

1. **Column reduction:** For each column j, find the row i with minimum cost.
   If row i is free, make the assignment. Otherwise, try to transfer.

2. **Augmenting row reduction:** For each unassigned row, use Dijkstra's
   algorithm (with dual potentials for reduced costs) to find the shortest
   augmenting path.

The worst-case complexity is still O(n^3), but the column reduction phase
typically resolves most assignments, leaving few augmenting paths to find.

**The `extend_cost=True` option:** When the number of tracks != number of
detections, LAPJV pads the cost matrix with a dummy row/column at cost
`cost_limit`. This allows unmatched tracks and detections.

### 4.6 Multi-Frame Assignment: NP-Hardness

**2-frame assignment (standard):** Solvable in O(n^3) as above.

**3-frame assignment:** Given detections in frames 1, 2, 3, find trajectories
(ordered triples) minimizing total cost. This is the **3-dimensional assignment
problem**.

**Theorem (Karp, 1972):** The k-dimensional assignment problem for k >= 3
is NP-hard.

**Proof idea:** Reduction from 3-dimensional matching (3DM), which is one of
Karp's 21 NP-complete problems. Given sets X, Y, Z and triples T subset
X x Y x Z, the decision version asks if there exists a perfect matching.
This maps directly to a 3-frame assignment with 0/1 costs.

**Practical implication:** This is why online trackers use greedy frame-by-frame
assignment (Hungarian per frame) rather than joint multi-frame optimization.
The batch_association module in UCMCTrack uses sliding windows as a practical
approximation to the intractable global multi-frame problem.

---

## 5. Network Flow Formulation of MOT

### 5.1 Graph Construction

The multi-object tracking problem can be modeled as a **min-cost network flow**
problem on a directed graph G = (V, E).

**Node construction:**

For each detection d_i in frame t_i:
- Create an **entry node** u_i and an **exit node** v_i
- Add edge (u_i, v_i) with capacity 1 and cost c_det(d_i)
  (detection cost, encoding confidence)

Add global **source** s and **sink** t.

**Edge construction:**

- **(s, u_i) for all detections:** capacity 1, cost 0.
  Represents: "detection i could start a new trajectory."

- **(v_i, t) for all detections:** capacity 1, cost 0.
  Represents: "detection i could end a trajectory."

- **(v_i, u_j) for compatible pairs (d_i, d_j):** capacity 1,
  cost c_link(d_i, d_j) where d_j is in a later frame than d_i.
  Represents: "detection i and j could be the same object."

- **(s, t):** capacity infinity, cost 0. Ensures feasibility.

**Compatibility:** Typically, (d_i, d_j) is compatible if:
- t_j > t_i (temporal ordering)
- t_j - t_i <= gap_max (maximum frame gap)
- spatial distance is below a threshold

### 5.2 Min-Cost Flow Formulation

**Variables:** f(e) = flow on edge e (integer, 0 or 1 for each edge).

**Objective:**

```
minimize sum_{e in E} c(e) * f(e)
```

**Constraints:**

```
Flow conservation:  sum_{e into v} f(e) = sum_{e out of v} f(e)   for all v != s, t
Capacity:           0 <= f(e) <= cap(e)                            for all e
Supply/demand:      sum_{e out of s} f(e) = sum_{e into t} f(e) = F   (total flow)
```

**Key insight:** Each unit of flow from s to t corresponds to one trajectory.
The total flow F is not fixed a priori -- it is optimized by adding a
**flow cost** for each trajectory (penalizing trajectory creation).

### 5.3 Link Costs

The linking cost c_link(d_i, d_j) is typically:

```
c_link = -log P(d_i, d_j same object) + log P(d_i, d_j different objects)
```

For a Kalman filter-based model:

```
c_link = (1/2) [epsilon^T S^{-1} epsilon + log|S|] + lambda_gap * (t_j - t_i)
```

where epsilon is the innovation (difference between predicted and observed position)
and the gap penalty discourages long-range links.

**Detection cost:**

```
c_det(d_i) = -log(conf_i / (1 - conf_i))    (negative log-odds)
```

This makes low-confidence detections expensive to include.

### 5.4 LP Relaxation and Integrality

**Theorem:** The min-cost flow LP relaxation always has an integral optimal solution.

**Proof:** The constraint matrix of a network flow problem is the **node-arc
incidence matrix** of the directed graph. This matrix is TU (a standard result
in combinatorial optimization; proof by induction on submatrix size, using the
fact that each column has exactly one +1 and one -1). By the same argument as
in Section 4.2, the LP relaxation yields integer solutions.

**Significance:** Min-cost flow is polynomial-time solvable, unlike general ILP.
This makes it practical for offline MOT, where we can process entire sequences.

### 5.5 Successive Shortest Path Algorithm

The standard algorithm for min-cost flow:

1. Start with zero flow (feasible since minimum flow is 0).

2. While there exists an s-t path in the residual graph with negative cost:
   a. Find the **shortest path** from s to t (minimum cost) using Bellman-Ford
      or SPFA (Shortest Path Faster Algorithm).
   b. Augment flow along this path.

3. When no negative-cost path exists, the current flow is optimal.

**Residual graph:** For each edge (u,v) with flow f and capacity c:
- Forward edge (u,v): residual capacity c-f, cost c(u,v)
- Backward edge (v,u): residual capacity f, cost -c(u,v)

**Complexity:** O(F * (V + E * log V)) where F is the optimal flow value,
using Dijkstra with Johnson's reweighting (after one Bellman-Ford pass to
handle negative costs).

**In MCF linker (UCMCTrack):** The implementation uses SPFA (a queue-based
Bellman-Ford variant) which handles negative edges natively. Each augmenting
path adds one trajectory to the solution.

### 5.6 Lifted Edges for Long-Range Connections

Standard network flow only connects detections in consecutive or nearby frames.
**Lifted edges** (Hornakova et al., 2020) extend this:

- Add edges (v_i, u_j) for detections far apart in time (e.g., 50+ frames)
- These edges have high cost (due to spatial uncertainty over long gaps)
- They don't carry flow directly but act as **consistency constraints**

**ILP formulation with lifted edges:**

```
f_lifted(i,j) <= sum_{path from i to j} f_path
```

This says: a lifted edge can only be active if there exists a path of
short-range edges connecting i and j. This allows the solver to maintain
identity through long occlusions without explicitly enumerating all
intermediate detections.

---

## 6. Innovation-Based Adaptive Estimation

### 6.1 Normalized Innovation Squared (NIS)

The **innovation** (or measurement residual) is:

```
epsilon_k = z_k - H_k x_k^-
```

The **Normalized Innovation Squared (NIS)** is:

```
NIS_k = epsilon_k^T S_k^{-1} epsilon_k
```

where S_k = H_k P_k^- H_k^T + R_k is the innovation covariance.

### 6.2 NIS as a Filter Consistency Test

If the filter is correctly tuned (Q and R match reality), then:

```
epsilon_k ~ N(0, S_k)
```

and therefore:

```
NIS_k ~ chi^2(n_z)
```

**Consistency test:** For n_z = 2:
- E[NIS] = 2
- Var[NIS] = 4
- P(NIS > 5.991) = 0.05

If the **average NIS** over a window of N observations significantly exceeds n_z,
the filter is **optimistic** (underestimates uncertainty). If it's significantly
below n_z, the filter is **pessimistic** (overestimates uncertainty).

**Formal test:** The sample mean NIS_bar = (1/N) sum NIS_k should satisfy:

```
N * NIS_bar ~ chi^2(N * n_z) / N   approximately
```

The 95% confidence interval for NIS_bar is approximately:

```
[n_z - 2*sqrt(2*n_z/N), n_z + 2*sqrt(2*n_z/N)]
```

### 6.3 Adaptive Q Scaling

**Problem:** A fixed Q may be too small during maneuvers and too large during
straight-line motion.

**UCMCTrack's approach** (from `kalman.py`):

```python
if nis > 3.5:  # above chi^2(2) expectation + ~1 sigma
    scale = min(nis / 4.0, 8.0)
    Q = Q_base * scale
else:
    Q = Q_base
```

**Mathematical justification:**

The innovation covariance is S = H P^- H^T + R. When Q is too small,
P^- is too small, S is too small, and NIS becomes inflated. The relationship
is approximately:

```
NIS_expected ~ n_z * S_true / S_assumed
```

If NIS = 8 and n_z = 2, then S_true / S_assumed ~ 4, suggesting Q should be
scaled by roughly 4. This is the basis for the `scale = nis / 4.0` heuristic.

**Clamping at 8:** Prevents unbounded Q growth from a single outlier measurement.
This is a robustness measure -- a very large NIS might indicate a false detection
rather than a true maneuver.

### 6.4 Sage-Husa Adaptive Filter

A more principled approach (Sage & Husa, 1969) estimates Q and R online:

**Q estimation:**

```
Q_hat_k = (1 - d_k) * Q_hat_{k-1} + d_k * (K_k epsilon_k epsilon_k^T K_k^T + P_k - F P_{k-1} F^T)
```

**R estimation:**

```
R_hat_k = (1 - d_k) * R_hat_{k-1} + d_k * (epsilon_k epsilon_k^T - H P_k^- H^T)
```

where d_k = (1 - b) / (1 - b^{k+1}) is a forgetting factor with b in (0,1)
typically around 0.95-0.99.

**Issues:**
- Can diverge if initial estimates are poor
- Q_hat may become non-positive-definite (requires projection)
- The exponential forgetting makes it slow to adapt to sudden changes

**Practical recommendation:** The simple NIS-based scaling (as in UCMCTrack) is
more robust for real-time tracking. Sage-Husa is better for stationary systems
with slowly-varying noise characteristics.

### 6.5 Multiple Model Adaptive Estimation (MMAE)

**Concept:** Run multiple Kalman filters in parallel, each with a different
process noise level (representing different maneuver modes).

**Model set:** {M_1, M_2, ..., M_r} with process noises {Q_1, Q_2, ..., Q_r}

For example:
- M_1: Q_1 = Q_base (straight-line motion)
- M_2: Q_2 = 4 * Q_base (gentle maneuver)
- M_3: Q_3 = 16 * Q_base (aggressive maneuver)

**Model probability update:**

```
mu_k(j) = L_k(j) * mu_{k-1}(j) / sum_i L_k(i) * mu_{k-1}(i)
```

where the **model likelihood** is:

```
L_k(j) = N(epsilon_k^(j); 0, S_k^(j))
        = |2*pi*S_k^(j)|^{-1/2} exp(-1/2 * NIS_k^(j))
```

**Combined estimate:**

```
x_hat_k = sum_j mu_k(j) * x_hat_k^(j)
P_k = sum_j mu_k(j) * [P_k^(j) + (x_hat_k^(j) - x_hat_k)(x_hat_k^(j) - x_hat_k)^T]
```

The second term accounts for the **spread of the means** -- even if each filter
has small P, the combined estimate has larger uncertainty if the filters disagree.

**Interacting Multiple Model (IMM):** An extension where models can transition
between each other according to a Markov chain, with mixing of states at each
step. This avoids the MMAE's assumption that the true model is fixed.

---

## 7. Height as Depth Proxy

### 7.1 Pinhole Camera Model

The **pinhole camera model** projects 3D world points to 2D image coordinates:

```
[u]       [f_x   0   c_x] [X]
[v] = 1/Z [0    f_y  c_y] [Y]
[1]       [0     0    1 ] [Z]
```

where (X, Y, Z) are world coordinates, (u, v) are pixel coordinates,
(f_x, f_y) are focal lengths, and (c_x, c_y) is the principal point.

For a person of **world height** H_w standing on a ground plane at depth Z:

```
h_image = f_y * H_w / Z
```

where h_image is the bounding box height in pixels.

### 7.2 Height-Depth Inverse Proportionality

Rearranging:

```
Z = f_y * H_w / h_image
```

**Key insight:** For objects of approximately constant world height (people
are ~1.7m), the image height is inversely proportional to depth:

```
h_image proportional to 1/Z
```

**Consequences for tracking:**

1. If a track has h_image = 200 pixels and a detection has h_image = 100 pixels,
   the detection is approximately twice as far away. Associating them is likely wrong.

2. Height change rate is bounded by maximum approach/recession speed:

   ```
   dh/dt = -f_y * H_w * (dZ/dt) / Z^2 = -h_image * v_z / Z
   ```

   For a person at Z = 10m with h = 200px, moving at v_z = 2 m/s:
   dh/dt ~ 200 * 2 / 10 = 40 px/frame at 30fps ~ 1.3 px/frame

3. Large height changes between consecutive frames are strong evidence of
   ID switch or false detection.

### 7.3 Height Consistency as Soft Constraint

UCMCTrack incorporates height consistency as an additive penalty in the
cost matrix:

```
cost = Mahalanobis(z, track) + log|S| + lambda_h * h_cost(h_det, h_track)
```

**The height cost function used:**

```python
h_ratio = |h_det - h_track| / h_track
h_cost = 32.0 * h_ratio^2
```

This is equivalent to a **Gaussian penalty on log-height-ratio**:

```
h_cost = lambda * (Delta_h / h_track)^2
```

which penalizes relative height change, scale-invariantly.

### 7.4 Optimal Weighting: Why Quadratic h_ratio^2 Works

**Log-height as state variable:**

If we model log(h) as a random walk:

```
log(h_k) = log(h_{k-1}) + w_h,    w_h ~ N(0, sigma_h^2)
```

Then the optimal penalty for a height observation h_det given prediction h_track is:

```
-log p(h_det | h_track) = (log(h_det) - log(h_track))^2 / (2 sigma_h^2) + const
```

For small relative changes, log(h_det/h_track) ~ (h_det - h_track)/h_track = h_ratio.

So:

```
h_cost ~ h_ratio^2 / (2 sigma_h^2)
```

The coefficient 32.0 in UCMCTrack implies sigma_h = 1/sqrt(64) = 0.125,
meaning the expected frame-to-frame height change is about 12.5% of current height.

**Why quadratic, not linear or quartic:**

- **Linear |h_ratio|:** Not differentiable at 0; over-penalizes small changes
  (which are noise, not misassociation). Equivalent to Laplace prior on height.
- **Quadratic h_ratio^2:** Corresponds to Gaussian prior; tolerant of small
  changes, strongly penalizes large changes. This is the MMSE-optimal penalty
  under the Gaussian model.
- **Quartic h_ratio^4:** Would be too permissive for moderate changes and
  too harsh for large ones. No statistical justification.

The quadratic form also ensures the total cost (Mahalanobis + log|S| + h_cost)
remains interpretable as a negative log-likelihood under a joint Gaussian model
over (position, height).

### 7.5 Height in Ground-Plane Projection

UCMCTrack projects detections to a ground plane using the camera model. In this
framework, height provides additional information:

```
Z = f_y * H_assumed / h_image
x_ground = (u - c_x) * Z / f_x
y_ground = Z  (depth axis)
```

The measurement noise R in ground-plane coordinates depends on h_image:

```
sigma_x_ground ~ sigma_u * Z / f_x = sigma_u * H_assumed / (h_image * f_x / f_y)
sigma_y_ground ~ sigma_h * Z^2 / (f_y * H_assumed) = sigma_h * H_assumed / h_image^2 * Z / f_y
```

**Key observation:** The ground-plane uncertainty grows with 1/h_image (for x)
and 1/h_image^2 (for depth). Small, distant objects have much larger position
uncertainty on the ground plane. This is automatically captured by the
measurement noise R when properly derived from the camera model.

---

## Appendix A: Key Matrix Identities

### Woodbury Matrix Identity

```
(A + UCV)^{-1} = A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}
```

Used to convert between Kalman filter and information filter forms, and for
efficient rank-1 updates to covariance matrices.

### Matrix Inversion Lemma (Sherman-Morrison-Woodbury)

Special case with C = I:

```
(A + UU^T)^{-1} = A^{-1} - A^{-1} U (I + U^T A^{-1} U)^{-1} U^T A^{-1}
```

### Schur Complement

For the block matrix M = [[A, B], [C, D]] with D invertible:

```
M/D = A - B D^{-1} C
```

The Kalman gain formula K = P^- H^T (H P^- H^T + R)^{-1} is obtained by
conditioning on the Schur complement of the joint distribution of (x, z).

### Matrix Differentiation Rules

For symmetric S and arbitrary K:

```
d/dK tr(K S K^T) = 2 K S
d/dK tr(A K) = A^T
d/dK tr(K^T A) = A
```

These are used in deriving the Kalman gain from the trace minimization problem.

---

## Appendix B: Chi-Squared Distribution Reference

The chi-squared distribution with k degrees of freedom:

```
f(x; k) = x^{k/2 - 1} exp(-x/2) / (2^{k/2} Gamma(k/2))
```

**Moments:**
```
E[chi^2(k)] = k
Var[chi^2(k)] = 2k
```

**Gating table (P(X > threshold)):**

| DOF | P=0.25 | P=0.10 | P=0.05 | P=0.01 | P=0.001 |
|-----|--------|--------|--------|--------|---------|
| 1 | 1.323 | 2.706 | 3.841 | 6.635 | 10.828 |
| 2 | 2.773 | 4.605 | 5.991 | 9.210 | 13.816 |
| 3 | 4.108 | 6.251 | 7.815 | 11.345 | 16.266 |
| 4 | 5.385 | 7.779 | 9.488 | 13.277 | 18.467 |
| 5 | 6.626 | 9.236 | 11.070 | 15.086 | 20.515 |
| 6 | 7.841 | 10.645 | 12.592 | 16.812 | 22.458 |

For UCMCTrack with 2D measurements: use DOF = 2 row.
The NIS threshold of 3.5 in the adaptive Q code corresponds to P ~ 0.17.

---

## Appendix C: Notation Summary

| Symbol | Meaning |
|--------|---------|
| x_k | State vector at time k |
| z_k | Measurement vector at time k |
| F (or Phi) | State transition matrix |
| H | Observation/measurement matrix |
| Q | Process noise covariance |
| R | Measurement noise covariance |
| P | State estimation error covariance |
| P^- | Predicted (prior) covariance |
| K | Kalman gain |
| S | Innovation covariance = H P^- H^T + R |
| epsilon | Innovation = z - H x^- |
| d^2 | Mahalanobis distance squared |
| wx, wy | Process noise spectral density (acceleration PSD) |
| G | Noise input matrix (maps acceleration to state) |
| NIS | Normalized Innovation Squared |
| Y | Information matrix = P^{-1} |
| f_x, f_y | Camera focal lengths (pixels) |
| H_w | World height of tracked object |
| h_image | Bounding box height in pixels |
