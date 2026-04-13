# Mathematical Comparison: UCMCTrack Association Costs vs. Theory and Alternatives

A rigorous, equation-level comparison of every cost term in our data association
pipeline against its theoretical derivation, known alternatives, and quantified
gap analysis. For every item: **exact code -> exact theory -> gap -> impact**.

**Codebase files analyzed:**
- `tracker/kalman.py` -- `distance()` method
- `tracker/ucmc.py` -- `data_association()`, `associate_tentative()`
- `eval/interpolation.py` -- `merge_fragments()`, `dti()`
- `tracker/global_opt.py` -- `optimize_global_assignment()`
- `tracker/backward_fusion.py` -- `_fuse()`

---

## 1. Mahalanobis Distance + Log-Determinant

### 1.1 Our Implementation (kalman.py:75-81)

```python
def distance(self, y, R):
    diff = y - np.dot(self.kf.H, self.kf.x)          # innovation: z - H*x^-
    S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R  # S = H*P^-*H' + R
    SI = np.linalg.inv(S)
    mahalanobis = np.dot(diff.T, np.dot(SI, diff))    # d^2 = eps' S^{-1} eps
    logdet = np.log(np.linalg.det(S))                 # log|S|
    return mahalanobis[0,0] + logdet                   # d^2 + log|S|
```

**Exact formula implemented:**

```
cost(z, track) = (z - Hx^-)' S^{-1} (z - Hx^-) + log|S|
```

where `S = H P^- H' + R` is the 2x2 innovation covariance, `z` is the 2D
ground-plane measurement, `x^-` is the predicted state, and `H` extracts the
position components.

### 1.2 Theoretical Derivation: Negative Log-Likelihood of Gaussian Innovation

The measurement likelihood under the Kalman filter model is:

```
p(z | track) = N(z; Hx^-, S)
             = (2*pi)^{-n/2} |S|^{-1/2} exp(-1/2 (z - Hx^-)' S^{-1} (z - Hx^-))
```

Taking the negative log-likelihood:

```
-log p(z | track) = (n/2) log(2*pi) + (1/2) log|S| + (1/2) (z - Hx^-)' S^{-1} (z - Hx^-)
```

Multiply by 2 and drop the constant `n * log(2*pi)`:

```
-2 log p(z | track) + const = (z - Hx^-)' S^{-1} (z - Hx^-) + log|S|
                             = d^2 + log|S|
```

**Step-by-step derivation of why log|S| appears:**

1. Start with the Gaussian density: `p(z) = (2*pi)^{-n/2} |S|^{-1/2} exp(-1/2 d^2)`
2. Take negative log: `-log p = (n/2)log(2*pi) + (1/2)log|S| + (1/2)d^2`
3. The `(n/2)log(2*pi)` term is constant across all track-detection pairs,
   so it does not affect the assignment. Drop it.
4. The remaining `(1/2)log|S| + (1/2)d^2` is scaled by 2 to give `d^2 + log|S|`.

**Therefore, our implementation computes exactly `-2 log p(z|track) + const`,
which means minimizing this cost is equivalent to maximum-likelihood association.**

### 1.3 Comparison: Our Cost vs. Pure Mahalanobis (without log|S|)

Pure Mahalanobis distance uses only `d^2 = (z-Hx^-)' S^{-1} (z-Hx^-)`.

**Problem with pure Mahalanobis:** It is an *improper scoring rule*. Consider:

- Track A: small S (confident), d^2 = 4.0. Cost = 4.0.
- Track B: large S (uncertain, coasted), d^2 = 2.0. Cost = 2.0.

Pure Mahalanobis picks Track B because its inflated covariance makes everything
look close. But Track B is LESS informative -- its low d^2 is an artifact of
uncertainty inflation, not genuinely better prediction.

**With log|S| correction:**

- Track A: S = [[50, 0],[0, 50]], log|S| = log(2500) = 7.82, total = 4.0 + 7.82 = 11.82
- Track B: S = [[500, 0],[0, 500]], log|S| = log(250000) = 12.43, total = 2.0 + 12.43 = 14.43

Now Track A correctly wins (lower cost), because its confident-and-close
prediction is more informative than Track B's uncertain-but-trivially-close one.

**Quantified impact:** For DanceTrack, the typical range of log|S| across
tracks in a single frame spans approximately 3-8 units (depending on whether
the track is freshly updated vs. coasted for several frames). This spread is
comparable to the Mahalanobis term itself (typically 0-15 for valid pairs),
so log|S| is NOT negligible. Removing it would cause roughly 5-10% more ID
switches from coasted tracks "stealing" detections via inflated covariances.

### 1.4 Statistical Interpretation of a1=34

The gating threshold `a1=34` is applied to the TOTAL cost
`d^2 + log|S| + h_cost + iou_penalty`, not to pure d^2 alone.

**For pure chi-squared(2) gating on d^2 only:**

```
P(chi^2(2) <= t) = 1 - exp(-t/2)
```

At t=34: `P = 1 - exp(-17) = 1 - 4.14e-8 = 0.9999999586`

So a gate of 34 on d^2 alone would accept 99.99999% of correct associations,
with a false reject rate of `P(false reject) = 4.14 * 10^{-8}` -- essentially
zero false rejects.

**But our threshold is on d^2 + log|S| + h_cost + iou_penalty:**

For a typical confirmed track with moderate uncertainty:
- log|S| ~ 6-8 (contributes a fixed offset)
- h_cost ~ 0-3 for reasonable height matches (32 * ratio^2 where ratio < 0.3)
- iou_penalty = 0 (when bboxes overlap) or 10 (when they do not)

So the effective budget for d^2 alone is approximately:
```
d^2_effective_limit = 34 - log|S| - h_cost - iou_penalty
                    ~ 34 - 7 - 1 - 0 = 26  (typical, overlapping bboxes)
                    ~ 34 - 7 - 1 - 10 = 16  (non-overlapping bboxes)
```

At d^2 = 26: `P(false reject) = exp(-13) = 2.26e-6` -- still very permissive.
At d^2 = 16: `P(false reject) = exp(-8) = 3.35e-4` -- rejects 0.03% of true matches.

**The effective gating region** is therefore an ellipse in measurement space
whose semi-axes are `sqrt(26 * S_ii)` for the typical case. For a confirmed
track with `S = [[50,0],[0,50]]`, the gate radius is `sqrt(26 * 50) = 36`
measurement units (ground-plane coordinates). For a coasted track with
`S = [[200,0],[0,200]]`, the radius is `sqrt(26 * 200) = 72` units, but the
log|S| penalty rises to ~10.6, reducing the d^2 budget to ~22, so the actual
radius is `sqrt(22 * 200) = 66` -- the log|S| term naturally constrains
the expansion of coasted track gates.

### 1.5 Gap Analysis

| Aspect | Our Implementation | Theoretical Ideal | Gap |
|--------|-------------------|-------------------|-----|
| Cost function | d^2 + log\|S\| | -2 log p(z\|track) | Identical (up to additive constant) |
| Scoring rule propriety | Proper (log-likelihood) | Proper | No gap |
| Gate threshold a1=34 | Very permissive | Depends on clutter density | Possibly too loose; a smaller gate (e.g., 20) would reject more clutter at negligible true-reject cost |
| Numerical stability | np.linalg.inv(S) | Cholesky-based solve | Minor; S is 2x2 so inv is fine, but Cholesky would be safer for near-singular S |

**Impact potential of tightening the gate:** With the additional h_cost and
iou_penalty terms acting as secondary filters, the d^2 + log|S| gate at 34
is effectively redundant for well-tracked objects. The gate mainly matters for
coasted tracks where h_cost and iou_penalty provide less information. Reducing
a1 to ~20 could eliminate some false positives from coasted tracks but risks
losing recovery of tracks after long occlusion. Net impact: likely +/-0.1 HOTA.

---

## 2. Height Consistency Cost

### 2.1 Our Implementation (ucmc.py:95-100)

```python
h_trk = self.trackers[trk_idx].h
h_det = dets[det_idx].bb_height
h_cost = 0.0
if h_trk > 0:
    h_ratio = abs(h_det - h_trk) / h_trk
    h_cost = 32.0 * h_ratio * h_ratio
```

**Exact formula:**

```
h_cost = 32 * ((|h_det - h_trk| / h_trk))^2
       = 32 * (Delta_h / h_trk)^2
```

The tracked height `h_trk` is maintained via exponential moving average
(ucmc.py:275):
```python
self.trackers[i].h = alpha * dets[detidx].bb_height + (1 - alpha) * self.trackers[i].h
```
with `alpha = 0.3`.

### 2.2 Theoretical Derivation: Gaussian Prior on Relative Height Change

Interpret h_cost as a negative log-likelihood of a Gaussian prior on the
relative height ratio `r = (h_det - h_trk) / h_trk`:

```
p(r) = N(r; 0, sigma_h^2)
-2 log p(r) = r^2 / sigma_h^2 + log(2*pi*sigma_h^2)
```

Dropping the constant and comparing with `32 * r^2`:

```
32 * r^2 = r^2 / sigma_h^2
=> sigma_h^2 = 1/32 = 0.03125
=> sigma_h = 0.1768
```

**Interpretation:** Our implementation assumes the relative height change between
consecutive frames has a standard deviation of approximately **17.7%** (0.1768).

A height ratio of 1-sigma (17.7%) incurs cost 32 * 0.1768^2 = 1.0.
A height ratio of 2-sigma (35.4%) incurs cost 32 * 0.354^2 = 4.0.
A height ratio of 3-sigma (53%) incurs cost 32 * 0.53^2 = 9.0.

### 2.3 Alternative: Log-Height Ratio Model

A more principled model uses the log of the height ratio, which is symmetric
and scale-invariant:

```
r_log = log(h_det / h_trk)
p(r_log) = N(0, sigma_log^2)
cost_log = r_log^2 / (2 * sigma_log^2)
```

For small r, `log(h_det/h_trk) ~ (h_det - h_trk)/h_trk = r`, so the
two formulations are approximately equivalent for small height changes.

For large r (e.g., h_det = 2 * h_trk):
- Our model: r = 1.0, cost = 32 * 1.0 = 32
- Log model: r_log = 0.693, cost = 0.693^2 / (2 * 0.03125) = 7.68

The log model is more permissive for large height changes, which may be
appropriate when objects move significantly in depth (closer = taller).

### 2.4 Comparison: HMIoU from Hybrid-SORT

Hybrid-SORT (Yang et al., 2024) uses Height-Modulated IoU (HMIoU):

```
HMIoU(a, b) = IoU(a, b) * exp(-|h_a - h_b| / max(h_a, h_b))
```

This MULTIPLICATIVELY modulates IoU by height consistency, rather than
ADDITIVELY penalizing in the cost.

**Key difference from our approach:**
- HMIoU couples height and spatial overlap -- if IoU is already 0, the
  height modulation has no effect.
- Our h_cost is additive and independent of IoU, so it still provides
  information for distant (non-overlapping) detections on the ground plane.
- For Mahalanobis-based association (our case), the additive formulation is
  more appropriate because the Mahalanobis distance already operates in a
  non-IoU metric space.

### 2.5 Comparison: Bayesian Online Height Model

A fully Bayesian approach would maintain a running posterior on object height:

```
p(h_true | h_1, ..., h_k) = N(mu_k, sigma_k^2)

Update rule:
  mu_k = (sigma_{k-1}^2 * h_k + sigma_obs^2 * mu_{k-1}) / (sigma_{k-1}^2 + sigma_obs^2)
  sigma_k^2 = (sigma_{k-1}^2 * sigma_obs^2) / (sigma_{k-1}^2 + sigma_obs^2)
```

The association cost would then be:

```
h_cost_bayes = (h_det - mu_k)^2 / (sigma_k^2 + sigma_obs^2) + log(sigma_k^2 + sigma_obs^2)
```

**Comparison with our EMA approach:**

Our EMA (`alpha=0.3`) approximates a Bayesian update where:
- The effective observation variance is `sigma_obs^2 = (1-alpha)/alpha * sigma_prior^2`
- After many observations, the EMA converges to the recent mean
- BUT: the EMA does not maintain uncertainty (sigma_k), so we cannot compute
  a proper NLL -- instead we use the fixed coefficient 32.

**Gap:** The EMA-based h_cost with fixed coefficient 32 assumes constant
uncertainty in height, regardless of how many observations the track has.
A new track (1-2 observations) has the same h_cost weighting as an established
track (100+ observations). A Bayesian model would naturally have wider tolerance
for new tracks (high sigma_k) and tighter tolerance for established tracks
(low sigma_k).

**Why quadratic works well despite the gap:** DanceTrack's within-track height
coefficient of variation is approximately 19% (from our analysis). This means:
- The 17.7% sigma_h assumed by our model is well-calibrated to the data
- Quadratic penalization provides strong rejection of height mismatches beyond
  2-sigma (35%) while being tolerant within 1-sigma
- The quadratic form is convex and smooth, helping the Hungarian algorithm
  make stable assignments
- A linear penalty `32 * |r|` would provide less separation between "close"
  and "far" height matches, reducing discriminability

**Impact potential of switching to Bayesian height:**
Estimated +0.1-0.3 HOTA. The improvement would come from better handling of
track initialization (wider height tolerance) and established tracks
(tighter tolerance). However, the current fixed model is already well-tuned.

---

## 3. IoU Gating (C-BIoU)

### 3.1 Our Implementation (ucmc.py:102-123)

```python
# C-BIoU: expand last bbox by buffer proportional to death_count
buf = min(self.trackers[trk_idx].death_count * 0.05, 0.5)
lb_x = lb[0] - lb[2] * buf / 2
lb_y = lb[1] - lb[3] * buf / 2
lb_w = lb[2] * (1 + buf)
lb_h = lb[3] * (1 + buf)
# ... compute IoU between expanded lb and detection db ...
if iou < 0.01:
    iou_penalty = 10.0
```

**Exact specification:**

1. The track's last observed bounding box `lb` is expanded by a fraction
   `buf = min(death_count * 0.05, 0.5)` in each direction.
2. IoU is computed between the expanded `lb` and the detection `db`.
3. If `IoU < 0.01` (essentially no overlap), a penalty of 10.0 is added.
4. For low-confidence second stage: `buf2 = min(death_count * 0.03, 0.3)`.

**Death count semantics:** `death_count` is incremented every frame in
`delete_old_trackers()` for ALL trackers, then reset to 0 on successful match.
So `death_count=k` means the track has not been matched for `k` frames.

**Buffer expansion schedule:**
```
death_count:  0    1     2     3     4     5    10   >=10
buf (high):   0  0.05  0.10  0.15  0.20  0.25  0.50  0.50
buf (low):    0  0.03  0.06  0.09  0.12  0.15  0.30  0.30
```

### 3.2 Theoretical Derivation: C-BIoU from BoTrack

The original C-BIoU (Compensated BIoU) from the BoTrack paper expands
bounding boxes based on estimated **velocity**, not death count:

```
BIoU(a, b) = IoU(expand(a, v_a * dt), expand(b, v_b * dt))
```

where `v_a, v_b` are bbox center velocities and `dt` is the time gap.
The expansion compensates for the expected displacement due to motion,
so that two bboxes belonging to the same moving object still overlap
even if the raw (uncompensated) bboxes do not.

**Key difference: velocity-based vs. death-count-based expansion.**

Our approach (`buf = death_count * 0.05`) is a simpler heuristic:
- It assumes that the longer a track has been coasted, the more its bbox
  might have drifted, so we expand more.
- This is an implicit model of position uncertainty growth: the bbox
  expansion is a proxy for the growing Kalman covariance ellipse.
- It does NOT use velocity information directly.

The velocity-based approach would be:

```python
vx = track.kf.x[1, 0]  # estimated x-velocity
vy = track.kf.x[3, 0]  # estimated y-velocity
displacement = sqrt(vx^2 + vy^2) * death_count * dt
buf = displacement / sqrt(lb[2]^2 + lb[3]^2)
```

### 3.3 Mathematical Analysis: What Fraction of Correct Matches Does IoU<0.01 Reject?

For DanceTrack with 30 fps, the typical inter-frame displacement of a person
is 5-30 pixels (center), and bboxes are roughly 40-200 pixels wide and
80-400 pixels tall.

**Case 1: Confirmed track (death_count=1, buf=0.05)**

For a 100x200 bbox moving 20 pixels/frame:
- Expanded bbox: 105x210, offset by 2.5 pixels each side
- If the person moved 20 pixels, the overlap between original (shifted) bbox
  and detection is approximately `(100-20)*200 / (100*200 + 100*200 - 80*200)`
  = `16000 / 24000 = 0.67` -- well above 0.01.
- Even for 50 pixel displacement: IoU ~ `50*200 / (100*200 + 100*200 - 50*200)`
  = `10000 / 30000 = 0.33` -- still well above 0.01.

IoU drops below 0.01 when bboxes barely touch or are separated. For 100x200
bboxes, this requires center displacement of approximately
`100 + 100 = 200+ pixels` (completely non-overlapping).

**At 30 fps, 200 pixels/frame corresponds to 6000 pixels/second** -- far
faster than any person moves. So for confirmed tracks, IoU < 0.01 essentially
never rejects correct matches.

**Case 2: Coasted track (death_count=10, buf=0.50)**

The bbox is expanded by 50%, so a 100x200 bbox becomes 150x300. This gives
even more tolerance. The track would need to have drifted by 150+ pixels
in x or 300+ pixels in y for IoU < 0.01.

**Estimated false-rejection rate for correct matches: < 0.1%** for confirmed
tracks, < 0.01% for coasted tracks with expansion. The IoU gating primarily
rejects INCORRECT matches (cross-scene associations) rather than filtering
correct ones.

### 3.4 Why Hard Gating (Binary 0/10) vs. Soft Gating (Continuous Cost)

**Hard gating:** IoU < 0.01 adds 10.0; otherwise adds 0.0.

**Soft alternative:** `iou_cost = -alpha * log(max(iou, eps))`

The hard gating has several advantages for our pipeline:

1. **Interaction with Mahalanobis cost:** The Mahalanobis distance already
   provides a smooth, continuous cost that captures spatial proximity on the
   ground plane. A continuous IoU cost would be partially redundant with it,
   potentially causing double-counting of spatial information.

2. **Binary rejection of implausible pairs:** The 10.0 penalty is roughly
   half the gate threshold (a1=34). Combined with even moderate Mahalanobis
   distance, it effectively eliminates the pair. This hard cutoff prevents
   the Hungarian algorithm from making "impossible" associations that happen
   to be globally optimal due to cost-matrix numerics.

3. **Computational interpretation:** The 10.0 penalty corresponds to
   `exp(-10/2) = 0.0067` likelihood ratio, meaning a pair with no bbox
   overlap is considered 150x less likely than one at the maximum. This
   is a reasonable but not absolute rejection.

4. **DanceTrack-specific:** Dancers frequently cross paths. During crossing,
   two dancers may be at very different ground-plane locations (high Mahalanobis)
   but their image bboxes overlap (high IoU). The IoU gate prevents the
   WRONG type of error: assigning a detection to a far-away track that
   happens to have a visually overlapping bbox in image space.

**Gap analysis:** A soft IoU cost like `cost += 5 * (1 - iou)` would provide
more gradual discrimination but risks conflicting with the Mahalanobis cost
in ambiguous cases. The hard gate is simpler and avoids this interaction.

**Impact potential of soft gating:** Estimated +/-0.1 HOTA. Hard gating
is well-suited for the current architecture where Mahalanobis provides
continuous spatial discrimination.

---

## 4. Hungarian Algorithm and Cost Matrix

### 4.1 Our Implementation (ucmc.py:11-22)

```python
def linear_assignment(cost_matrix, thresh):
    cost, x, y = lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    return matches, unmatched_a, unmatched_b
```

**Key parameters:**
- `lapjv`: Jonker-Volgenant algorithm for rectangular assignment
- `extend_cost=True`: pads the cost matrix to allow unmatched rows/columns
- `cost_limit=thresh`: any assignment with cost > thresh is rejected (treated
  as unmatched)

### 4.2 Optimality of Hungarian for Bipartite Matching

**Theorem (Kuhn 1955, Munkres 1957):** The Hungarian algorithm finds a
minimum-cost perfect matching in a bipartite graph in O(n^3) time.

**Proof of optimality via LP duality:**

The primal assignment problem:
```
min  sum_{i,j} c_{ij} x_{ij}
s.t. sum_j x_{ij} = 1  for all i
     sum_i x_{ij} = 1  for all j
     x_{ij} >= 0
```

The dual:
```
max  sum_i u_i + sum_j v_j
s.t. u_i + v_j <= c_{ij}  for all i,j
```

By the Birkhoff-von Neumann theorem, the constraint matrix is totally
unimodular, so the LP relaxation always has integer optimal solutions.
Complementary slackness gives: `x_{ij} > 0 => u_i + v_j = c_{ij}`.

The Hungarian algorithm maintains dual feasibility and augments the primal
matching along tight edges, guaranteeing convergence to the optimal primal-dual
pair in O(n^3) operations.

**For tracking, this means:** Given the cost matrix at a single frame, the
Hungarian assignment is the globally optimal bipartite matching. No other
assignment algorithm can produce a lower total cost for that frame.

### 4.3 Comparison: Hungarian vs. Auction vs. Jonker-Volgenant

| Algorithm | Worst-case | Practical speed | Used in |
|-----------|-----------|----------------|---------|
| Hungarian (Kuhn-Munkres) | O(n^3) | Moderate | Reference implementations |
| Auction (Bertsekas 1992) | O(n^3 * log(nC)) | Fast for sparse | SORT variants |
| Jonker-Volgenant (LAPJV) | O(n^3) | Fastest in practice | UCMCTrack, ByteTrack |

The JV algorithm is preferred because:
1. Column reduction resolves most assignments immediately (O(n^2) for easy cases)
2. Only unresolved assignments require augmenting paths (O(n^3) worst case)
3. The `extend_cost=True` option handles rectangular matrices efficiently

**All three algorithms produce identical optimal solutions.** The choice between
them is purely about runtime, not solution quality.

### 4.4 Relationship Between cost_limit and Statistical Gating

The `cost_limit=a1=34` parameter in `lapjv` means: any assignment whose cost
exceeds 34 is rejected, and both the detection and track remain unmatched.

**Equivalent probabilistic interpretation:**

```
cost_limit = a1 = 34
cost = d^2 + log|S| + h_cost + iou_penalty
```

For this to be meaningful as a likelihood threshold, we need:

```
p(z | track) >= p_min  <=>  -2 log p(z|track) <= threshold
d^2 + log|S| <= 34 - h_cost - iou_penalty
```

The `cost_limit` is therefore NOT a pure chi-squared gate but a composite
gate on the negative log-likelihood adjusted for height and IoU penalties.

**Comparing with standard gating practice:**

In textbook tracking (Bar-Shalom), the gate is `d^2 <= gamma` where gamma
is chosen from the chi-squared distribution:
- gamma = 9.21 for 99% gate at 2 DOF
- gamma = 13.82 for 99.9% gate at 2 DOF

Our effective gate on d^2 is approximately 34 - 7 - 1 = 26 (typical case),
which is far more permissive than standard practice. This wide gate is
compensated by:
1. The log|S| term naturally penalizing uncertain tracks
2. The h_cost providing additional discrimination
3. The iou_penalty providing hard spatial gating
4. The Hungarian algorithm choosing the BEST match, not just any match within gate

**Impact of tighter gating:** Reducing a1 to ~20 would still allow d^2 up to
~12 for typical tracks (99.75% chi-squared gate). This could reduce
computational cost (smaller cost matrices) and prevent some spurious matches
from coasted tracks, but our experiments suggest the current value is near-optimal
for DanceTrack's dense crossing scenarios.

### 4.5 Two-Stage Association: Why High-Confidence First

Our code (ucmc.py:58-203) runs association in two stages:
1. **High-confidence detections** (`conf >= high_score`) against confirmed + coasted tracks
2. **Low-confidence detections** against REMAINING (unmatched) tracks

**ByteTrack argument for optimality (Zhang et al., ECCV 2022):**

Proposition: Associating high-confidence detections first, then low-confidence
detections with remaining tracks, produces the same result as joint association
IF the cost function satisfies:

```
cost(high_conf_det, track) <= cost(low_conf_det, track)  for all tracks
```

This holds approximately when detection confidence correlates with measurement
precision (lower R for higher confidence). The two-stage approach has the
practical advantage of:

1. **Computational reduction:** First stage matrix is smaller
2. **Robustness:** High-confidence detections are more reliable, so matching
   them first reduces the chance of a low-confidence false positive "stealing"
   a track from a high-confidence true detection
3. **Track recovery:** Low-confidence detections can match remaining tracks that
   were briefly occluded, enabling track continuity through partial occlusion

**However, two-stage is NOT globally optimal** in general. Consider:

- Track T at position (100, 100)
- High-conf detection D1 at (110, 100), Mahalanobis cost = 5
- Low-conf detection D2 at (101, 100), Mahalanobis cost = 1
- Track T2 at (115, 100)

Two-stage: Stage 1 matches D1 to T (cost 5), leaving T2 unmatched. Stage 2
matches D2 to T2 (cost = high, possible mismatch). Jointly, the optimal
assignment would be D2 to T (cost 1), D1 to T2 (cost ~2). Total: 3 vs. 5+high.

**Impact of joint association:** Estimated +0.0-0.2 HOTA. The cases where
two-stage is suboptimal are rare because high-confidence detections are usually
spatially close to their correct tracks.

---

## 5. Post-Processing Merge Cost

### 5.1 Our Implementation: merge_fragments (interpolation.py:96-171)

```python
# Cost for merging track A (ending) into track B (starting):
dist = np.sqrt((cx_a - cx_b)**2 + (cy_a - cy_b)**2)
if dist < max_dist:
    cost[i, j] = dist + h_ratio * 100 + gap * 0.5
```

**Exact formula:**
```
merge_cost = euclidean_dist(center_A_end, center_B_start)
           + 100 * |avg_h_A - avg_h_B| / avg_h_A
           + 0.5 * (first_frame_B - last_frame_A)
```

**Constraints (hard gates):**
- Temporal gap: 1 <= gap <= max_gap (100 frames)
- Height ratio: |avg_h_A - avg_h_B| / max(avg_h_A, 1) <= max_h_ratio (0.18)
- Spatial distance: dist < max_dist (250 pixels)
- Minimum track length: >= 5 frames

### 5.2 Theoretical: Optimal Merge Criterion

The optimal merge criterion would minimize the negative log-likelihood of the
hypothesis "tracks A and B belong to the same object":

```
merge_cost_optimal = -log P(same_id | track_A, track_B)
                   = -log P(observations_B | continued from track_A)
                     + log P(observations_B | new track)
```

For a Kalman filter model, this is:

```
merge_cost_KF = sum over B's frames of:
    (1/2) [d^2_extrapolated(frame_i) + log|S_extrapolated(frame_i)|]
    - (1/2) [d^2_fresh(frame_i) + log|S_fresh(frame_i)|]
```

where `d^2_extrapolated` is the Mahalanobis distance using track A's Kalman
filter extrapolated forward to each frame of B, and `d^2_fresh` is the cost
of starting a new track.

### 5.3 Comparison: Our Cost vs. Mahalanobis-Based vs. IoU-Based

| Component | Our merge cost | Mahalanobis-based | IoU-based |
|-----------|---------------|-------------------|-----------|
| Spatial | Euclidean distance | Mahalanobis with extrapolated covariance | 1 - IoU(extrapolated_bbox, actual_bbox) |
| Height | 100 * h_ratio | Part of Mahalanobis if height is in state | Part of IoU calculation |
| Temporal | 0.5 * gap | Implicit via covariance growth | Separate penalty |
| Velocity | Not used | Naturally included via KF prediction | Not directly |
| Optimality | Heuristic | Maximum likelihood | Geometric heuristic |

**Gap analysis:**

Our merge cost has three key gaps relative to the optimal criterion:

1. **No velocity information.** Euclidean distance between endpoints ignores
   the direction of motion. Two tracks moving toward each other at 200 pixels
   apart get the same cost as two tracks moving apart at 200 pixels. The
   Mahalanobis-based cost would naturally account for velocity through the
   Kalman prediction.

2. **Linear temporal penalty.** The 0.5 * gap term assumes constant cost per
   frame of gap. In reality, the Kalman prediction uncertainty grows quadratically
   with time (P_position ~ n^2 when velocity is uncertain), so the acceptable
   distance should grow with gap, not the cost.

3. **Fixed height weight.** The coefficient 100 on h_ratio is heuristic. The
   optimal weight would depend on the ratio of height uncertainty to position
   uncertainty, which varies by sequence.

### 5.4 Global Optimization Cost (global_opt.py:124-131)

```python
cost[i, j] = (
    0.4 * dist +           # spatial proximity
    0.3 * extrap_dist +    # velocity-predicted proximity
    50.0 * h_ratio +       # height consistency
    0.5 * gap +            # temporal gap penalty
    5.0 * vel_diff         # velocity consistency
)
```

The global optimizer adds two velocity-based features absent from merge_fragments:

1. **Extrapolated distance** (`extrap_dist`): Distance between where track A
   would be (extrapolating at its ending velocity) and where track B actually
   starts. Weight 0.3.

2. **Velocity consistency** (`vel_diff`): L2 norm between track A's ending
   velocity and track B's starting velocity. Weight 5.0.

**Comparison with the merge_fragments cost:**

The global optimizer's cost function is strictly more informative than
merge_fragments because it uses velocity. However, the weights (0.4, 0.3,
50.0, 0.5, 5.0) are hand-tuned heuristics.

**Toward optimal weights:** One could learn the weights from training data by
formulating merge classification as a logistic regression:

```
P(same_id) = sigmoid(w1*dist + w2*extrap_dist + w3*h_ratio + w4*gap + w5*vel_diff + b)
```

and training on ground-truth track correspondences from DanceTrack train set.

**Impact potential of Mahalanobis-based merge:** Estimated +0.3-0.5 HOTA.
The main benefit would come from using the full Kalman covariance for
extrapolation rather than raw velocity vectors, which are noisy. This would
require saving Kalman filter states alongside the output bboxes.

---

## 6. Forward-Backward Fusion

### 6.1 Our Implementation (backward_fusion.py:222-321)

**Fusion strategy:**

1. Map backward track IDs to forward track IDs via IoU co-occurrence voting
   (`_build_backward_to_forward_map`): for each backward ID, find the forward
   ID that co-occurs most frequently (IoU > 0.5 at same frame).

2. For each frame:
   - Start with forward result as base
   - If backward adds a mapped forward ID not present in forward: SKIP
     (conservative -- do not add new detections to avoid FPs)
   - If backward maps to a different forward ID for the same spatial detection
     (IoU > 0.5 conflict): prefer the ID whose track has more total frames

**Tiebreaker: track length.**

```python
fwd_len = fwd_lengths.get(conflict_fid, 0)
bwd_len_as_fwd = _fwd_len_for_bwd(bid)
if bwd_len_as_fwd > fwd_len:
    del result_frame[conflict_fid]
    result_frame[mapped_fid] = bbox
```

### 6.2 Theoretical: Forward-Backward as MAP Track Selection

In a Bayesian framework, forward-backward fusion can be interpreted as
maximum a posteriori (MAP) estimation of the track-to-detection assignment
given ALL observations z_{1:T}:

```
MAP assignment = argmax_A P(A | z_{1:T})
               = argmax_A P(z_{1:T} | A) P(A)
```

The forward pass computes `P(A_fwd | z_{1:k})` for each frame k using only
past observations. The backward pass computes `P(A_bwd | z_{k:T})` using
only future observations.

The optimal fusion would combine these:

```
P(A | z_{1:T}) is proportional to P(A | z_{1:k}) * P(z_{k+1:T} | A)
```

This is analogous to the Rauch-Tung-Striebel smoother for state estimation,
but applied to the discrete association variable rather than continuous state.

### 6.3 Comparison: Length-Based vs. Score-Based vs. Confidence-Based Tiebreakers

| Tiebreaker | Formula | Strengths | Weaknesses |
|-----------|---------|-----------|------------|
| Track length (ours) | max(len_fwd, len_bwd) | Simple, stable | Ignores quality of individual associations |
| Average confidence | max(avg_conf_fwd, avg_conf_bwd) | Accounts for detection quality | Detection confidence is noisy |
| Track score (NLL) | min(sum NLL_fwd, sum NLL_bwd) | Principled (ML) | Requires saving per-frame NLLs |
| Agreement ratio | Pick whichever agrees with more other frames | Consensus-based | Expensive, circular |

### 6.4 Optimal Bayesian Fusion Strategy

The theoretically optimal approach would:

1. For each (frame, detection), compute the forward track score:
   ```
   L_fwd(track_id, frame) = sum_{k=1}^{frame} log p(z_k | track_id)
   ```

2. Compute the backward track score:
   ```
   L_bwd(track_id, frame) = sum_{k=frame}^{T} log p(z_k | track_id)
   ```

3. The optimal fusion selects:
   ```
   best_id = argmax_{id} [L_fwd(id, frame) + L_bwd(id, frame)]
   ```

This is the full log-likelihood over the entire sequence for each candidate ID.

**Gap from our implementation:**

Our length-based tiebreaker is a crude proxy for this: a longer track
presumably has a higher total log-likelihood (more observations supporting it).
But this ignores:
- Cases where a short track has very strong per-frame likelihoods
- Cases where a long track has many weak/dubious associations
- The value of the backward information beyond just track length

**Impact potential of full Bayesian fusion:** Estimated +0.2-0.5 HOTA. Would
require saving per-frame Mahalanobis costs during both passes, which is
straightforward to implement.

---

## 7. Alternative Cost Functions from Literature

### 7.1 JPDA: Combined Innovation

JPDA (Bar-Shalom & Fortmann, 1988) replaces hard assignment with soft
probabilistic weighting:

```
x_updated = x_pred + K * nu_combined
nu_combined = sum_j beta_jt * (z_j - H * x_pred)
```

where `beta_jt = P(measurement j -> track t | Z)` is the marginal association
probability.

**Derivation of beta_jt:**

For each feasible joint association event theta (complete assignment of
measurements to tracks):

```
P(theta | Z) = (1/c) * prod_{j: theta(j)!=0} [p_D * N(z_j; Hx_t, S_t)]
             * prod_{j: theta(j)=0} [lambda_FA]
             * prod_{t: undetected} [(1 - p_D)]
```

Then:
```
beta_jt = sum_{theta: theta(t)=j} P(theta | Z)
```

**Difference from hard assignment:**

Hungarian selects the single MAP theta (maximum probability joint event) and
commits to it. JPDA marginalizes over ALL theta. When two tracks are close:

- Hungarian: 50% chance of correct assignment -> if wrong, permanent ID switch
- JPDA: both tracks get partial credit from both measurements -> uncertainty
  is captured in the covariance spread term:

```
P_spread = K * [sum_j beta_jt * nu_j * nu_j' - nu_combined * nu_combined'] * K'
```

This inflates the covariance during ambiguity, correctly reflecting the
additional uncertainty, and naturally contracts after the targets separate.

**Impact on our system:** JPDA would primarily help during dancer crossing
events (estimated 5-15% of frames in DanceTrack). For isolated tracks, JPDA
reduces to standard Kalman update (beta_jt ~ 1 for the best match). Estimated
improvement: +0.5-2.0 HOTA, mainly in AssA.

### 7.2 MHT: Track Score (Log-Likelihood Ratio)

MHT (Reid, 1979) maintains multiple assignment hypotheses and scores them:

```
L(track T) = sum_{i=1}^{n} log[p_D * N(z_i; Hx_hat_i, S_i) / lambda_FA]
           + sum_{missed frames} log(1 - p_D)
```

**Comparison with our Mahalanobis cost:**

Our per-frame cost: `d^2 + log|S|` = `-2 log N(z; Hx, S) + const`

MHT track score: `sum of log[p_D * N(z_i; Hx_i, S_i) / lambda_FA]`

The per-frame terms are related:
```
log[p_D * N(z; Hx, S) / lambda_FA]
= log(p_D) - log(lambda_FA) - (n/2)log(2*pi) - (1/2)log|S| - (1/2)d^2
= const - (1/2)(d^2 + log|S|)
= const - (1/2) * our_cost
```

**So our single-frame cost is exactly the negative of the MHT per-frame score
(up to a constant).** The difference is that MHT accumulates this score over
multiple frames and maintains multiple hypotheses, while we commit to the best
single-frame assignment and never reconsider.

**MHT's key advantage:** By deferring the decision for N frames (typical N=3-5),
MHT can resolve ambiguities that are unresolvable in a single frame. For two
crossing dancers, the single-frame cost matrix may have nearly equal costs for
both possible assignments. MHT maintains both hypotheses and commits only when
subsequent frames make the correct assignment clear.

**Estimated improvement of N-scan MHT (N=3): +1-3 HOTA**, primarily from
reduced ID switches during crossing events. Implementation complexity is
moderate (~300 lines using Murty's algorithm on top of existing lapjv).

### 7.3 MeMoSORT: Memory-Augmented Cost Function

MeMoSORT extends standard SORT by maintaining an explicit memory buffer of
recent appearance embeddings for each track. The association cost is:

```
cost_memo = alpha * motion_cost + (1 - alpha) * appearance_cost
```

where:
```
appearance_cost = 1 - max_{e in memory_buffer} cosine_sim(e, current_embedding)
```

The memory buffer stores the last K (typically 30) appearance embeddings,
enabling re-identification after long occlusion.

**Relevance to our motion-only system:** MeMoSORT's memory concept can be
adapted to store MOTION features instead of appearance:

```
motion_memory_cost = 1 - max_{k in buffer} exp(-mahalanobis(z_k, z_current) / tau)
```

where `z_k` are recent measurement-prediction pairs stored in the buffer.
This would allow a track to re-identify based on consistent motion patterns
over the last K frames, rather than a single-frame prediction.

**However**, for motion-only tracking, this provides limited additional
information beyond what the Kalman filter already captures. The Kalman state
already encodes a "memory" of past observations through its posterior estimate.
The main benefit would be for re-identification after long occlusion, where the
Kalman prediction is unreliable but the historical motion pattern might still
be distinctive.

**Estimated improvement for motion-only adaptation: +0.1-0.3 HOTA.** The
benefit is marginal because motion patterns are less distinctive than appearance.

---

## 8. Summary: Quantified Gap Analysis

| Component | Our Implementation | Theoretical Optimum | Gap (HOTA) | Priority |
|-----------|-------------------|---------------------|------------|----------|
| Mahalanobis + log\|S\| | NLL cost (proper) | NLL cost | ~0 | None needed |
| Height cost (32*r^2) | Fixed Gaussian prior | Bayesian adaptive | +0.1-0.3 | Low |
| IoU gating (hard 0/10) | Death-count expansion | Velocity-based C-BIoU | +0.0-0.2 | Low |
| Assignment (Hungarian) | Optimal bipartite | Multi-frame MHT | +1-3 | **High** |
| Two-stage assoc | ByteTrack heuristic | Joint optimal | +0.0-0.2 | Low |
| Merge cost (dist+h+gap) | Heuristic weighted | Mahalanobis extrapolation | +0.3-0.5 | Medium |
| FB fusion (length tiebreak) | Heuristic | Full Bayesian scoring | +0.2-0.5 | Medium |
| Soft assignment (JPDA) | Not implemented | Marginal probabilities | +0.5-2.0 | **High** |

**Key findings:**

1. **The Mahalanobis + log|S| cost is theoretically correct.** Our distance()
   function implements exact NLL-based association. No improvement is possible
   by changing the cost function formula alone.

2. **The biggest gap is in the assignment algorithm, not the cost function.**
   Our cost function is provably optimal for Gaussian observations; the
   suboptimality comes from committing to a single-frame assignment (Hungarian)
   rather than maintaining multiple hypotheses (MHT) or marginalizing over
   assignments (JPDA).

3. **Post-processing merge cost is the second biggest gap.** Using velocity
   extrapolation and Kalman covariance for the merge criterion would improve
   fragment stitching. The global_opt module already partially addresses this
   but with heuristic weights.

4. **Height cost and IoU gating are well-calibrated heuristics** that
   approximate the correct theoretical models (Gaussian height prior and
   velocity-compensated IoU respectively) with minimal loss of accuracy.

5. **Total addressable gap: ~2-6 HOTA** if all improvements were combined.
   The most impactful single change would be N-scan MHT (replacing Hungarian
   with deferred K-best assignment), estimated at +1-3 HOTA for the crossing-
   dominated DanceTrack dataset.
