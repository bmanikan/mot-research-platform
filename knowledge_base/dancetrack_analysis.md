# DanceTrack Validation Dataset -- Comprehensive Analysis

**Dataset**: DanceTrack validation split  
**Path**: `dataset/dancetrack/val/`  
**GT Format**: `frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility`  
**Generated**: 2026-04-07

---

## 1. Dataset Statistics

### Overview

| Metric | Value |
|--------|-------|
| Sequences | 25 |
| Total frames | 25,508 |
| Total tracks | 273 |
| Total detections | 225,148 |
| Avg detections/frame | 8.8 |
| Avg tracks/sequence | 10.9 |

### Per-Sequence Breakdown

| Sequence | Frames | Tracks | Detections |
|----------|--------|--------|------------|
| dancetrack0004 | 1,203 | 4 | 4,586 |
| dancetrack0005 | 1,203 | 4 | 4,739 |
| dancetrack0007 | 1,203 | 8 | 9,471 |
| dancetrack0010 | 1,203 | 6 | 7,029 |
| dancetrack0014 | 1,203 | 12 | 12,655 |
| dancetrack0018 | 503 | 8 | 2,935 |
| dancetrack0019 | 2,402 | 7 | 16,504 |
| dancetrack0025 | 803 | 9 | 7,079 |
| dancetrack0026 | 302 | 19 | 3,993 |
| dancetrack0030 | 1,263 | 6 | 7,572 |
| dancetrack0034 | 923 | 14 | 11,142 |
| dancetrack0035 | 703 | 8 | 5,263 |
| dancetrack0041 | 1,003 | 22 | 16,738 |
| dancetrack0043 | 183 | 14 | 1,675 |
| dancetrack0047 | 1,203 | 8 | 9,410 |
| dancetrack0058 | 1,601 | 7 | 11,050 |
| dancetrack0063 | 1,000 | 8 | 7,614 |
| dancetrack0065 | 702 | 5 | 3,505 |
| dancetrack0073 | 703 | 14 | 8,470 |
| dancetrack0077 | 1,203 | 9 | 10,827 |
| dancetrack0079 | 1,202 | 18 | 14,523 |
| dancetrack0081 | 984 | 20 | 18,809 |
| dancetrack0090 | 1,004 | 14 | 13,142 |
| dancetrack0094 | 603 | 25 | 11,749 |
| dancetrack0097 | 1,203 | 4 | 4,668 |

### Track Length Distribution

| Statistic | Value |
|-----------|-------|
| Min | 32 frames |
| Max | 2,402 frames |
| Mean | 880.9 frames |
| Median | 923.0 frames |
| Std | 418.8 frames |

**Histogram:**

| Range | Count | Percentage |
|-------|-------|------------|
| [25, 50) | 2 | 0.7% |
| [50, 100) | 2 | 0.7% |
| [100, 200) | 11 | 4.0% |
| [200, 500) | 24 | 8.8% |
| [500, 1000) | 127 | 46.5% |
| [1000, 2000) | 100 | 36.6% |
| [2000, 5000) | 7 | 2.6% |

**Key finding**: 83.1% of tracks span 500+ frames. Tracks are generally long-lived, meaning most dancers persist through the full sequence. Short tracks (under 200 frames) are rare (5.4%), likely entering/leaving the scene.

### Objects Per Frame

| Statistic | Value |
|-----------|-------|
| Min | 1 |
| Max | 23 |
| Mean | 8.8 |
| Median | 8.0 |
| Std | 4.4 |

Peak density: 4-9 objects/frame covers ~71% of frames. Sequences like dancetrack0094 (25 tracks) can have 20+ objects in a single frame.

---

## 2. Motion Analysis

### Velocity (pixels/frame)

| Statistic | Value |
|-----------|-------|
| Mean speed | 6.06 px/frame |
| Median speed | 3.91 px/frame |
| Std | 6.93 px/frame |
| Max | 418.0 px/frame |
| 95th percentile | 18.82 px/frame |
| 99th percentile | 32.27 px/frame |

**Speed Distribution:**

| Range (px/frame) | Count | Percentage |
|-------------------|-------|------------|
| [0, 1) | 21,968 | 9.8% |
| [1, 2) | 37,938 | 16.9% |
| [2, 5) | 71,625 | 31.9% |
| [5, 10) | 52,989 | 23.6% |
| [10, 20) | 30,611 | 13.6% |
| [20, 50) | 9,319 | 4.1% |
| [50, 100) | 408 | 0.2% |

**Key finding**: The distribution is heavy-tailed. While most motion is 1-10 px/frame, ~18% of observations exceed 10 px/frame. The 95th percentile (18.8 px) vs median (3.9 px) shows a 5x ratio, meaning velocity is highly variable. A constant-velocity Kalman filter will regularly under/overpredict.

### Acceleration (pixels/frame^2)

| Statistic | Value |
|-----------|-------|
| Mean | 5.83 |
| Median | 3.64 |
| Std | 7.14 |
| Max | 833.67 |
| 95th percentile | 18.17 |

**Key finding**: Mean acceleration is nearly equal to mean velocity (5.83 vs 6.06), indicating motion is strongly non-linear. Dancers frequently change speed and direction within a few frames.

### Direction Change Frequency

| Statistic | Value |
|-----------|-------|
| Mean rate (>90 deg changes) | 21.5% |
| Median rate | 21.6% |
| Max rate | 41.8% |
| Std | 5.7% |

**Key finding**: On average, ~1 in 5 consecutive frame-pairs involves a >90-degree direction reversal. This is devastating for linear motion models (Kalman filters with constant velocity assumption). Some tracks change direction ~42% of the time.

### Per-Sequence Motion Summary (sorted by speed)

| Sequence | Mean Speed | Max Speed | Std Speed | Mean Accel | Dir Change % |
|----------|-----------|-----------|-----------|------------|-------------|
| dancetrack0065 | 12.73 | 78.8 | 10.31 | 10.76 | 15.0% |
| dancetrack0005 | 10.34 | 139.0 | 11.58 | 10.02 | 19.7% |
| dancetrack0004 | 9.69 | 137.9 | 9.66 | 9.68 | 21.2% |
| dancetrack0035 | 9.50 | 88.0 | 9.06 | 10.13 | 25.8% |
| dancetrack0026 | 9.08 | 418.0 | 11.93 | 7.70 | 13.3% |
| dancetrack0077 | 3.77 | 74.2 | 5.40 | 4.05 | 30.3% |
| dancetrack0081 | 3.70 | 64.8 | 4.94 | 3.71 | 23.1% |

Note: Slow sequences (dancetrack0077, dancetrack0081) still have high direction-change rates, meaning unpredictable motion is pervasive regardless of speed.

---

## 3. Spatial Analysis

### Inter-Object Distances

**Closest pair per frame (minimum pairwise distance):**

| Statistic | Value |
|-----------|-------|
| Mean | 74.4 px |
| Median | 55.6 px |
| Min | 0.0 px |
| 10th percentile | 19.0 px |
| 25th percentile | 32.2 px |

**Key finding**: In 25% of frames, the two closest objects are within 32 pixels of each other. Given that the mean object height is 299 px, this means objects are frequently overlapping (32 px = ~0.1x height). This is the core association challenge.

### Track Crossing Frequency

Crossing = center distance less than average bounding box dimension of the pair.

| Sequence | Crossings | Cross Rate | Mean Min Dist | Tracks |
|----------|-----------|------------|---------------|--------|
| dancetrack0097 | 4,911 | 72.3% | 147.5 px | 4 |
| dancetrack0004 | 4,555 | 68.9% | 132.5 px | 4 |
| dancetrack0005 | 4,382 | 62.6% | 163.6 px | 4 |
| dancetrack0018 | 4,403 | 60.9% | 132.0 px | 8 |
| dancetrack0043 | 3,811 | 55.4% | 35.1 px | 14 |
| dancetrack0081 | 26,603 | 15.6% | 23.4 px | 20 |
| dancetrack0094 | 18,777 | 17.1% | 31.5 px | 25 |

**Key finding**: Small-track-count sequences (4 tracks) paradoxically have the highest crossing rates (60-72%), because with fewer dancers, pairs spend more time in close proximity. Large-group sequences have lower rates but still thousands of crossing events.

### Occlusion and Track Gaps

| Statistic | Value |
|-----------|-------|
| Total track gaps | 1,370 |
| Total gap frames | 15,326 |
| Tracks with gaps | 209 / 273 (76.6%) |
| Mean gap length | 11.2 frames |
| Median gap length | 4.0 frames |
| Max gap length | 246 frames |

**Gap Length Distribution:**

| Range | Count | Percentage |
|-------|-------|------------|
| [1, 2) | 159 | 11.6% |
| [2, 5) | 540 | 39.4% |
| [5, 10) | 327 | 23.9% |
| [10, 20) | 158 | 11.5% |
| [20, 50) | 127 | 9.3% |
| [50, 100) | 44 | 3.2% |
| [100, 500) | 15 | 1.1% |

**Key finding**: 76.6% of tracks have at least one gap (temporary disappearance). Most gaps are short (2-5 frames, 39.4%), but significant gaps of 10+ frames occur 25.1% of the time. A tracker must handle re-identification after occlusion. Each fragmented track has an average of 6.6 gaps, meaning dancers regularly disappear behind others.

---

## 4. Height / Size Analysis

### Height Distribution

| Statistic | Value |
|-----------|-------|
| Mean | 299.0 px |
| Median | 265.0 px |
| Std | 140.2 px |
| Min | 30.0 px |
| Max | 1,088.0 px |
| 25th pctl | 193.0 px |
| 75th pctl | 378.0 px |

### Width Distribution

| Statistic | Value |
|-----------|-------|
| Mean | 161.5 px |
| Median | 144.0 px |
| Std | 90.4 px |

### Width-to-Height Ratio

| Statistic | Value |
|-----------|-------|
| Mean | 0.593 |
| Median | 0.493 |
| Std | 0.423 |

Median W/H of 0.49 is typical for standing/walking humans. The large std (0.42) indicates significant pose variation (sitting, bending, outstretched arms during dancing).

### Within-Track Height Variation

| CV Range | Count | Percentage |
|----------|-------|------------|
| [0.02, 0.05) | 2 | 0.7% |
| [0.05, 0.10) | 46 | 16.8% |
| [0.10, 0.20) | 117 | 42.9% |
| [0.20, 0.50) | 108 | 39.6% |

**Key finding**: Mean CV = 0.190, meaning a dancer's height typically varies by ~19% over their track. This is high -- a person with mean height 300px will vary between 240-360px. This is due to dance moves (crouching, jumping, bending). Height-based gating must be loose.

### Between-Track Height Similarity

| Metric | Value |
|--------|-------|
| Mean relative height difference | 14.3% |
| Median relative height difference | 10.5% |
| Pairs with < 5% height difference | 27.8% |
| Pairs with < 10% height difference | 47.8% |
| Pairs with < 20% height difference | 75.4% |

**Key finding**: Nearly half of track pairs (47.8%) have less than 10% height difference. Combined with 19% within-track CV, height is nearly useless for distinguishing dancers. This is a fundamental challenge: dancers are the same approximate size, and size changes within tracks are comparable to differences between tracks.

---

## 5. Association Difficulty Analysis

### Hard Frames (closest pair < 1x average height)

**Every single sequence has 95%+ hard frames.** In 21 of 25 sequences, 100% of multi-object frames qualify as "hard."

| Sequence | Hard% | Mean Min Norm Dist | P10 Min Norm Dist |
|----------|-------|-------------------|-------------------|
| 21 sequences | 100.0% | 0.09--0.34 | 0.03--0.19 |
| dancetrack0019 | 99.5% | 0.27 | 0.06 |
| dancetrack0004 | 99.2% | 0.34 | 0.10 |
| dancetrack0065 | 97.4% | 0.41 | 0.18 |
| dancetrack0077 | 95.4% | 0.37 | 0.17 |

The mean minimum normalized distance (distance / avg height) ranges from 0.09 to 0.41, meaning the closest pair of dancers is typically separated by only 10-40% of a body height. The 10th percentile drops to 0.03-0.19, meaning in the densest 10% of frames, dancers are essentially overlapping.

Hardest sequences by normalized proximity:
- dancetrack0043: mean 0.09, P10 = 0.04
- dancetrack0014: mean 0.13, P10 = 0.06
- dancetrack0034: mean 0.13, P10 = 0.06
- dancetrack0073: mean 0.13, P10 = 0.08
- dancetrack0081: mean 0.14, P10 = 0.03

### Track Fragmentation

| Statistic | Value |
|-----------|-------|
| Total tracks | 273 |
| Tracks with gaps | 209 (76.6%) |
| Total gaps | 1,370 |
| Mean gaps per fragmented track | 6.6 |

### ID Switch Risk Zones (pairs within 0.5x avg height)

Every sequence has ID switch risk in nearly every frame. Notable:

| Sequence | Risky Frames | Risky Pairs | Tracks |
|----------|-------------|-------------|--------|
| dancetrack0041 | 1,003 (100%) | 17,600 | 22 |
| dancetrack0081 | 982 (99.8%) | 15,931 | 20 |
| dancetrack0014 | 1,203 (100%) | 14,408 | 12 |
| dancetrack0073 | 703 (100%) | 12,419 | 14 |
| dancetrack0090 | 1,004 (100%) | 11,885 | 14 |
| dancetrack0094 | 603 (100%) | 11,145 | 25 |

---

## 6. Per-Sequence Difficulty Ranking

Composite score based on normalized: track count, crossing rate, mean speed, speed variance, direction change rate, hard frame percentage.

| Rank | Sequence | Score | Tracks | Cross% | Speed | Dir Chg% | Hard% |
|------|----------|-------|--------|--------|-------|----------|-------|
| 1 | dancetrack0005 | 0.649 | 4 | 62.6% | 10.34 | 19.7% | 100% |
| 2 | dancetrack0035 | 0.607 | 8 | 39.7% | 9.50 | 25.8% | 100% |
| 3 | dancetrack0004 | 0.602 | 4 | 68.9% | 9.69 | 21.2% | 99.2% |
| 4 | dancetrack0097 | 0.598 | 4 | 72.3% | 8.10 | 22.1% | 100% |
| 5 | dancetrack0026 | 0.582 | 19 | 25.9% | 9.08 | 13.3% | 100% |
| 6 | dancetrack0018 | 0.573 | 8 | 60.9% | 6.77 | 23.4% | 100% |
| 7 | dancetrack0043 | 0.559 | 14 | 55.4% | 6.62 | 19.4% | 100% |
| 8 | dancetrack0073 | 0.533 | 14 | 44.0% | 8.33 | 19.0% | 100% |
| 9 | dancetrack0034 | 0.511 | 14 | 26.1% | 8.11 | 17.1% | 100% |
| 10 | dancetrack0010 | 0.509 | 6 | 42.8% | 7.75 | 22.9% | 100% |
| ... | | | | | | | |
| 23 | dancetrack0025 | 0.309 | 9 | 20.9% | 4.25 | 20.6% | 100% |
| 24 | dancetrack0047 | 0.307 | 8 | 38.1% | 4.24 | 15.4% | 100% |
| 25 | dancetrack0077 | 0.266 | 9 | 23.9% | 3.77 | 30.3% | 95.4% |

### Hardest 5 Sequences
1. **dancetrack0005** (0.649) -- High crossing rate, fast motion, frequent crossings despite only 4 tracks
2. **dancetrack0035** (0.607) -- High speed + frequent direction changes (25.8%)
3. **dancetrack0004** (0.602) -- 68.9% crossing rate with fast motion
4. **dancetrack0097** (0.598) -- Highest crossing rate (72.3%) in the dataset
5. **dancetrack0026** (0.582) -- 19 tracks with very fast, erratic motion

### Easiest 5 Sequences
1. **dancetrack0077** (0.266) -- Slowest motion (3.77 px/f) but highest direction change rate (30.3%)
2. **dancetrack0047** (0.307) -- Low speed, low direction changes
3. **dancetrack0025** (0.309) -- Moderate in all metrics
4. **dancetrack0019** (0.348) -- Long sequence (2402 frames) with moderate difficulty
5. **dancetrack0030** (0.372) -- Moderate crossing rate, low speed

---

## 7. Fundamental Challenges for Motion-Only Tracking

### Challenge 1: Non-Linear Motion
- Mean acceleration magnitude (5.83) is comparable to mean velocity (6.06)
- 21.5% of frame transitions involve >90-degree direction reversals
- A constant-velocity Kalman filter will produce poor predictions ~20% of the time
- **Implication**: Need adaptive process noise, or higher-order motion models (constant acceleration, IMM), or learned motion prediction

### Challenge 2: Extreme Proximity
- 100% of frames (in most sequences) have at least one pair of dancers within 1 body-height
- In the densest 10% of frames, closest dancers are within 3-19% of body height (essentially overlapping)
- **Implication**: Position-based association alone is insufficient. Even with perfect motion prediction, the gating region will contain multiple candidates

### Challenge 3: Height/Size Cannot Discriminate
- 47.8% of track pairs differ by less than 10% in height
- Within-track height varies by 19% (CV), comparable to between-track differences (14.3%)
- **Implication**: Height-based gating adds minimal discriminative power. Cannot reliably say "this detection matches this track because the height is similar"

### Challenge 4: Frequent Occlusions
- 76.6% of tracks have gaps (temporary disappearances)
- Average of 6.6 gaps per fragmented track
- 25% of gaps last 10+ frames
- **Implication**: Must maintain track memory and re-identification capability. Lost tracks should not be killed quickly

### Challenge 5: Dense Group Dynamics
- Sequences with 14-25 tracks create combinatorial association challenges
- dancetrack0081 has 20 tracks with mean minimum normalized distance of 0.14
- dancetrack0094 has 25 tracks with 11,145 risky ID-switch pairs
- **Implication**: Quadratic pairwise comparisons become critical. Need efficient but accurate association methods

### Summary Table of Key Numbers

| Metric | Value | Impact |
|--------|-------|--------|
| Mean speed | 6.06 px/f | Moderate displacement |
| Speed 95th percentile | 18.82 px/f | Occasional large jumps |
| Direction change rate | 21.5% | 1 in 5 frames unpredictable |
| Mean min distance | 74.4 px | Dancers very close |
| Mean min normalized distance | 0.09-0.41 | Within 1 body height always |
| Height between-track difference | 14.3% | Hard to discriminate |
| Height within-track variation | 19.0% CV | Larger than between-track |
| Track gap rate | 76.6% | Most tracks disappear temporarily |
| Mean gaps per track | 6.6 | Frequent re-ID needed |

**Bottom line**: DanceTrack is extremely challenging for motion-only tracking because (a) motion is non-linear and unpredictable, (b) dancers are frequently within overlap distance, (c) size/shape features cannot distinguish individuals, and (d) frequent occlusions require robust re-identification. The dataset fundamentally tests whether a tracker can handle ambiguous, tightly-coupled multi-object dynamics without appearance features.
