# Breakthrough Proposal: Trajectory Embedding for Motion-Only Re-ID

## The Fundamental Problem

Every motion-only tracker converges at ~62 HOTA on DanceTrack because they all solve the same problem the same way: **predict where a track will be, then match nearby detections.** This fails at crossings because:

- Position at frame t: 0.18 bits of identity info during crossings
- Height: 0.07 bits (useless)
- Total per-frame: ~0.25 bits
- Needed to distinguish 8.8 tracks: 3.14 bits

**Per-frame features are fundamentally insufficient.** No amount of better prediction or cost tuning can overcome a 12x information deficit.

## The Key Insight: TEMPORAL PATTERNS ARE IDENTITY

While a single frame carries 0.25 bits, a SEQUENCE of 30 frames carries much more:

- Each dancer has a unique trajectory SHAPE (not just position)
- Velocity profile over time is identity-discriminative
- Acceleration patterns, turning frequency, spatial range are unique
- These are **not frame-level features** — they're **sequence-level features**

**Analogy**: A fingerprint is useless at 1-pixel resolution. But at 100-pixel resolution, it's unique. Similarly, a 1-frame position is ambiguous, but a 30-frame trajectory is distinctive.

## The Proposal: Trajectory Contrastive Embedding

Train a small neural network that maps a bbox trajectory (N frames of [cx,cy,w,h]) to an embedding vector, such that:
- Same-person trajectories → similar embeddings
- Different-person trajectories → dissimilar embeddings

**This is motion-only ReID.** It uses the same information (bbox sequences) that our KF uses, but extracts IDENTITY features instead of PREDICTION features.

### Architecture

```
Input: (N, 4) bbox deltas [dcx, dcy, dw, dh] over last N frames
    ↓
1D-CNN or Transformer encoder (temporal feature extraction)
    ↓
128-dim embedding vector (L2-normalized)
    ↓
Cosine distance for matching: d = 1 - cos(emb_track, emb_det_trajectory)
```

### Training

**Data**: DanceTrack train GT trajectories (40 sequences, 419 tracks, 349K observations)

**Positive pairs**: Two windows from the SAME track (different time segments)
**Negative pairs**: Two windows from DIFFERENT tracks in the SAME sequence

**Loss**: InfoNCE / NT-Xent (contrastive loss from SimCLR):
```
L = -log(exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ))
```

**Augmentation**:
- Temporal jitter (shift window by ±2 frames)
- Speed augmentation (subsample/interpolate trajectory)
- Noise injection on coordinates
- Random crop of trajectory length

### Integration with UCMCTrack

In the cost function:
```python
cost = α * mahalanobis_cost + β * (1 - cos_sim(track_embedding, det_trajectory_embedding))
```

For a detection to have a trajectory embedding, we need the last N frames of whichever track it WOULD belong to. But we don't know that yet (chicken-and-egg). Solution:

**Option A: Post-hoc correction**
- Run standard tracker first
- For each track, compute trajectory embedding every K frames
- Compare with neighboring tracks' embeddings
- If two tracks swapped IDs at a crossing, their embeddings will mismatch
- Fix the swap in post-processing

**Option B: Two-pass tracking**
- First pass: standard tracker (our current best)
- Compute trajectory embeddings for all tracks
- Second pass: re-run association using embeddings as additional cost
- Tracks with established embeddings get better matching at crossings

**Option C: Online embedding with sliding window**
- Each track maintains a running trajectory embedding (updated each frame)
- New detections don't have trajectories — but the TRACK does
- Cost = Mahalanobis + penalty for "this detection would change the track's embedding too much"
- Essentially: "does this detection continue this track's motion pattern?"

### Why This Could Give +7-8 HOTA

ReID (appearance features) gives +5-10 HOTA on DanceTrack. Why?
- It provides ~2-4 bits of identity info per frame (from 2048-dim embeddings)
- This dwarfs position's 0.25 bits

A trajectory embedding from 30 frames of bbox data could provide:
- 30 frames × 4 dims = 120 data points per trajectory
- With a good encoder, extractable info >> single-frame info
- Estimated: 1-3 bits of identity info (between position's 0.25 and ReID's 2-4)
- This could translate to +3-8 HOTA improvement

### Why This Is Different from Everything We've Tried

| Previous Approach | What It Does | Why It Failed |
|---|---|---|
| Better KF prediction | Predicts WHERE track will be | Prediction at crossings still ambiguous |
| MeKF + LSTM memory | Better prediction using history | Still predicts position, not identity |
| Height/size features | Uses per-frame shape | Within-track variation > between-track |
| Mo-IoU | Adaptive IoU gating | Still position-based, not identity |
| **Trajectory embedding** | **Extracts WHO from trajectory shape** | **Identity, not location** |

The paradigm shift: from "where will this track be?" to "whose trajectory does this detection continue?"

### Allowed by Program Rules?

From program.md:
> "learned motion models ARE allowed — e.g., trajectory prediction networks (transformers/MLPs trained on bounding box sequences)"
> "The key distinction: you may learn from coordinate/bbox sequences but NOT from image pixels"

A trajectory embedding network takes bbox coordinate sequences as input → **ALLOWED**.

### Estimated Implementation Effort

| Component | Effort | Lines |
|---|---|---|
| Trajectory encoder (1D-CNN or Transformer) | 100 lines | |
| Contrastive training pipeline | 150 lines | |
| Integration as cost term | 50 lines | |
| Post-hoc swap correction | 100 lines | |
| **Total** | **~400 lines** | 2-3 days |

### Risk Assessment

- **High confidence**: The trajectory embedding will be discriminative (30 frames of motion is rich data)
- **Medium confidence**: It will translate to HOTA improvement (integration matters)
- **Low confidence**: It will give +7-8 HOTA (might be +3-5 realistically)
- **Key risk**: Embedding quality depends on training data diversity and contrastive loss design
