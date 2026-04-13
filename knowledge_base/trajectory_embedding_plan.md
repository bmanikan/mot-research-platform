# Trajectory Embedding Experiment Plan

**Goal**: +7-8 HOTA via motion-only identity features extracted from bbox trajectory sequences.
**Constraint**: No ReID, no appearance, no image pixels. Only bbox coordinate sequences.
**Current best**: HOTA=62.74, baseline for all experiments.

---

## Experiment Series A: Trajectory Encoder Architecture

### A1. 1D-CNN Trajectory Encoder
- Input: (N=30, 4) delta sequences [dcx, dcy, dw, dh]
- Architecture: Conv1d(4,64,k=3) → Conv1d(64,128,k=3) → Conv1d(128,128,k=3) → AdaptiveAvgPool → FC(128)
- Output: 128-dim L2-normalized embedding
- Training: InfoNCE contrastive loss on DanceTrack train GT
- **Expected**: Baseline trajectory encoder, fast to train

### A2. Transformer Trajectory Encoder
- Input: (N=30, 4) delta sequences
- Architecture: Linear(4,128) → PositionalEncoding → 4-layer TransformerEncoder(d=128, nhead=4) → CLS token → FC(128)
- Output: 128-dim embedding
- Training: Same contrastive loss
- **Expected**: Better at capturing long-range temporal patterns

### A3. LSTM Trajectory Encoder
- Input: (N=30, 4) sequences
- Architecture: LSTM(4, 128, num_layers=2, bidirectional=True) → last hidden → FC(128)
- Output: 128-dim embedding
- Training: Same contrastive loss
- **Expected**: Good at sequential patterns, bidirectional sees future too

### A4. Hybrid CNN-Transformer
- Input: (N=30, 4)
- Architecture: Conv1d for local patterns → Transformer for global patterns → 128-dim
- **Expected**: Best of both worlds

---

## Experiment Series B: Training Strategy

### B1. Basic Contrastive (InfoNCE)
- Positive: two windows from SAME track (random time segments, gap ≥ 10 frames)
- Negative: windows from DIFFERENT tracks in same sequence
- Temperature τ = 0.07
- Batch size: 256

### B2. Hard Negative Mining
- Same as B1 but negatives are from tracks that are CLOSE in space (crossing pairs)
- Forces the model to distinguish spatially overlapping trajectories
- **Expected**: Critical — easy negatives don't teach discrimination at crossings

### B3. Triplet Loss
- Anchor: trajectory of track A
- Positive: different segment of track A
- Negative: spatially close segment of different track B
- Margin = 0.3

### B4. Multi-Scale Training
- Train with windows of different lengths: N = 10, 20, 30, 50
- At inference, use whatever history is available
- **Expected**: Handles tracks of varying maturity

---

## Experiment Series C: Integration Strategy

### C1. Post-Hoc Swap Correction
- Run standard tracker → get track output
- Compute trajectory embeddings for all tracks
- For each pair of tracks that were close at some frame:
  - Compare embeddings BEFORE and AFTER the proximity event
  - If embeddings suggest IDs swapped, correct it
- **Expected**: Safest integration, doesn't affect online tracking

### C2. Embedding as Additional Cost (Online)
- Each confirmed track maintains a running trajectory embedding
- Cost = α * Mahalanobis + β * embedding_distance
- embedding_distance = 1 - cos_sim(track_emb, estimated_det_emb)
- **Challenge**: detection doesn't have a trajectory yet
- **Solution**: for each candidate match, compute "what would the track's embedding be if we add this detection?" and compare with the track's current embedding
- **Expected**: Strongest integration but hardest to implement

### C3. Embedding-Gated Association
- Compute standard cost matrix (Mahalanobis + height + C-BIoU)
- For ambiguous matches (cost difference < margin), use embedding similarity as tiebreaker
- Only activates during crossings, preserves behavior elsewhere
- **Expected**: Targeted improvement where it matters most

### C4. Two-Pass with Embedding Refinement
- Pass 1: standard tracker (our current best)
- Compute trajectory embeddings for all output tracks
- Pass 2: re-run tracker with embedding cost added
- Pass 2 tracks inherit embeddings from Pass 1 for better identity discrimination
- **Expected**: Clean separation, Pass 1 gives trajectory context for Pass 2

---

## Experiment Series D: Feature Engineering

### D1. Raw Deltas [dcx, dcy, dw, dh]
- Frame-to-frame differences
- Most direct signal

### D2. Normalized Deltas [dcx/w, dcy/h, dw/w, dh/h]
- Scale-invariant
- **Expected**: Better generalization across different-sized dancers

### D3. Multi-Feature Input [dcx, dcy, dw, dh, speed, direction, accel]
- Add derived features: speed magnitude, direction angle, acceleration
- 7-dim input instead of 4-dim
- **Expected**: Richer signal per frame

### D4. Relative Features (Pairwise)
- For each pair of tracks, compute RELATIVE trajectory: [dx_AB, dy_AB, dh_AB]
- Spatial relationship between dancers is identity-discriminative
- During choreography, dancer A stays left of dancer B
- **Expected**: Captures group structure

---

## Execution Order (priority-ranked)

| # | Experiment | What | Why First |
|---|-----------|------|-----------|
| 1 | A1+B1+D2+C1 | CNN encoder, basic contrastive, normalized deltas, post-hoc swap | Fastest to implement, validates core idea |
| 2 | A1+B2+D2+C1 | Add hard negative mining | Critical for crossing discrimination |
| 3 | A2+B2+D2+C1 | Transformer encoder | Better temporal modeling |
| 4 | Best_encoder+C3 | Embedding-gated association | Online integration |
| 5 | Best_encoder+C2 | Full embedding cost | Maximum potential |
| 6 | Best+D3 | Multi-feature input | More signal per frame |
| 7 | Best+D4 | Relative features | Group dynamics |
| 8 | Best+C4 | Two-pass refinement | Clean integration |
| 9 | Ensemble of top 3 | Average embeddings from multiple encoders | Robustness |
| 10 | Best+B4 | Multi-scale training | Handle short tracks |

---

## Success Criteria

| Metric | Target | Meaning |
|--------|--------|---------|
| Embedding recall@1 | > 80% | Given a trajectory segment, correct track is nearest neighbor |
| HOTA improvement | > +3.0 | From 62.7 to 65.7+ |
| Stretch goal | > +7.0 | From 62.7 to 69.7+ |
| AssA improvement | > +5.0 | Association quality is where embedding helps |
| Runtime | < 2x current | Must be practical |
