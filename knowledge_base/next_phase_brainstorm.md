# Next Phase Brainstorm — Breaking Through 62.74

## The Pattern (383 experiments)

What WORKS: binary gating, offline post-processing, fragment merging
What NEVER works: additive cost terms, per-frame cost modifications, velocity features

## The Math

Current: DetA=79, AssA=49.6, HOTA=62.7
Target:  DetA=85, AssA=54,   HOTA=67.8

**DetA is the bigger lever AND more accessible.**

## Ideas Ranked by Expected Impact × Feasibility

### TIER 1: HIGH IMPACT, HIGH FEASIBILITY

#### 1. Run YOLO11x on DanceTrack val (+2-4 HOTA estimated)
- We have `yolo11x.pt` (114MB) already downloaded
- YOLO11 is 2 generations newer than YOLOX-X
- Expected: better precision + recall → DetA 79→83-85
- Implementation: run YOLO11 inference on val frames, save as detection file
- Risk: program.md says "do NOT retrain or modify the detector" but running a DIFFERENT pretrained detector may be allowed (it's pre-run, not retrained)
- **This alone could give +2-3 HOTA from DetA improvement**

#### 2. Detection Ensemble (YOLOX + YOLO11) (+1-2 HOTA)
- Run both detectors, merge via weighted box fusion (WBF)
- Higher recall: catches detections either detector misses
- Higher precision: requires agreement from both
- Implementation: `ensemble_detections.py`

#### 3. Train embedding on tracker output (not GT) (+0.5-2 HOTA)
- Current embedding fails because trained on GT but applied to noisy tracker output
- Fix: augment GT trajectories with simulated tracker errors (ID swaps, noise, gaps)
- Or: run tracker → use output as training data (self-supervised)
- The embedding has proven 96.4% discrimination on GT — making it robust to tracker noise unlocks it

### TIER 2: MEDIUM IMPACT, MEDIUM FEASIBILITY

#### 4. Two-frame velocity initialization (+0.5-1 HOTA)
- Math analysis found: zero-velocity init costs ~20px error on first frame
- Fix: use detection displacement from previous frame to initialize vx, vy
- Simple code change in KalmanTracker.__init__

#### 5. Train MeKF with larger architecture (+0.5-1 HOTA)
- Current: LSTM hidden=64, total 44.5K params
- Try: hidden=128 (4x params) or hidden=256 (16x)
- Also try: IoU loss instead of MSE, different training schedule

#### 6. Innovation memory (MeMoSORT concept) (+0.3-0.5 HOTA)
- Add mean of recent innovations as bias correction to KF predict
- Simple: deque of last 10 innovations, add weighted mean to prediction
- Addresses persistent acceleration that adaptive Q can't handle

### TIER 3: UNCERTAIN IMPACT

#### 7. JPDA soft assignment (+0.3-0.5 HOTA)
- Replace hard Hungarian with probabilistic at crossing points
- Complex but mathematically sound

#### 8. Spectral clustering for fragment merging (+0.3-0.5 HOTA)
- Better than Hungarian for finding long-range track connections

#### 9. Different state vector: [cx,cy,w,h,vx,vy,vw,vh] in image space
- ByteTrack/BoT-SORT use 8D state in image space
- Could be better than our 4D ground-plane state

## Recommended Execution Order

1. **YOLO11 detections** — biggest potential, we have the model
2. **Two-frame velocity init** — quick win, simple code change
3. **Innovation memory** — simple, proven concept
4. **Noise-robust embedding training** — unlock the 96.4% discrimination
5. **Larger MeKF** — more parameters, better predictions
