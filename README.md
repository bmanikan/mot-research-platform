# UCMCTrack — Modular Multi-Object Tracking Research Platform

A clean, modular research platform for multi-object tracking (MOT) built on top of [UCMCTrack](https://github.com/corfyi/UCMCTrack). Every component — motion model, cost function, association strategy, lifecycle, CMC — is independently swappable via abstract interfaces.

**Best Result:** HOTA = 62.74 on DanceTrack val (motion-only, no appearance/ReID)

## Architecture

```
core/               Framework ABCs + thin orchestrator
algorithms/
  kalman/           Ground-plane Kalman tracker (default)
  memosort/         MeMoSORT-style image-space tracker (MeKF + Mo-IoU)
detection/          Detection loading + camera projection model
postprocess/        Offline pipeline (fragment merging, global opt, GSI smoothing)
evaluation/         TrackEval wrapper for HOTA/CLEAR/IDF1 metrics
tools/              Training, detection generation, calibration utilities
```

### Plug-and-Play Components

| Component | Interface (ABC) | Implementations |
|-----------|----------------|-----------------|
| Motion Model | `core.motion.MotionModel` | `KalmanMotion`, `KalmanWithMeKFAux`, `MeKFMotion` |
| Cost Function | `core.cost.CostFunction` | `MahalanobisCBIoU`, `MoIoUCost` |
| Association | `core.association.AssociationStrategy` | `TwoStageAssociation`, `MeMoSORTAssociation` |
| Lifecycle | `core.lifecycle.TrackLifecycle` | `DefaultLifecycle` |
| Assignment | `core.assignment.AssignmentSolver` | `LapjvSolver` |
| CMC | `core.cmc.CMCProvider` | `GroundPlaneCMC`, `NullCMC` |

To add a new algorithm, implement the ABC and register it in `core/config.py:build_tracker()`.

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Data Setup

```
det_results/dancetrack_yolox_x/   # Pre-computed YOLOX detections
cam_para/DanceTrack/              # Camera calibration files
dataset/dancetrack/val/           # DanceTrack val set (for evaluation)
weights/mekf_weights.pth          # Trained MeKF model
```

### Run Tracking

```bash
# Single sequence
python run.py track --seq dancetrack0004 --preset dancetrack_default --hp

# With forward-backward fusion (offline, higher accuracy)
python run.py track --seq dancetrack0004 --preset dancetrack_default --hp --backward-fusion

# MeMoSORT-style tracker
python run.py track --seq dancetrack0004 --preset memosort_dancetrack
```

### Evaluate

```bash
python run.py evaluate --dataset DanceTrack
```

### Available Presets

| Preset | Motion | Cost | HOTA |
|--------|--------|------|------|
| `dancetrack_default` | Kalman + MeKF aux | Mahalanobis + C-BIoU | **62.74** |
| `memosort_dancetrack` | Pure MeKF | Mo-IoU | experimental |

### Custom Configuration

```python
from core import TrackerConfig, build_tracker

config = TrackerConfig(
    motion_model="kalman+mekf_aux",
    cost_function="mahalanobis_cbiou",
    a1=34.0, a2=20.0,
    wx=5.0, wy=10.0,
    fps=20.0, max_age=10,
    high_score=0.6,
)
tracker = build_tracker(config, detector)
```

## Tools

```bash
# Train MeKF model
python run.py train-mekf -- --epochs 300 --lr 1e-4

# Generate YOLO11x detections
python run.py generate-dets
```

## Key Innovations

- **MeKF Auxiliary Predictor**: LSTM-based learned Kalman filter provides predicted bounding boxes for coasted tracks, improving C-BIoU gating during occlusions
- **Adaptive Process Noise**: Kalman filter Q matrix scales with normalized innovation squared (NIS), handling sudden motion changes
- **Forward-Backward Fusion**: Offline bidirectional tracking with IoU-based ID mapping and track-length voting
- **Post-Processing Pipeline**: Composable stages — fragment merging (Hungarian), global trajectory optimization, Gaussian smoothing (GSI)

## Results (DanceTrack val)

| Metric | Score |
|--------|-------|
| HOTA | 62.74 |
| DetA | 79.0 |
| AssA | 49.6 |
| IDF1 | 66.07 |
| MOTA | 89.75 |

## References

- [UCMCTrack](https://github.com/corfyi/UCMCTrack) — Yi et al., "UCMCTrack: Multi-Object Tracking with Uniform Camera Motion Compensation"
- [MeMoSORT](https://github.com/JackWoo0831/MeMoSORT) — Wang et al., "Bridging the Gap Between Motion Estimation and Multi-Object Tracking"
- [DanceTrack](https://dancetrack.github.io/) — Sun et al., "DanceTrack: Multi-Object Tracking in Uniform Appearance and Diverse Motion"

## License

This project builds on UCMCTrack (MIT License). See [LICENSE](LICENSE) for details.
