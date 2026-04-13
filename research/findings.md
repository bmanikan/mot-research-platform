# Findings — Cross-Domain Tracking Improvement

## Current Understanding

The UCMCTrack research platform currently achieves **HOTA=62.74** on DanceTrack val (motion-only, no ReID) with an extensively tuned Kalman + MeKF-aux + C-BIoU + Mahalanobis + post-processing pipeline. Prior research (334 experiments) exhausted DanceTrack-specific parameter tuning; the bottleneck is the fundamental lack of appearance cues for identical-looking dancers.

**Key transfer question**: does the same algorithm work on MOT17/MOT20 where motion is more linear and appearance/scene structure matter differently? Neither dataset currently has presets or baselines in this codebase — they must be established before any improvement can be meaningful.

## Patterns and Insights

### Baselines (2026-04-13)

| Dataset | HOTA | AssA | IDF1 | MOTA |
|---------|------|------|------|------|
| DanceTrack val | 62.74 | 49.6 | 66.07 | 89.75 |
| MOT17 ablation val | 71.486 | 71.36 | 82.379 | 82.794 |
| MOT20 train | 74.105 | 68.132 | 83.156 | 93.109 |

**Observations:**
- DanceTrack AssA (49.6) is far lower than MOT17/20 AssA (71.4, 68.1) — confirms the well-known identity-association difficulty of DanceTrack
- MOT20 AssA (68.1) is lower than MOT17 (71.4) despite higher HOTA — crowd density causes more identity switches
- MOT17 ablation baseline with pure Kalman + CMC actually beats the DanceTrack HOTA ceiling by ~9 points, showing motion-only + ground-plane Mahalanobis is a strong pedestrian tracker

### User's "50% increment" request
Physically impossible (would exceed HOTA=100). Interpreted as "halve gap to 100":
- DanceTrack 62.74 → 81.37
- MOT17 71.486 → 85.74
- MOT20 74.105 → 87.05

These are SOTA-beating targets. Any monotone improvement across all three is publishable.

## Lessons and Constraints (from prior DanceTrack research)

- Height and size features saturate at low discriminative power on dance (47.8% pairs within 10%)
- Velocity-direction cues unreliable on dance (21.5% direction reversals)
- EMA alpha=0.3, h_cost w=32, a1=34, a2=20 are DanceTrack-optimal and may NOT transfer
- Adaptive Q with NIS>3.5, max 8× scale is motion-dependent — MOT17/20 may need different thresholds
- Hard IoU gate at 0.01 > soft IoU (DanceTrack); unknown for MOT17/20
- Track filter <25 frames, DTI, global_opt, iterative merge × 3 are all proven on DanceTrack

## Open Questions

1. How far are default DanceTrack params from competitive on MOT17/MOT20?
2. Does MeKF aux (trained on DanceTrack nonlinear motion) help or hurt linear pedestrian motion?
3. What's the role of camera motion compensation across datasets?
4. Can one set of parameters (or one adaptive rule) be competitive on all three?

## Key References

(to be populated from literature survey)
