# Findings — Cross-Domain Tracking Improvement

## Current Understanding

The UCMCTrack research platform currently achieves **HOTA=62.74** on DanceTrack val (motion-only, no ReID) with an extensively tuned Kalman + MeKF-aux + C-BIoU + Mahalanobis + post-processing pipeline. Prior research (334 experiments) exhausted DanceTrack-specific parameter tuning; the bottleneck is the fundamental lack of appearance cues for identical-looking dancers.

**Key transfer question**: does the same algorithm work on MOT17/MOT20 where motion is more linear and appearance/scene structure matter differently? Neither dataset currently has presets or baselines in this codebase — they must be established before any improvement can be meaningful.

## Patterns and Insights

(to be populated after baselines)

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
