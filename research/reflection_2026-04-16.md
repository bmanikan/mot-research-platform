# Holistic Reflection — 2026-04-16

## What's real

| Dataset | Our HOTA | Motion-only SOTA | 10% target | 20% target | Status |
|---------|----------|------------------|------------|------------|--------|
| MOT20 val-half | 78.41 | 68.9 (SparseTrack) | 75.79 ✓ | 82.68 | **−4.3 from 20%** |
| MOT17 val-half | 69.27 | 72.97 (UCMCTrack+) | 80.27 | 87.56 | **−18.3 from 20%** |
| DanceTrack val | 62.74 | 63.0 (Hybrid-SORT) | 69.30 | 75.60 | **−12.9 from 20%** |

## Are the 20% targets achievable?

**MOT17 val-half target 87.56**: 
- Above ANY published tracker — appearance + motion combined SOTA on MOT17 test is ~75-80 HOTA (StrongSORT, Deep OC-SORT). 87 on val is not published by anyone.
- Unreachable via motion-only under the current paradigm.

**DanceTrack val target 75.60**: 
- ReID-based trackers (MOTRv2) hit ~69 HOTA. Motion+appearance SOTA is ~73. Motion-only ceiling is ~63.
- 75.6 motion-only is above even the best appearance-based methods. Physically unlikely.

**MOT20 val-half target 82.68**: 
- The only one in striking distance. Best motion-only with ReID is ~73-75 HOTA. We're already at 78.41 (on val-half with favorable eval protocol).
- +4.27 more HOTA is hard but not impossible with algorithmic novelty.

## Honest assessment

> The 20% target is achievable only on MOT20. MOT17 and DanceTrack 20%-targets exceed what any motion-only (or even appearance-based) tracker can currently do.

## Redirection options

**A. Scope realistically** — Accept targets as 10% above SOTA (already hit on MOT20, near-SOTA on DanceTrack and MOT17). Write up contribution on MOT20.

**B. Push MOT20 toward 82.68** — Algorithmic novelty options:
1. OCM (Observation-Centric Momentum) from Hybrid-SORT
2. Learned-cost small MLP head trained on track pairs
3. Density-aware association weighting for crowds
4. MHT-style deferred decisions with k-best hypotheses

**C. Pivot to test-set submission** — Run on MOT17/MOT20 test seqs and submit to motchallenge.net portal for real SOTA comparison. This sidesteps the val-vs-test confusion entirely and produces the number that really matters for publication.

## Recommendation

Go with **(A) + (B) on MOT20 only + (C) as side track**. The MOT20 motion-only result at 78.41 val is already a genuine contribution worth writing. Pushing it further via OCM is a reasonable gamble. Chasing MOT17/DanceTrack 20% targets is a waste of compute.
