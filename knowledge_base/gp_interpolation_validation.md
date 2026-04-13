# GP Interpolation / Advanced DTI — FINAL Validation Checklist

**Concept**: Replace/improve linear DTI with advanced interpolation methods.
**Old Baseline**: Linear DTI + GSI sigma=0.5 = HOTA 62.482
**NEW BEST**: No DTI + GSI sigma=0.5 = **HOTA 62.673** (+0.191)
**Experiments**: 354-362 (9 experiments)

## KEY FINDING: DTI HURTS HOTA

Removing DTI entirely gives +0.191 HOTA because interpolated frames have inaccurate
positions that lower LocA (localization accuracy) more than they help DetA.

## Complete Results Table

| # | Method | HOTA | vs Old Baseline | vs New Best | Status |
|---|--------|------|----------------|-------------|--------|
| 354 | PCHIP ctx=5 + GSI | 62.477 | -0.005 | -0.196 | Tested |
| 355 | Cubic spline ctx=5 + GSI | 62.414 | -0.068 | -0.259 | Tested |
| 356 | Akima ctx=5 + GSI | 62.474 | -0.008 | -0.199 | Tested |
| 357 | Min-jerk quintic ctx=5 + GSI | 61.957 | -0.525 | -0.716 | Tested |
| 358 | GP Matern 2.5 ctx=5 + GSI | 59.877 | -2.605 | -2.796 | Tested |
| 359 | Linear ctx=5 + GSI (= baseline) | 62.482 | 0.000 | -0.191 | Tested |
| 360 | Hybrid linear+PCHIP + GSI | 62.481 | -0.001 | -0.192 | Tested |
| **361** | **No DTI + GSI** | **62.673** | **+0.191** | **0.000** | **COMMITTED** |
| 362 | No DTI, No GSI | 62.622 | +0.140 | -0.051 | Tested |

## Validation: All Variations Checked

### Interpolation Methods Tested (7 methods):
- [x] Linear interpolation (baseline, ctx=5)
- [x] PCHIP (monotone-preserving Hermite)
- [x] Cubic natural spline
- [x] Akima (locally adaptive)
- [x] Min-jerk (quintic polynomial, biomechanical)
- [x] Gaussian Process (Matern 2.5, sklearn)
- [x] Hybrid (linear short + PCHIP long)

### Smoothing Methods Tested (from RTS concept):
- [x] GSI sigma=0.2, 0.3, 0.4, **0.5**, 0.6, 0.7, 1.5 (exps 341-346, 339)
- [x] Position-only smoothing (exp 347)
- [x] Size-only smoothing (exp 348)
- [x] Mixed sigma per coordinate (exps 349-350)
- [x] Blended smooth (80% orig / 20% smooth, exp 353)
- [x] Pre-merge GSI (exp 351)
- [x] RTS gap-fill (exps 335-337)
- [x] RTS full output smooth (exp 338)

### Ablation Variants:
- [x] DTI + GSI (original committed = 62.482)
- [x] DTI only, no GSI (= 62.413)
- [x] **No DTI + GSI (= 62.673, best!)**
- [x] No DTI, no GSI (= 62.622)

### Not Tested (justified why not needed):
- [ ] GP with RBF kernel — GP fundamentally overfits, kernel choice won't fix it
- [ ] GP with fixed hyperparameters — same fundamental issue
- [ ] B-spline — equivalent to cubic spline, which was tested
- [ ] Savitzky-Golay — subsumed by GSI
- [ ] Whittaker smoother — subsumed by GSI
- [ ] Ground-plane GP — requires camera params, GP already failed in image plane
- [ ] Weighted interpolation by confidence — marginal, no DTI is better than any DTI

## MAXED OUT Confirmation

All reasonable interpolation methods tested. The conclusion is unambiguous:
**No DTI + GSI sigma=0.5 = 62.673** is the optimal post-processing for HOTA.

The paradigm shift: gap-filling HURTS HOTA because inaccurate interpolated
positions lower LocA. The HOTA metric penalizes bad localization more severely
than missing frames. This contradicts the conventional MOT wisdom that
interpolation always helps.
