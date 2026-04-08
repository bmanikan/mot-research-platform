"""
TrackerConfig dataclass, build_tracker() factory, and PRESETS dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrackerConfig:
    """Configuration for the modular tracker."""

    # Component selections (resolved to classes by build_tracker)
    motion_model: str = "kalman+mekf_aux"
    cost_function: str = "mahalanobis_cbiou"
    assignment: str = "lapjv"
    association_strategy: str = "two_stage"
    lifecycle: str = "default"
    cmc: str = "ground_plane"     # "ground_plane", "none"
    detection_provider: str = "ucmc"

    # Parameters
    a1: float = 34.0
    a2: float = 20.0
    wx: float = 5.0
    wy: float = 10.0
    vmax: float = 0.5
    fps: float = 20.0
    max_age: int = 10
    high_score: float = 0.6
    conf_thresh: float = 0.3
    dataset: str = "DanceTrack"


# ---------------------------------------------------------------------------
# PRESETS — named configurations for common setups
# ---------------------------------------------------------------------------

PRESETS = {
    "dancetrack_default": TrackerConfig(
        motion_model="kalman+mekf_aux",
        cost_function="mahalanobis_cbiou",
        a1=34.0, a2=20.0,
        wx=5.0, wy=10.0,
        fps=20.0, max_age=10,
        high_score=0.6, conf_thresh=0.3,
        dataset="DanceTrack",
    ),
    "memosort_dancetrack": TrackerConfig(
        motion_model="mekf_pure",
        cost_function="moiou",
        association_strategy="memosort",
        cmc="none",
        detection_provider="image_space",
        a1=0.85, a2=0.85,
        high_score=0.6,
        conf_thresh=0.1,
        fps=20.0,
        max_age=30,
        dataset="DanceTrack",
    ),
}


# ---------------------------------------------------------------------------
# build_tracker() factory
# ---------------------------------------------------------------------------

def build_tracker(config: TrackerConfig, detector=None):
    """Resolve config strings to component instances, return a ready Tracker.

    Args:
        config: TrackerConfig with component selections and parameters
        detector: a loaded Detector instance (needed for CMC and detection)

    Returns:
        A Tracker instance ready for .update(dets, frame_id)
    """
    from .motion import KalmanMotionFactory, KalmanWithMeKFAuxFactory
    from .cost import MahalanobisCBIoU
    from .assignment import LapjvSolver
    from .association import TwoStageAssociation
    from .lifecycle import DefaultLifecycle
    from .cmc_provider import GroundPlaneCMC, NullCMC
    from .ucmc import UCMCTrack

    # 1. Motion model factory
    if config.motion_model == "kalman+mekf_aux":
        motion_factory = KalmanWithMeKFAuxFactory()
    elif config.motion_model == "kalman":
        motion_factory = KalmanMotionFactory()
    elif config.motion_model == "mekf_pure":
        from .memosort_motion import MeKFMotionFactory
        motion_factory = MeKFMotionFactory()
    else:
        raise ValueError(f"Unknown motion_model: {config.motion_model}")

    # 2. Cost function
    if config.cost_function == "mahalanobis_cbiou":
        cost_fn = MahalanobisCBIoU()
    elif config.cost_function == "moiou":
        from .memosort_cost import MoIoUCost
        cost_fn = MoIoUCost()
    else:
        raise ValueError(f"Unknown cost_function: {config.cost_function}")

    # 3. Assignment solver
    if config.assignment == "lapjv":
        solver = LapjvSolver()
    else:
        raise ValueError(f"Unknown assignment: {config.assignment}")

    # 4. CMC provider
    if config.cmc == "ground_plane" and detector is not None:
        cmc_provider = GroundPlaneCMC(detector)
    elif config.cmc == "none" or detector is None:
        cmc_provider = None  # No CMC — same as use_cmc=False
    else:
        raise ValueError(f"Unknown cmc: {config.cmc}")

    # 5. Lifecycle
    if config.lifecycle == "default":
        lifecycle = DefaultLifecycle(max_age=int(config.max_age))
    else:
        raise ValueError(f"Unknown lifecycle: {config.lifecycle}")

    # 6. Association strategy
    dt = 1.0 / config.fps
    if config.association_strategy == "two_stage":
        association = TwoStageAssociation(
            cost_fn=cost_fn,
            solver=solver,
            motion_factory=motion_factory,
            high_score=config.high_score,
            a1=config.a1,
            a2=config.a2,
            wx=config.wx,
            wy=config.wy,
            vmax=config.vmax,
            dt=dt,
            cmc_provider=cmc_provider,
        )
    elif config.association_strategy == "memosort":
        from .memosort_association import MeMoSORTAssociation
        association = MeMoSORTAssociation(
            cost_fn=cost_fn,
            solver=solver,
            motion_factory=motion_factory,
            high_score=config.high_score,
            a1=config.a1,
            a2=config.a2,
            wx=config.wx,
            wy=config.wy,
            vmax=config.vmax,
            dt=dt,
            cmc_provider=None,  # No CMC for MeMoSORT
        )
    else:
        raise ValueError(f"Unknown association_strategy: {config.association_strategy}")

    # 7. Build tracker
    tracker = UCMCTrack(
        association=association,
        lifecycle=lifecycle,
        detector=detector,
    )

    return tracker
