"""
TrackerConfig dataclass, build_tracker() factory, and PRESETS dict.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrackerConfig:
    """Configuration for the modular tracker."""

    motion_model: str = "kalman+mekf_aux"
    cost_function: str = "mahalanobis_cbiou"
    ocm_weight: float = 0.0
    hmiou: bool = False
    traj_weight: float = 0.0
    assignment: str = "lapjv"
    association_strategy: str = "two_stage"
    lifecycle: str = "default"
    cmc: str = "none"
    detection_provider: str = "ucmc"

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
    "mot17_default": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=5.0, wy=5.0,
        fps=30.0, max_age=30,
        high_score=0.6, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot17_mekf": TrackerConfig(
        motion_model="kalman+mekf_aux",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=5.0, wy=5.0,
        fps=30.0, max_age=30,
        high_score=0.6, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot17_nocmc": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=5.0, wy=5.0,
        fps=30.0, max_age=30,
        high_score=0.6, conf_thresh=0.1,
        cmc="none",
        dataset="MOT17",
    ),
    "mot17_tight": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=34.0, a2=20.0,
        wx=5.0, wy=5.0,
        fps=30.0, max_age=30,
        high_score=0.6, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot17_v2": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=5.0, a2=5.0,
        wx=5.0, wy=5.0,
        fps=30.0, max_age=60,
        high_score=0.5, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot17_v3": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=15.0, a2=10.0,
        wx=3.0, wy=3.0,
        fps=30.0, max_age=45,
        high_score=0.55, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot17_v4": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=10.0, wy=10.0,
        fps=30.0, max_age=30,
        high_score=0.6, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT17",
    ),
    "mot20_default": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=5.0, wy=5.0,
        fps=25.0, max_age=60,
        high_score=0.4, conf_thresh=0.1,
        cmc="none",
        dataset="MOT20",
    ),
    "mot20_cmc": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=10.0, a2=10.0,
        wx=5.0, wy=5.0,
        fps=25.0, max_age=60,
        high_score=0.4, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT20",
    ),
    "mot20_tuned": TrackerConfig(
        motion_model="kalman",
        cost_function="mahalanobis_cbiou",
        a1=20.0, a2=15.0,
        wx=5.0, wy=5.0,
        fps=25.0, max_age=90,
        high_score=0.5, conf_thresh=0.1,
        cmc="ground_plane",
        dataset="MOT20",
    ),
}


def build_tracker(config: TrackerConfig, detector=None):
    """Resolve config strings to component instances, return a ready Tracker."""
    from algorithms.kalman.motion import KalmanMotionFactory, KalmanWithMeKFAuxFactory
    from algorithms.kalman.cost import MahalanobisCBIoU
    from algorithms.kalman.association import TwoStageAssociation
    from algorithms.kalman.lifecycle import DefaultLifecycle
    from algorithms.kalman.cmc import GroundPlaneCMC
    from core.assignment import LapjvSolver
    from core.cmc import NullCMC
    from core.tracker import UCMCTrack

    # 1. Motion model factory
    if config.motion_model == "kalman+mekf_aux":
        motion_factory = KalmanWithMeKFAuxFactory()
    elif config.motion_model == "kalman":
        motion_factory = KalmanMotionFactory()
    elif config.motion_model == "mekf_pure":
        from algorithms.memosort.motion import MeKFMotionFactory
        motion_factory = MeKFMotionFactory()
    else:
        raise ValueError(f"Unknown motion_model: {config.motion_model}")

    # 2. Cost function
    if config.cost_function == "mahalanobis_cbiou":
        cost_fn = MahalanobisCBIoU(ocm_weight=config.ocm_weight, hmiou=config.hmiou,
                                    traj_weight=config.traj_weight)
    elif config.cost_function == "moiou":
        from algorithms.memosort.cost import MoIoUCost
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
        cmc_provider = None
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
        from algorithms.memosort.association import MeMoSORTAssociation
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
            cmc_provider=None,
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
