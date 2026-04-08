"""
UCMCTrack — thin orchestrator.

The Tracker accepts all components via constructor and delegates:
  - association: predict + match + update tracks
  - lifecycle: cleanup dead tracks + update status indices

This is the refactored version. The legacy monolithic version is preserved
in ucmc_legacy.py for reference and regression testing.

For backward compatibility, UCMCTrack can be constructed either:
  1. New way: UCMCTrack(association=..., lifecycle=..., detector=...)
  2. Legacy way: UCMCTrack(a1, a2, wx, wy, ...) — builds components internally
"""

from __future__ import annotations


class UCMCTrack(object):
    """Modular multi-object tracker.

    Exposes .trackers, .confirmed_idx, .coasted_idx, .tentative_idx
    for backward_fusion compatibility.
    """

    def __init__(self, a1=None, a2=None, wx=None, wy=None, vmax=None,
                 max_age=None, fps=None, dataset=None, high_score=None,
                 use_cmc=None, detector=None,
                 # New modular interface
                 association=None, lifecycle=None):

        self.trackers = []
        self.confirmed_idx = []
        self.coasted_idx = []
        self.tentative_idx = []
        self.detidx_remain = []

        self.detector = detector

        if association is not None:
            # New modular construction
            self.association = association
            self.lifecycle = lifecycle
        else:
            # Legacy construction — build components from scalar args
            self._build_from_legacy_args(
                a1, a2, wx, wy, vmax, max_age, fps, dataset,
                high_score, use_cmc, detector)

    def _build_from_legacy_args(self, a1, a2, wx, wy, vmax, max_age, fps,
                                 dataset, high_score, use_cmc, detector):
        """Build modular components from legacy scalar arguments."""
        from .config import TrackerConfig, build_tracker

        config = TrackerConfig(
            a1=a1,
            a2=a2,
            wx=wx,
            wy=wy,
            vmax=vmax,
            max_age=int(max_age),
            fps=fps,
            dataset=dataset,
            high_score=high_score,
            cmc="ground_plane" if use_cmc else "none",
        )

        # Build a temporary tracker to steal its components
        tmp = build_tracker(config, detector)
        self.association = tmp.association
        self.lifecycle = tmp.lifecycle

    def update(self, dets, frame_id):
        """Run one frame of tracking.

        Args:
            dets: list of Detection objects
            frame_id: current frame ID
        """
        self.association.associate(self, dets, frame_id)
        self.lifecycle.cleanup(self.trackers)
        self.lifecycle.update_status(self, dets)
