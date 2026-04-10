"""
UCMCTrack — thin orchestrator.

The Tracker accepts all components via constructor and delegates:
  - association: predict + match + update tracks
  - lifecycle: cleanup dead tracks + update status indices
"""

from __future__ import annotations


class UCMCTrack:
    """Modular multi-object tracker.

    Exposes .trackers, .confirmed_idx, .coasted_idx, .tentative_idx
    for association and fusion compatibility.
    """

    def __init__(self, association, lifecycle, detector=None):
        self.trackers = []
        self.confirmed_idx = []
        self.coasted_idx = []
        self.tentative_idx = []
        self.detidx_remain = []

        self.detector = detector
        self.association = association
        self.lifecycle = lifecycle

    def update(self, dets, frame_id):
        """Run one frame of tracking."""
        self.association.associate(self, dets, frame_id)
        self.lifecycle.cleanup(self.trackers)
        self.lifecycle.update_status(self, dets)
