"""
AssociationStrategy ABC and concrete implementations.

TwoStageAssociation extracts data_association + associate_tentative +
initial_tentative from ucmc_legacy.py. This is the largest module — it
contains the core tracking logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from .kalman import TrackStatus
from .track import Track
from .motion import KalmanWithMeKFAux


class AssociationStrategy(ABC):
    """Abstract base class for association strategies."""

    @abstractmethod
    def associate(self, tracker, dets, frame_id) -> None:
        """Run the full association pipeline: predict, match, update tracks.

        Args:
            tracker: the Tracker orchestrator (has .trackers, .confirmed_idx, etc.)
            dets: list of Detection objects for this frame
            frame_id: current frame ID
        """
        ...


class TwoStageAssociation(AssociationStrategy):
    """Two-stage association: high-conf -> confirmed+coasted, low-conf -> remaining.

    Then tentative association with remaining high-conf detections.
    Finally, initialize new tentative tracks from unmatched detections.

    This is an exact extraction of the logic from ucmc_legacy.py.
    """

    def __init__(self, cost_fn, solver, motion_factory,
                 high_score, a1, a2, wx, wy, vmax, dt,
                 cmc_provider=None):
        self.cost_fn = cost_fn
        self.solver = solver
        self.motion_factory = motion_factory
        self.high_score = high_score
        self.a1 = a1
        self.a2 = a2
        self.wx = wx
        self.wy = wy
        self.vmax = vmax
        self.dt = dt
        self.cmc_provider = cmc_provider

    def associate(self, tracker, dets, frame_id) -> None:
        self._data_association(tracker, dets, frame_id)
        self._associate_tentative(tracker, dets)
        self._initial_tentative(tracker, dets)

    def _data_association(self, tracker, dets, frame_id):
        """High-conf + low-conf two-stage association with confirmed+coasted tracks."""

        # Separate detections into high score and low score
        detidx_high = []
        detidx_low = []
        for i in range(len(dets)):
            if dets[i].conf >= self.high_score:
                detidx_high.append(i)
            else:
                detidx_low.append(i)

        # Predict new locations of tracks
        for track in tracker.trackers:
            track.predict()
            if self.cmc_provider is not None:
                self.cmc_provider.compensate(track, frame_id)
            # MeKF predict is handled inside KalmanWithMeKFAux.predict()

        trackidx_remain = []
        tracker.detidx_remain = []

        # Associate high score detections with tracks
        trackidx = tracker.confirmed_idx + tracker.coasted_idx
        num_det = len(detidx_high)
        num_trk = len(trackidx)

        for trk in tracker.trackers:
            trk.detidx = -1

        if num_det * num_trk > 0:
            cost_matrix = self.cost_fn.compute(
                tracker.trackers, dets, trackidx, detidx_high, stage="high")

            matched_indices, unmatched_a, unmatched_b = self.solver.solve(
                cost_matrix, self.a1)

            for i in unmatched_a:
                tracker.detidx_remain.append(detidx_high[i])
            for i in unmatched_b:
                trackidx_remain.append(trackidx[i])

            for i, j in matched_indices:
                det_idx = detidx_high[i]
                trk_idx = trackidx[j]
                tracker.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
                # Update attached MeKF with image bbox
                if isinstance(tracker.trackers[trk_idx].motion, KalmanWithMeKFAux):
                    tracker.trackers[trk_idx].motion.update_mekf(dets[det_idx])
                tracker.trackers[trk_idx].death_count = 0
                tracker.trackers[trk_idx].detidx = det_idx
                tracker.trackers[trk_idx].status = TrackStatus.Confirmed
                dets[det_idx].track_id = tracker.trackers[trk_idx].id
        else:
            tracker.detidx_remain = detidx_high
            trackidx_remain = trackidx

        # Associate low score detections with remaining tracks
        num_det = len(detidx_low)
        num_trk = len(trackidx_remain)
        if num_det * num_trk > 0:
            cost_matrix = self.cost_fn.compute(
                tracker.trackers, dets, trackidx_remain, detidx_low, stage="low")

            matched_indices, unmatched_a, unmatched_b = self.solver.solve(
                cost_matrix, self.a2)

            for i in unmatched_b:
                trk_idx = trackidx_remain[i]
                tracker.trackers[trk_idx].status = TrackStatus.Coasted
                tracker.trackers[trk_idx].detidx = -1

            for i, j in matched_indices:
                det_idx = detidx_low[i]
                trk_idx = trackidx_remain[j]
                tracker.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
                tracker.trackers[trk_idx].death_count = 0
                tracker.trackers[trk_idx].detidx = det_idx
                tracker.trackers[trk_idx].status = TrackStatus.Confirmed
                dets[det_idx].track_id = tracker.trackers[trk_idx].id

    def _associate_tentative(self, tracker, dets):
        """Associate remaining high-conf detections with tentative tracks."""
        num_det = len(tracker.detidx_remain)
        num_trk = len(tracker.tentative_idx)

        cost_matrix = self.cost_fn.compute(
            tracker.trackers, dets, tracker.tentative_idx,
            tracker.detidx_remain, stage="tentative")

        matched_indices, unmatched_a, unmatched_b = self.solver.solve(
            cost_matrix, self.a1)

        for i, j in matched_indices:
            det_idx = tracker.detidx_remain[i]
            trk_idx = tracker.tentative_idx[j]
            tracker.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
            tracker.trackers[trk_idx].death_count = 0
            tracker.trackers[trk_idx].birth_count += 1
            tracker.trackers[trk_idx].detidx = det_idx
            dets[det_idx].track_id = tracker.trackers[trk_idx].id
            if tracker.trackers[trk_idx].birth_count >= 2:
                tracker.trackers[trk_idx].birth_count = 0
                tracker.trackers[trk_idx].status = TrackStatus.Confirmed

        for i in unmatched_b:
            trk_idx = tracker.tentative_idx[i]
            tracker.trackers[trk_idx].detidx = -1

        unmatched_detidx = []
        for i in unmatched_a:
            unmatched_detidx.append(tracker.detidx_remain[i])
        tracker.detidx_remain = unmatched_detidx

    def _initial_tentative(self, tracker, dets):
        """Initialize new tentative tracks from unmatched detections."""
        for i in tracker.detidx_remain:
            motion = self.motion_factory.create(
                dets[i], self.wx, self.wy, self.vmax, self.dt)
            trk = Track(motion, dets[i].bb_width, dets[i].bb_height)
            trk.status = TrackStatus.Tentative
            trk.detidx = i
            trk.last_bb = [dets[i].bb_left, dets[i].bb_top,
                           dets[i].bb_width, dets[i].bb_height]
            tracker.trackers.append(trk)
        tracker.detidx_remain = []
