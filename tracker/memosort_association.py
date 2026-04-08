"""
MeMoSORT Association Strategy.

Extends TwoStageAssociation to handle MeKFMotion-specific updates:
  - Updates use image-space bbox (via update_with_det) instead of ground-plane
  - Unmatched tracks get coast() called to keep MeKF prediction as posterior
  - No CMC compensation
"""

from __future__ import annotations

import numpy as np

from .kalman import TrackStatus
from .track import Track
from .memosort_motion import MeKFMotion


class MeMoSORTAssociation:
    """MeMoSORT two-stage association with image-space MeKF updates.

    Stage 1: High-conf detections (conf > high_score) matched with Mo-IoU
    Stage 2: Low-conf detections matched with standard IoU
    Then: tentative association + new track initialization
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
        # CMC is unused but kept for interface compatibility
        self.cmc_provider = cmc_provider

    def associate(self, tracker, dets, frame_id) -> None:
        self._data_association(tracker, dets, frame_id)
        self._associate_tentative(tracker, dets)
        self._initial_tentative(tracker, dets)

    def _data_association(self, tracker, dets, frame_id):
        """High-conf + low-conf two-stage association."""

        # Separate detections by confidence
        detidx_high = []
        detidx_low = []
        for i in range(len(dets)):
            if dets[i].conf >= self.high_score:
                detidx_high.append(i)
            else:
                detidx_low.append(i)

        # Predict new locations for all tracks
        for track in tracker.trackers:
            track.predict()
            # No CMC for MeMoSORT

        trackidx_remain = []
        tracker.detidx_remain = []

        # --- Stage 1: High-conf detections with confirmed+coasted tracks ---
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
                track = tracker.trackers[trk_idx]

                # Update MeKF with image-space detection
                if isinstance(track.motion, MeKFMotion):
                    track.motion.update_with_det(dets[det_idx])
                else:
                    track.update(dets[det_idx].y, dets[det_idx].R)

                track.death_count = 0
                track.detidx = det_idx
                track.status = TrackStatus.Confirmed
                dets[det_idx].track_id = track.id
        else:
            tracker.detidx_remain = detidx_high
            trackidx_remain = trackidx

        # --- Stage 2: Low-conf detections with remaining tracks ---
        num_det = len(detidx_low)
        num_trk = len(trackidx_remain)

        if num_det * num_trk > 0:
            cost_matrix = self.cost_fn.compute(
                tracker.trackers, dets, trackidx_remain, detidx_low, stage="low")

            matched_indices, unmatched_a, unmatched_b = self.solver.solve(
                cost_matrix, self.a2)

            for i in unmatched_b:
                trk_idx = trackidx_remain[i]
                track = tracker.trackers[trk_idx]
                track.status = TrackStatus.Coasted
                track.detidx = -1
                # Coast MeKF: keep prediction as posterior
                if isinstance(track.motion, MeKFMotion):
                    track.motion.coast()

            for i, j in matched_indices:
                det_idx = detidx_low[i]
                trk_idx = trackidx_remain[j]
                track = tracker.trackers[trk_idx]

                if isinstance(track.motion, MeKFMotion):
                    track.motion.update_with_det(dets[det_idx])
                else:
                    track.update(dets[det_idx].y, dets[det_idx].R)

                track.death_count = 0
                track.detidx = det_idx
                track.status = TrackStatus.Confirmed
                dets[det_idx].track_id = track.id
        else:
            # All remaining tracks from stage 1 that weren't matched -> coast
            for trk_idx in trackidx_remain:
                track = tracker.trackers[trk_idx]
                track.status = TrackStatus.Coasted
                track.detidx = -1
                if isinstance(track.motion, MeKFMotion):
                    track.motion.coast()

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
            track = tracker.trackers[trk_idx]

            if isinstance(track.motion, MeKFMotion):
                track.motion.update_with_det(dets[det_idx])
            else:
                track.update(dets[det_idx].y, dets[det_idx].R)

            track.death_count = 0
            track.birth_count += 1
            track.detidx = det_idx
            dets[det_idx].track_id = track.id
            if track.birth_count >= 2:
                track.birth_count = 0
                track.status = TrackStatus.Confirmed

        for i in unmatched_b:
            trk_idx = tracker.tentative_idx[i]
            track = tracker.trackers[trk_idx]
            track.detidx = -1
            # Coast unmatched tentative tracks too
            if isinstance(track.motion, MeKFMotion):
                track.motion.coast()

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
