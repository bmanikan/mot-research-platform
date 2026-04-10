"""
Mo-IoU Cost Function for MeMoSORT.

Implements the Motion-Adaptive IoU cost from MeMoSORT (Wang et al., 2025):
  - High-conf stage: Mo-IoU = EIoU * HIoU^q with motion-adaptive p, q
  - Low-conf stage: standard IoU (no expansion, no height modulation)

MeMoSORT paper parameters (DanceTrack):
  M_slow=2, M_fast=1 (expansion factors)
  N_slow=0.5, N_fast=0.6 (height exponents)
  Theta_center=0.0406, Theta_height=0.0090 (velocity thresholds)
"""

from __future__ import annotations

import numpy as np

from core.cost import CostFunction
from .moiou import compute_moiou, get_adaptive_params


def _iou(bb1, bb2):
    """Standard IoU between two [x, y, w, h] bounding boxes."""
    x1 = max(bb1[0], bb2[0])
    y1 = max(bb1[1], bb2[1])
    x2 = min(bb1[0] + bb1[2], bb2[0] + bb2[2])
    y2 = min(bb1[1] + bb1[3], bb2[1] + bb2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = bb1[2] * bb1[3]
    area2 = bb2[2] * bb2[3]
    union = area1 + area2 - inter

    return inter / max(union, 1e-6)


class MoIoUCost(CostFunction):
    """Motion-Adaptive IoU cost for MeMoSORT.

    High-conf stage: cost = 1 - Mo-IoU(predicted_bb, det_bb)
    Low-conf stage:  cost = 1 - IoU(last_bb, det_bb) (standard IoU, no expansion)
    Tentative stage: cost = 1 - IoU(last_bb, det_bb) (same as low-conf)
    """

    def __init__(self,
                 M_slow: float = 2,
                 M_fast: float = 1,
                 N_slow: float = 0.5,
                 N_fast: float = 0.6,
                 theta_center: float = 0.0406,
                 theta_height: float = 0.0090):
        self.M_slow = M_slow
        self.M_fast = M_fast
        self.N_slow = N_slow
        self.N_fast = N_fast
        self.theta_center = theta_center
        self.theta_height = theta_height

    def compute(self, tracks, dets, track_indices, det_indices, stage="high") -> np.ndarray:
        """Compute cost matrix between tracks and detections.

        Args:
            tracks: list of Track objects
            dets: list of Detection objects
            track_indices: indices into tracks list
            det_indices: indices into dets list
            stage: "high" (Mo-IoU), "low" (standard IoU), "tentative" (standard IoU)

        Returns:
            cost_matrix: (len(det_indices), len(track_indices)) array
        """
        num_det = len(det_indices)
        num_trk = len(track_indices)
        cost_matrix = np.zeros((num_det, num_trk))

        for j in range(num_trk):
            trk_idx = track_indices[j]
            track = tracks[trk_idx]

            if stage == "high":
                # Use MeKF predicted bbox and Mo-IoU
                trk_bb = self._get_track_predicted_tlwh(track)

                # Get motion-adaptive parameters from track velocity
                p, q = self._get_adaptive_params(track)

                for i in range(num_det):
                    det_idx = det_indices[i]
                    det_bb = [dets[det_idx].bb_left, dets[det_idx].bb_top,
                              dets[det_idx].bb_width, dets[det_idx].bb_height]

                    if trk_bb is not None:
                        moiou = compute_moiou(trk_bb, det_bb, p, q)
                        cost_matrix[i, j] = 1.0 - moiou
                    else:
                        cost_matrix[i, j] = 1.0  # No prediction -> max cost
            else:
                # Low-conf or tentative: standard IoU with last known bbox
                trk_bb = self._get_track_last_bb(track)

                for i in range(num_det):
                    det_idx = det_indices[i]
                    det_bb = [dets[det_idx].bb_left, dets[det_idx].bb_top,
                              dets[det_idx].bb_width, dets[det_idx].bb_height]

                    if trk_bb is not None:
                        iou = _iou(trk_bb, det_bb)
                        cost_matrix[i, j] = 1.0 - iou
                    else:
                        cost_matrix[i, j] = 1.0

        return cost_matrix

    def _get_track_predicted_tlwh(self, track):
        """Get track's predicted bbox in [x, y, w, h] (top-left) format."""
        # Try the motion model's predicted bbox first
        pred_bb = track.motion.get_predicted_bb()
        if pred_bb is not None:
            return pred_bb

        # Fallback to last known bbox
        if hasattr(track, 'last_bb') and track.last_bb is not None:
            return track.last_bb

        return None

    def _get_track_last_bb(self, track):
        """Get track's last known bbox [x, y, w, h]."""
        if hasattr(track, 'last_bb') and track.last_bb is not None:
            return track.last_bb

        # Try predicted as fallback
        pred_bb = track.motion.get_predicted_bb()
        if pred_bb is not None:
            return pred_bb

        return None

    def _get_adaptive_params(self, track):
        """Get motion-adaptive p, q parameters for a track."""
        # Try to get velocity from the motion model
        if hasattr(track.motion, 'get_normalized_velocity'):
            c_dot, l_dot = track.motion.get_normalized_velocity()
            if c_dot is not None and l_dot is not None:
                return get_adaptive_params(
                    c_dot, l_dot,
                    theta_center=self.theta_center,
                    theta_height=self.theta_height,
                    M_slow=self.M_slow,
                    M_fast=self.M_fast,
                    N_slow=self.N_slow,
                    N_fast=self.N_fast,
                )

        # Default: slow parameters (larger expansion, catches more)
        return self.M_slow, self.N_slow
