"""
CostFunction ABC and concrete implementations.

MahalanobisCBIoU extracts the cost computation logic from ucmc_legacy.py
lines 93-133, including MeKF predicted bbox for coasted tracks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class CostFunction(ABC):
    """Abstract base class for cost matrix computation."""

    @abstractmethod
    def compute(self, tracks, dets, track_indices, det_indices, stage="high") -> np.ndarray:
        """Compute cost matrix between tracks and detections.

        Args:
            tracks: list of Track objects
            dets: list of Detection objects
            track_indices: indices into tracks list
            det_indices: indices into dets list
            stage: "high", "low", or "tentative" — controls gating behavior

        Returns:
            cost_matrix: (len(det_indices), len(track_indices)) array
        """
        ...


class MahalanobisCBIoU(CostFunction):
    """Mahalanobis distance + height penalty + C-BIoU gating.

    This is the exact cost from ucmc_legacy.py, preserving all logic:
    - base_cost = Mahalanobis distance
    - h_cost = 32 * (h_ratio)^2
    - iou_penalty = 10.0 if C-BIoU < 0.01 (with MeKF predicted bbox for coasted tracks)
    - Low-conf stage uses smaller C-BIoU buffer (0.03 vs 0.05)
    - Tentative stage has no IoU gating
    """

    def compute(self, tracks, dets, track_indices, det_indices, stage="high") -> np.ndarray:
        num_det = len(det_indices)
        num_trk = len(track_indices)
        cost_matrix = np.zeros((num_det, num_trk))

        for i in range(num_det):
            det_idx = det_indices[i]
            for j in range(num_trk):
                trk_idx = track_indices[j]
                track = tracks[trk_idx]

                # Base cost: Mahalanobis distance
                base_cost = track.distance(dets[det_idx].y, dets[det_idx].R)

                # Height consistency penalty
                h_trk = track.h
                h_det = dets[det_idx].bb_height
                h_cost = 0.0
                if h_trk > 0:
                    h_ratio = abs(h_det - h_trk) / h_trk
                    h_cost = 32.0 * h_ratio * h_ratio

                # IoU-based gating (not used for tentative stage)
                iou_penalty = 0.0
                if stage != "tentative":
                    if hasattr(track, 'last_bb') and track.last_bb is not None:
                        lb = track.last_bb

                        if stage == "high":
                            # Use MeKF predicted bbox for coasted tracks if available
                            mekf = getattr(track, '_mekf', None)
                            if mekf is not None and track.death_count >= 1:
                                pred_tlwh = mekf.get_predicted_tlwh()
                                if pred_tlwh is not None:
                                    lb = pred_tlwh.tolist()

                            # C-BIoU: expand bbox by buffer proportional to death_count
                            buf = min(track.death_count * 0.05, 0.5)
                        else:
                            # Low-conf stage: smaller buffer, no MeKF
                            buf = min(track.death_count * 0.03, 0.3)

                        db = [dets[det_idx].bb_left, dets[det_idx].bb_top,
                              dets[det_idx].bb_width, dets[det_idx].bb_height]

                        lb_x = lb[0] - lb[2] * buf / 2
                        lb_y = lb[1] - lb[3] * buf / 2
                        lb_w = lb[2] * (1 + buf)
                        lb_h = lb[3] * (1 + buf)

                        x1 = max(lb_x, db[0])
                        y1 = max(lb_y, db[1])
                        x2 = min(lb_x + lb_w, db[0] + db[2])
                        y2 = min(lb_y + lb_h, db[1] + db[3])
                        inter = max(0, x2 - x1) * max(0, y2 - y1)
                        area1 = lb_w * lb_h
                        area2 = db[2] * db[3]
                        union = area1 + area2 - inter
                        iou = inter / max(union, 1e-6)
                        if iou < 0.01:
                            iou_penalty = 10.0

                cost_matrix[i, j] = base_cost + h_cost + iou_penalty

        return cost_matrix
