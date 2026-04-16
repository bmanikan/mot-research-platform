"""
MahalanobisCBIoU cost function.

Mahalanobis distance + height penalty + C-BIoU gating.
"""

from __future__ import annotations

import numpy as np

from core.cost import CostFunction


class MahalanobisCBIoU(CostFunction):
    """Mahalanobis distance + height penalty + C-BIoU gating (+ optional OCM).

    - base_cost = Mahalanobis distance
    - h_cost = 32 * (h_ratio)^2
    - iou_penalty = 10.0 if C-BIoU < 0.01 (with MeKF predicted bbox for coasted tracks)
    - Low-conf stage uses smaller C-BIoU buffer (0.03 vs 0.05)
    - Tentative stage has no IoU gating
    - ocm_weight > 0 enables Observation-Centric Momentum: penalize cost
      when det's implied velocity direction disagrees with track's KF velocity
    """

    def __init__(self, ocm_weight: float = 0.0, ocm_min_speed: float = 0.1,
                 hmiou: bool = False, traj_weight: float = 0.0):
        self.ocm_weight = float(ocm_weight)
        self.ocm_min_speed = float(ocm_min_speed)
        self.hmiou = bool(hmiou)
        self.traj_weight = float(traj_weight)

    def compute(self, tracks, dets, track_indices, det_indices, stage="high") -> np.ndarray:
        num_det = len(det_indices)
        num_trk = len(track_indices)
        cost_matrix = np.zeros((num_det, num_trk))

        for i in range(num_det):
            det_idx = det_indices[i]
            for j in range(num_trk):
                trk_idx = track_indices[j]
                track = tracks[trk_idx]

                base_cost = track.distance(dets[det_idx].y, dets[det_idx].R)

                h_trk = track.h
                h_det = dets[det_idx].bb_height
                h_cost = 0.0
                if h_trk > 0:
                    h_ratio = abs(h_det - h_trk) / h_trk
                    h_cost = 32.0 * h_ratio * h_ratio

                iou_penalty = 0.0
                if stage != "tentative":
                    if hasattr(track, 'last_bb') and track.last_bb is not None:
                        lb = track.last_bb

                        if stage == "high":
                            mekf = getattr(track, '_mekf', None)
                            if mekf is not None and track.death_count >= 1:
                                pred_tlwh = mekf.get_predicted_tlwh()
                                if pred_tlwh is not None:
                                    lb = pred_tlwh.tolist()

                            buf = min(track.death_count * 0.05, 0.5)
                        else:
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
                        if self.hmiou and h_trk > 0 and h_det > 0:
                            # Height modulation: IoU * min(h1,h2)/max(h1,h2)
                            h_align = min(h_trk, h_det) / max(h_trk, h_det)
                            iou = iou * h_align
                        if iou < 0.01:
                            iou_penalty = 10.0

                ocm_penalty = 0.0
                if self.ocm_weight > 0.0 and stage != "tentative":
                    kf = getattr(track.motion, 'kf', None)
                    if kf is not None and hasattr(kf, 'kf'):
                        state = kf.kf.x
                        try:
                            tx = float(state[0, 0]); vx = float(state[1, 0])
                            ty = float(state[2, 0]); vy = float(state[3, 0])
                        except Exception:
                            tx = vx = ty = vy = 0.0
                        vmag = (vx * vx + vy * vy) ** 0.5
                        if vmag > self.ocm_min_speed:
                            dy = dets[det_idx].y
                            dx_obs = float(dy[0, 0]) - tx
                            dy_obs = float(dy[1, 0]) - ty
                            dmag = (dx_obs * dx_obs + dy_obs * dy_obs) ** 0.5
                            if dmag > self.ocm_min_speed:
                                cos = (vx * dx_obs + vy * dy_obs) / (vmag * dmag)
                                ocm_penalty = self.ocm_weight * (1.0 - cos)

                traj_penalty = 0.0
                if self.traj_weight > 0.0 and len(track.obs_history) >= 3:
                    hist = track.obs_history
                    n = len(hist)
                    xs = [h[0] for h in hist]
                    ys = [h[1] for h in hist]
                    vx = (xs[-1] - xs[-min(n, 3)]) / max(min(n, 3) - 1, 1)
                    vy = (ys[-1] - ys[-min(n, 3)]) / max(min(n, 3) - 1, 1)
                    pred_x = xs[-1] + vx
                    pred_y = ys[-1] + vy
                    try:
                        det_x = float(dets[det_idx].y[0, 0])
                        det_y = float(dets[det_idx].y[1, 0])
                        err = ((pred_x - det_x)**2 + (pred_y - det_y)**2) ** 0.5
                        traj_penalty = self.traj_weight * err
                    except Exception:
                        pass

                cost_matrix[i, j] = base_cost + h_cost + iou_penalty + ocm_penalty + traj_penalty

        return cost_matrix
