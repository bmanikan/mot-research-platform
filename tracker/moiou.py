"""
Motion-Adaptive IoU (Mo-IoU) from MeMoSORT.

Mo-IoU = EIoU(expanded boxes) * HIoU(height similarity)^q

Where:
- EIoU: IoU computed on expanded bounding boxes (factor 2p+1)
- HIoU: 1D vertical IoU raised to power q
- p, q are adapted per-track based on motion speed

Reference: MeMoSORT (Wang et al., 2025), arXiv:2508.09796
"""

import numpy as np


def compute_eiou(bbox1, bbox2, p=1):
    """
    Expansion IoU: expand both boxes by factor (2p+1), then compute IoU.

    Parameters
    ----------
    bbox1, bbox2 : [x, y, w, h] (top-left corner + size)
    p : expansion parameter (0=no expansion, 1=3x, 2=5x)

    Returns
    -------
    eiou : float in [0, 1]
    """
    # Centers
    cx1 = bbox1[0] + bbox1[2] / 2
    cy1 = bbox1[1] + bbox1[3] / 2
    cx2 = bbox2[0] + bbox2[2] / 2
    cy2 = bbox2[1] + bbox2[3] / 2

    # Expanded sizes
    factor = 2 * p + 1
    w1 = bbox1[2] * factor
    h1 = bbox1[3] * factor
    w2 = bbox2[2] * factor
    h2 = bbox2[3] * factor

    # Expanded boxes (centered)
    x1_1 = cx1 - w1 / 2
    y1_1 = cy1 - h1 / 2
    x1_2 = cx1 + w1 / 2
    y1_2 = cy1 + h1 / 2

    x2_1 = cx2 - w2 / 2
    y2_1 = cy2 - h2 / 2
    x2_2 = cx2 + w2 / 2
    y2_2 = cy2 + h2 / 2

    # Intersection
    ix1 = max(x1_1, x2_1)
    iy1 = max(y1_1, y2_1)
    ix2 = min(x1_2, x2_2)
    iy2 = min(y1_2, y2_2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter

    return inter / max(union, 1e-6)


def compute_hiou(bbox1, bbox2, q=0.5):
    """
    Height IoU: 1D IoU of vertical extents, raised to power q.

    Parameters
    ----------
    bbox1, bbox2 : [x, y, w, h]
    q : exponent (typically 0.5 or 0.6)

    Returns
    -------
    hiou : float in [0, 1]
    """
    # Vertical extents
    top1 = bbox1[1]
    bot1 = bbox1[1] + bbox1[3]
    top2 = bbox2[1]
    bot2 = bbox2[1] + bbox2[3]

    # 1D intersection
    inter_top = max(top1, top2)
    inter_bot = min(bot1, bot2)
    inter = max(0, inter_bot - inter_top)

    # 1D union
    union = bbox1[3] + bbox2[3] - inter

    if union <= 0:
        return 0.0

    hiou_raw = inter / union
    return hiou_raw ** q


def compute_moiou(bbox1, bbox2, p=1, q=0.5):
    """
    Full Mo-IoU = EIoU * HIoU^q

    Parameters
    ----------
    bbox1 : [x, y, w, h] — predicted track bbox
    bbox2 : [x, y, w, h] — detected bbox
    p : expansion parameter
    q : height exponent

    Returns
    -------
    moiou : float in [0, 1]
    """
    eiou = compute_eiou(bbox1, bbox2, p)
    hiou = compute_hiou(bbox1, bbox2, q)
    return eiou * hiou


def get_adaptive_params(track_velocity, track_h_velocity,
                        theta_center=0.0406, theta_height=0.0090,
                        M_slow=2, M_fast=1, N_slow=0.5, N_fast=0.6):
    """
    Motion-Adaptive Technique (MAT): select p and q based on track motion.

    Parameters
    ----------
    track_velocity : normalized center velocity = sqrt((vx/w)^2 + (vy/h)^2)
    track_h_velocity : normalized height change rate = |dh|/h
    theta_center : threshold for slow/fast center motion
    theta_height : threshold for slow/fast height change

    Returns
    -------
    p : expansion parameter
    q : height exponent
    """
    p = M_slow if track_velocity <= theta_center else M_fast
    q = N_slow if track_h_velocity <= theta_height else N_fast
    return p, q


def moiou_cost_matrix(track_bboxes, det_bboxes, track_velocities=None,
                       track_h_velocities=None, **kwargs):
    """
    Compute Mo-IoU cost matrix between tracks and detections.

    Parameters
    ----------
    track_bboxes : list of [x, y, w, h] for each track
    det_bboxes : list of [x, y, w, h] for each detection
    track_velocities : list of normalized velocities (or None for default)
    track_h_velocities : list of normalized height velocities (or None)

    Returns
    -------
    cost_matrix : (N_det, N_trk) array where cost = 1 - Mo-IoU
    """
    n_det = len(det_bboxes)
    n_trk = len(track_bboxes)
    cost = np.zeros((n_det, n_trk))

    for j in range(n_trk):
        # Get adaptive parameters
        if track_velocities is not None and track_h_velocities is not None:
            p, q = get_adaptive_params(track_velocities[j], track_h_velocities[j], **kwargs)
        else:
            p, q = 1, 0.5  # default

        for i in range(n_det):
            moiou = compute_moiou(track_bboxes[j], det_bboxes[i], p, q)
            cost[i, j] = 1.0 - moiou  # lower cost = better match

    return cost
