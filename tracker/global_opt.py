"""
Global trajectory optimization via offline re-assignment.

After the online tracker produces initial tracklets, this module
re-optimizes the ID assignment across the entire sequence by solving
a global assignment problem using the Hungarian algorithm on a
track-to-track affinity matrix.

The key idea: the online tracker makes greedy per-frame decisions that
can cause permanent ID swaps. By looking at the full sequence offline,
we can detect and fix these swaps.

Algorithm:
1. Load the online tracker output (frame, id, bbox)
2. Split each track into segments at detected ID switch points
3. Build an affinity matrix between all track segments based on:
   - Temporal adjacency (gap between end of one and start of another)
   - Spatial proximity (distance between last/first bboxes)
   - Height consistency (average height similarity)
   - Velocity consistency (ending velocity matches starting velocity)
4. Solve the global assignment using Hungarian to find optimal segment merges
5. Output the re-assigned track IDs
"""

import numpy as np
import os
from scipy.optimize import linear_sum_assignment


def compute_tracklet_features(seq_data):
    """Extract features for each tracklet: start/end frame, bbox, velocity, height."""
    track_ids = np.unique(seq_data[:, 1]).astype(int)
    tracklets = {}

    for tid in track_ids:
        mask = seq_data[:, 1] == tid
        tracklet = seq_data[mask]
        if tracklet.shape[0] < 3:
            continue

        sorted_idx = np.argsort(tracklet[:, 0])
        tracklet = tracklet[sorted_idx]

        frames = tracklet[:, 0]
        bboxes = tracklet[:, 2:6]  # x, y, w, h

        # Compute centers
        cx = bboxes[:, 0] + bboxes[:, 2] / 2
        cy = bboxes[:, 1] + bboxes[:, 3] / 2

        # End velocity (from last 5 frames)
        n_vel = min(5, len(frames))
        if frames[-1] > frames[-n_vel]:
            dt = frames[-1] - frames[-n_vel]
            end_vx = (cx[-1] - cx[-n_vel]) / dt
            end_vy = (cy[-1] - cy[-n_vel]) / dt
        else:
            end_vx, end_vy = 0, 0

        # Start velocity (from first 5 frames)
        if frames[n_vel-1] > frames[0]:
            dt = frames[n_vel-1] - frames[0]
            start_vx = (cx[n_vel-1] - cx[0]) / dt
            start_vy = (cy[n_vel-1] - cy[0]) / dt
        else:
            start_vx, start_vy = 0, 0

        tracklets[tid] = {
            'first_frame': int(frames[0]),
            'last_frame': int(frames[-1]),
            'first_cx': cx[0], 'first_cy': cy[0],
            'last_cx': cx[-1], 'last_cy': cy[-1],
            'first_bbox': bboxes[0],
            'last_bbox': bboxes[-1],
            'avg_h': np.mean(bboxes[:, 3]),
            'avg_w': np.mean(bboxes[:, 2]),
            'n_frames': len(frames),
            'end_vx': end_vx, 'end_vy': end_vy,
            'start_vx': start_vx, 'start_vy': start_vy,
        }

    return tracklets


def build_affinity_matrix(tracklets, max_gap=100, max_dist=300, max_h_ratio=0.2):
    """Build cost matrix for tracklet merging with rich features."""
    tids = sorted(tracklets.keys())
    n = len(tids)
    BIG = 1e6
    cost = np.full((n, n), BIG)

    for i in range(n):
        ta = tracklets[tids[i]]
        for j in range(n):
            if i == j:
                continue
            tb = tracklets[tids[j]]

            # Temporal: ta must end before tb starts
            gap = tb['first_frame'] - ta['last_frame']
            if gap < 1 or gap > max_gap:
                continue

            # Height consistency
            h_ratio = abs(ta['avg_h'] - tb['avg_h']) / max(ta['avg_h'], 1)
            if h_ratio > max_h_ratio:
                continue

            # Spatial distance between end of ta and start of tb
            dx = tb['first_cx'] - ta['last_cx']
            dy = tb['first_cy'] - ta['last_cy']
            dist = np.sqrt(dx*dx + dy*dy)
            if dist > max_dist:
                continue

            # Velocity-extrapolated distance: where would ta be after 'gap' frames?
            pred_cx = ta['last_cx'] + ta['end_vx'] * gap
            pred_cy = ta['last_cy'] + ta['end_vy'] * gap
            extrap_dist = np.sqrt((tb['first_cx'] - pred_cx)**2 + (tb['first_cy'] - pred_cy)**2)

            # Velocity consistency: does tb start with similar velocity to ta's end?
            vel_diff = np.sqrt((ta['end_vx'] - tb['start_vx'])**2 + (ta['end_vy'] - tb['start_vy'])**2)

            # Combined cost (lower is better match)
            cost[i, j] = (
                0.4 * dist +           # spatial proximity
                0.3 * extrap_dist +     # velocity-predicted proximity
                50.0 * h_ratio +        # height consistency
                0.5 * gap +             # temporal gap penalty
                5.0 * vel_diff          # velocity consistency
            )

    return cost, tids


def optimize_global_assignment(seq_data, max_gap=100, max_dist=300, max_h_ratio=0.2):
    """Re-optimize track IDs using global assignment."""
    if seq_data.shape[0] == 0:
        return seq_data

    tracklets = compute_tracklet_features(seq_data)
    if len(tracklets) < 2:
        return seq_data

    cost, tids = build_affinity_matrix(tracklets, max_gap, max_dist, max_h_ratio)

    # Solve global assignment
    row_ind, col_ind = linear_sum_assignment(cost)

    # Build merge map
    merges = {}  # tid_b -> tid_a (merge tb into ta)
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < 1e5:  # valid match
            tid_a = tids[r]
            tid_b = tids[c]
            merges[tid_b] = tid_a

    # Resolve chains: if a->b->c, make c->a
    def resolve(tid):
        visited = set()
        while tid in merges and tid not in visited:
            visited.add(tid)
            tid = merges[tid]
        return tid

    final_merges = {}
    for tid_b in merges:
        root = resolve(merges[tid_b])
        if root != tid_b:
            final_merges[tid_b] = root

    # Apply merges
    if final_merges:
        for idx in range(seq_data.shape[0]):
            old_id = int(seq_data[idx, 1])
            if old_id in final_merges:
                seq_data[idx, 1] = final_merges[old_id]

    return seq_data
