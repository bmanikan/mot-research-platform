"""
Track fragment merging via Hungarian assignment.

Extracted from eval/interpolation.py — only the merge_fragments function
and write_results_score helper.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def merge_fragments(seq_data, max_gap=20, max_dist=100, max_h_ratio=0.15):
    """Merge track fragments that likely belong to the same person."""
    if seq_data.shape[0] == 0:
        return seq_data
    min_id = int(np.min(seq_data[:, 1]))
    max_id = int(np.max(seq_data[:, 1]))

    tracks = {}
    for track_id in range(min_id, max_id + 1):
        mask = seq_data[:, 1] == track_id
        tracklet = seq_data[mask]
        if tracklet.shape[0] < 5:
            continue
        frames = tracklet[:, 0]
        first_frame = int(np.min(frames))
        last_frame = int(np.max(frames))
        first_idx = np.argmin(frames)
        last_idx = np.argmax(frames)
        first_bbox = tracklet[first_idx, 2:6]
        last_bbox = tracklet[last_idx, 2:6]
        avg_h = np.mean(tracklet[:, 5])
        tracks[track_id] = {
            'first_frame': first_frame, 'last_frame': last_frame,
            'first_bbox': first_bbox, 'last_bbox': last_bbox,
            'avg_h': avg_h, 'n_frames': tracklet.shape[0]
        }

    track_ids = sorted(tracks.keys(), key=lambda t: tracks[t]['last_frame'])

    n = len(track_ids)
    BIG = 1e6
    cost = np.full((n, n), BIG)
    for i in range(n):
        tid_a = track_ids[i]
        ta = tracks[tid_a]
        for j in range(n):
            tid_b = track_ids[j]
            if tid_b == tid_a:
                continue
            tb = tracks[tid_b]
            gap = tb['first_frame'] - ta['last_frame']
            if gap < 1 or gap > max_gap:
                continue
            h_ratio = abs(ta['avg_h'] - tb['avg_h']) / max(ta['avg_h'], 1)
            if h_ratio > max_h_ratio:
                continue
            cx_a = ta['last_bbox'][0] + ta['last_bbox'][2] / 2
            cy_a = ta['last_bbox'][1] + ta['last_bbox'][3] / 2
            cx_b = tb['first_bbox'][0] + tb['first_bbox'][2] / 2
            cy_b = tb['first_bbox'][1] + tb['first_bbox'][3] / 2
            dist = np.sqrt((cx_a - cx_b)**2 + (cy_a - cy_b)**2)
            if dist < max_dist:
                cost[i, j] = dist + h_ratio * 100 + gap * 0.5

    row_ind, col_ind = linear_sum_assignment(cost)
    merges = {}
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < BIG:
            tid_a = track_ids[r]
            tid_b = track_ids[c]
            merges[tid_b] = tid_a

    if merges:
        for idx in range(seq_data.shape[0]):
            old_id = int(seq_data[idx, 1])
            if old_id in merges:
                seq_data[idx, 1] = merges[old_id]

    return seq_data


def write_results_score(filename, results):
    """Write results array to MOT format file."""
    save_format = '{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n'
    with open(filename, 'w') as f:
        for i in range(results.shape[0]):
            frame_data = results[i]
            frame_id = int(frame_data[0])
            track_id = int(frame_data[1])
            x1, y1, w, h = frame_data[2:6]
            line = save_format.format(frame=frame_id, id=track_id,
                                       x1=x1, y1=y1, w=w, h=h, s=-1)
            f.write(line)
