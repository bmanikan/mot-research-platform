"""
Post-hoc ID swap correction using trajectory embeddings.

After the online tracker produces results, this module:
1. Computes trajectory embeddings for all tracks
2. Identifies crossing events where two tracks are close
3. Checks if embeddings suggest IDs were swapped at the crossing
4. Corrects the swap

This is the safest integration — it doesn't modify the online tracker,
only fixes mistakes in post-processing.
"""

import numpy as np
from collections import defaultdict


def fix_swaps_with_embeddings(seq_data, embedder, window_len=30,
                               max_swap_dist=150, min_track_len=40,
                               similarity_threshold=0.5):
    """
    Detect and fix ID swaps using trajectory embeddings.

    For each pair of tracks that are close at some frame:
    1. Compute embeddings of each track BEFORE the crossing
    2. Compute embeddings of each track AFTER the crossing
    3. Check if after-A is more similar to before-B (and vice versa)
    4. If so, swap IDs from the crossing point onward

    Parameters
    ----------
    seq_data : (N, 10) MOT format
    embedder : TrajectoryEmbedder instance
    window_len : frames needed for embedding
    max_swap_dist : max pixel distance to consider crossing
    min_track_len : min track length to consider
    similarity_threshold : min similarity improvement to trigger swap

    Returns
    -------
    seq_data : corrected array
    n_swaps : number of swaps performed
    """
    if seq_data.shape[0] == 0:
        return seq_data, 0

    # Build per-track trajectory data
    track_ids = np.unique(seq_data[:, 1]).astype(int)
    tracks = {}
    for tid in track_ids:
        mask = seq_data[:, 1] == tid
        tracklet = seq_data[mask]
        if tracklet.shape[0] < min_track_len:
            continue
        sorted_idx = np.argsort(tracklet[:, 0])
        tracklet = tracklet[sorted_idx]
        frames = tracklet[:, 0].astype(int)
        cx = tracklet[:, 2] + tracklet[:, 4] / 2
        cy = tracklet[:, 3] + tracklet[:, 5] / 2
        w = tracklet[:, 4]
        h = tracklet[:, 5]
        traj = np.stack([cx, cy, w, h], axis=1)  # (T, 4)

        row_indices = np.where(seq_data[:, 1] == tid)[0][sorted_idx]

        tracks[tid] = {
            'frames': frames,
            'traj': traj,
            'row_indices': row_indices,
            'frame_set': set(frames),
        }

    tids = list(tracks.keys())
    n_swaps = 0

    # Check all pairs of tracks
    for a_idx in range(len(tids)):
        for b_idx in range(a_idx + 1, len(tids)):
            tid_a = tids[a_idx]
            tid_b = tids[b_idx]
            ta = tracks[tid_a]
            tb = tracks[tid_b]

            # Find frames where both tracks exist
            common_frames = sorted(ta['frame_set'] & tb['frame_set'])
            if len(common_frames) < 2 * window_len:
                continue

            # Build frame→index maps
            fa_map = {f: i for i, f in enumerate(ta['frames'])}
            fb_map = {f: i for i, f in enumerate(tb['frames'])}

            # Find crossing events (frames where tracks are close)
            crossing_frames = []
            for f in common_frames:
                ia = fa_map[f]
                ib = fb_map[f]
                dist = abs(ta['traj'][ia, 0] - tb['traj'][ib, 0]) + \
                       abs(ta['traj'][ia, 1] - tb['traj'][ib, 1])
                if dist < max_swap_dist:
                    crossing_frames.append(f)

            if len(crossing_frames) < 3:
                continue

            # Find the crossing midpoint
            cross_start = crossing_frames[0]
            cross_end = crossing_frames[-1]
            cross_mid = crossing_frames[len(crossing_frames) // 2]

            # Need enough frames before and after for embeddings
            before_frames_a = [f for f in ta['frames'] if f < cross_start]
            after_frames_a = [f for f in ta['frames'] if f > cross_end]
            before_frames_b = [f for f in tb['frames'] if f < cross_start]
            after_frames_b = [f for f in tb['frames'] if f > cross_end]

            if (len(before_frames_a) < window_len + 1 or
                len(after_frames_a) < window_len + 1 or
                len(before_frames_b) < window_len + 1 or
                len(after_frames_b) < window_len + 1):
                continue

            # Compute embeddings BEFORE crossing
            idx_before_a = [fa_map[f] for f in before_frames_a[-(window_len+1):]]
            idx_before_b = [fb_map[f] for f in before_frames_b[-(window_len+1):]]
            emb_before_a = embedder.embed(ta['traj'][idx_before_a])
            emb_before_b = embedder.embed(tb['traj'][idx_before_b])

            if emb_before_a is None or emb_before_b is None:
                continue

            # Compute embeddings AFTER crossing
            idx_after_a = [fa_map[f] for f in after_frames_a[:window_len+1]]
            idx_after_b = [fb_map[f] for f in after_frames_b[:window_len+1]]
            emb_after_a = embedder.embed(ta['traj'][idx_after_a])
            emb_after_b = embedder.embed(tb['traj'][idx_after_b])

            if emb_after_a is None or emb_after_b is None:
                continue

            # Check if swap occurred:
            # Normal: before_A ≈ after_A, before_B ≈ after_B
            # Swapped: before_A ≈ after_B, before_B ≈ after_A
            sim_normal = (embedder.compute_similarity(emb_before_a, emb_after_a) +
                         embedder.compute_similarity(emb_before_b, emb_after_b)) / 2
            sim_swapped = (embedder.compute_similarity(emb_before_a, emb_after_b) +
                          embedder.compute_similarity(emb_before_b, emb_after_a)) / 2

            improvement = sim_swapped - sim_normal

            if improvement > similarity_threshold:
                # Swap detected! Fix it.
                # Swap IDs for all frames after the crossing midpoint
                after_set_a = set(f for f in ta['frames'] if f > cross_mid)
                after_set_b = set(f for f in tb['frames'] if f > cross_mid)

                # Only swap if both tracks exist at the same frames after crossing
                if after_set_a == after_set_b:
                    rows_a = [ta['row_indices'][fa_map[f]] for f in sorted(after_set_a)]
                    rows_b = [tb['row_indices'][fb_map[f]] for f in sorted(after_set_b)]
                    for ra, rb in zip(rows_a, rows_b):
                        seq_data[ra, 1] = tid_b
                        seq_data[rb, 1] = tid_a
                    n_swaps += 1
                    break  # Restart after swap

    return seq_data, n_swaps
