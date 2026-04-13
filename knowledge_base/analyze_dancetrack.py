#!/usr/bin/env python3
"""Comprehensive analysis of DanceTrack validation dataset."""

import os
import numpy as np
from collections import defaultdict
import json

DATA_DIR = "/home/trewq/Desktop/Projects/Agentic-AI/Projects/UCMCTrack/dataset/dancetrack/val"

def load_gt(seq_dir):
    """Load ground truth file. Format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility"""
    gt_path = os.path.join(seq_dir, "gt", "gt.txt")
    data = []
    with open(gt_path) as f:
        for line in f:
            parts = line.strip().split(",")
            frame = int(parts[0])
            tid = int(parts[1])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            conf = float(parts[6])
            cls = int(parts[7])
            vis = float(parts[8])
            data.append((frame, tid, x, y, w, h, conf, cls, vis))
    return np.array(data)

def load_all_sequences():
    sequences = {}
    for seq_name in sorted(os.listdir(DATA_DIR)):
        seq_dir = os.path.join(DATA_DIR, seq_name)
        if os.path.isdir(seq_dir) and os.path.exists(os.path.join(seq_dir, "gt", "gt.txt")):
            sequences[seq_name] = load_gt(seq_dir)
    return sequences

# ============================================================
# 1. DATASET STATISTICS
# ============================================================
def dataset_statistics(sequences):
    print("=" * 80)
    print("1. DATASET STATISTICS")
    print("=" * 80)

    total_frames_all = 0
    total_tracks_all = 0
    total_dets_all = 0

    seq_stats = []
    all_track_lengths = []
    all_objs_per_frame = []

    for seq_name, data in sorted(sequences.items()):
        frames = np.unique(data[:, 0])
        tracks = np.unique(data[:, 1])
        n_frames = int(frames.max() - frames.min() + 1)
        n_tracks = len(tracks)
        n_dets = len(data)

        # Track lengths
        for tid in tracks:
            mask = data[:, 1] == tid
            track_frames = data[mask, 0]
            track_len = int(track_frames.max() - track_frames.min() + 1)
            all_track_lengths.append(track_len)

        # Objects per frame
        for fr in frames:
            n_obj = np.sum(data[:, 0] == fr)
            all_objs_per_frame.append(n_obj)

        seq_stats.append((seq_name, n_frames, n_tracks, n_dets))
        total_frames_all += n_frames
        total_tracks_all += n_tracks
        total_dets_all += n_dets

    print(f"\n{'Sequence':<20} {'Frames':>8} {'Tracks':>8} {'Detections':>12}")
    print("-" * 52)
    for name, nf, nt, nd in seq_stats:
        print(f"{name:<20} {nf:>8} {nt:>8} {nd:>12}")
    print("-" * 52)
    print(f"{'TOTAL':<20} {total_frames_all:>8} {total_tracks_all:>8} {total_dets_all:>12}")

    all_track_lengths = np.array(all_track_lengths)
    all_objs_per_frame = np.array(all_objs_per_frame)

    print(f"\n--- Track Length Distribution ---")
    print(f"  Min: {all_track_lengths.min()}")
    print(f"  Max: {all_track_lengths.max()}")
    print(f"  Mean: {all_track_lengths.mean():.1f}")
    print(f"  Median: {np.median(all_track_lengths):.1f}")
    print(f"  Std: {all_track_lengths.std():.1f}")

    # Histogram bins
    bins = [1, 10, 25, 50, 100, 200, 500, 1000, 2000, 5000]
    print(f"\n  Track Length Histogram:")
    for i in range(len(bins) - 1):
        count = np.sum((all_track_lengths >= bins[i]) & (all_track_lengths < bins[i+1]))
        pct = 100.0 * count / len(all_track_lengths)
        bar = "#" * int(pct / 2)
        print(f"    [{bins[i]:>5}, {bins[i+1]:>5}): {count:>4} ({pct:>5.1f}%) {bar}")
    count = np.sum(all_track_lengths >= bins[-1])
    pct = 100.0 * count / len(all_track_lengths)
    bar = "#" * int(pct / 2)
    print(f"    [{bins[-1]:>5},   inf): {count:>4} ({pct:>5.1f}%) {bar}")

    print(f"\n--- Objects Per Frame Distribution ---")
    print(f"  Min: {all_objs_per_frame.min()}")
    print(f"  Max: {all_objs_per_frame.max()}")
    print(f"  Mean: {all_objs_per_frame.mean():.1f}")
    print(f"  Median: {np.median(all_objs_per_frame):.1f}")
    print(f"  Std: {all_objs_per_frame.std():.1f}")

    bins2 = list(range(1, int(all_objs_per_frame.max()) + 2))
    print(f"\n  Objects-Per-Frame Histogram:")
    for b in bins2:
        count = np.sum(all_objs_per_frame == b)
        pct = 100.0 * count / len(all_objs_per_frame)
        bar = "#" * int(pct)
        print(f"    {b:>3} objects: {count:>5} frames ({pct:>5.1f}%) {bar}")

    return seq_stats, all_track_lengths, all_objs_per_frame


# ============================================================
# 2. MOTION ANALYSIS
# ============================================================
def motion_analysis(sequences):
    print("\n" + "=" * 80)
    print("2. MOTION ANALYSIS")
    print("=" * 80)

    all_velocities = []
    all_accelerations = []
    all_direction_changes = []
    per_track_stats = []
    seq_motion_stats = []

    for seq_name, data in sorted(sequences.items()):
        tracks = np.unique(data[:, 1])
        seq_vels = []
        seq_accels = []
        seq_dir_changes = []

        for tid in tracks:
            mask = data[:, 1] == tid
            track = data[mask]
            # Sort by frame
            order = np.argsort(track[:, 0])
            track = track[order]

            frames = track[:, 0]
            cx = track[:, 2] + track[:, 4] / 2  # center x
            cy = track[:, 3] + track[:, 5] / 2  # center y

            if len(track) < 2:
                continue

            # Velocities (displacement per frame gap)
            dt = np.diff(frames)
            dx = np.diff(cx)
            dy = np.diff(cy)

            # Per-frame-gap velocity
            vx = dx / dt
            vy = dy / dt
            speed = np.sqrt(vx**2 + vy**2)

            all_velocities.extend(speed.tolist())
            seq_vels.extend(speed.tolist())

            per_track_stats.append({
                'seq': seq_name,
                'tid': tid,
                'length': len(track),
                'mean_speed': float(np.mean(speed)),
                'max_speed': float(np.max(speed)),
                'std_speed': float(np.std(speed)),
            })

            if len(speed) < 2:
                continue

            # Acceleration (change in velocity per frame gap)
            dvx = np.diff(vx)
            dvy = np.diff(vy)
            dt2 = (dt[:-1] + dt[1:]) / 2
            ax = dvx / dt2
            ay = dvy / dt2
            accel_mag = np.sqrt(ax**2 + ay**2)
            all_accelerations.extend(accel_mag.tolist())
            seq_accels.extend(accel_mag.tolist())

            # Direction changes: angle between consecutive velocity vectors
            if len(vx) >= 2:
                angles = np.arctan2(vy, vx)
                angle_diffs = np.abs(np.diff(angles))
                angle_diffs = np.minimum(angle_diffs, 2 * np.pi - angle_diffs)
                # Count as direction change if angle > 90 degrees
                n_dir_changes = np.sum(angle_diffs > np.pi / 2)
                n_possible = len(angle_diffs)
                if n_possible > 0:
                    dir_change_rate = n_dir_changes / n_possible
                    all_direction_changes.append(dir_change_rate)
                    seq_dir_changes.append(dir_change_rate)

        seq_vels = np.array(seq_vels) if seq_vels else np.array([0])
        seq_accels = np.array(seq_accels) if seq_accels else np.array([0])
        seq_dir_changes = np.array(seq_dir_changes) if seq_dir_changes else np.array([0])

        seq_motion_stats.append({
            'seq': seq_name,
            'mean_speed': float(np.mean(seq_vels)),
            'max_speed': float(np.max(seq_vels)),
            'std_speed': float(np.std(seq_vels)),
            'mean_accel': float(np.mean(seq_accels)),
            'max_accel': float(np.max(seq_accels)),
            'mean_dir_change_rate': float(np.mean(seq_dir_changes)),
        })

    all_velocities = np.array(all_velocities)
    all_accelerations = np.array(all_accelerations)
    all_direction_changes = np.array(all_direction_changes)

    print(f"\n--- Velocity (pixels/frame) ---")
    print(f"  Mean speed: {np.mean(all_velocities):.2f}")
    print(f"  Median speed: {np.median(all_velocities):.2f}")
    print(f"  Std speed: {np.std(all_velocities):.2f}")
    print(f"  Max speed: {np.max(all_velocities):.2f}")
    print(f"  95th percentile: {np.percentile(all_velocities, 95):.2f}")
    print(f"  99th percentile: {np.percentile(all_velocities, 99):.2f}")

    # Speed histogram
    speed_bins = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    print(f"\n  Speed Distribution (pixels/frame):")
    for i in range(len(speed_bins) - 1):
        count = np.sum((all_velocities >= speed_bins[i]) & (all_velocities < speed_bins[i+1]))
        pct = 100.0 * count / len(all_velocities)
        bar = "#" * int(pct / 2)
        print(f"    [{speed_bins[i]:>5}, {speed_bins[i+1]:>5}): {count:>6} ({pct:>5.1f}%) {bar}")
    count = np.sum(all_velocities >= speed_bins[-1])
    pct = 100.0 * count / len(all_velocities)
    print(f"    [{speed_bins[-1]:>5},   inf): {count:>6} ({pct:>5.1f}%)")

    print(f"\n--- Acceleration (pixels/frame^2) ---")
    print(f"  Mean: {np.mean(all_accelerations):.2f}")
    print(f"  Median: {np.median(all_accelerations):.2f}")
    print(f"  Std: {np.std(all_accelerations):.2f}")
    print(f"  Max: {np.max(all_accelerations):.2f}")
    print(f"  95th percentile: {np.percentile(all_accelerations, 95):.2f}")

    print(f"\n--- Direction Changes ---")
    print(f"  Mean direction change rate (>90deg): {np.mean(all_direction_changes):.3f}")
    print(f"  Median: {np.median(all_direction_changes):.3f}")
    print(f"  Max: {np.max(all_direction_changes):.3f}")
    print(f"  Std: {np.std(all_direction_changes):.3f}")

    print(f"\n--- Per-Sequence Motion Summary ---")
    print(f"{'Sequence':<20} {'MeanSpd':>8} {'MaxSpd':>8} {'StdSpd':>8} {'MeanAccl':>9} {'DirChg%':>8}")
    print("-" * 65)
    for s in sorted(seq_motion_stats, key=lambda x: x['mean_speed'], reverse=True):
        print(f"{s['seq']:<20} {s['mean_speed']:>8.2f} {s['max_speed']:>8.1f} {s['std_speed']:>8.2f} {s['mean_accel']:>9.2f} {s['mean_dir_change_rate']*100:>7.1f}%")

    return seq_motion_stats, per_track_stats


# ============================================================
# 3. SPATIAL ANALYSIS
# ============================================================
def spatial_analysis(sequences):
    print("\n" + "=" * 80)
    print("3. SPATIAL ANALYSIS")
    print("=" * 80)

    seq_spatial_stats = []
    all_min_distances = []
    all_inter_distances = []
    crossing_events_per_seq = {}

    for seq_name, data in sorted(sequences.items()):
        frames = np.unique(data[:, 0])
        crossing_count = 0
        total_pairs = 0
        frame_min_dists = []
        frame_inter_dists = []

        for fr in frames:
            mask = data[:, 0] == fr
            frame_data = data[mask]
            n_obj = len(frame_data)

            if n_obj < 2:
                continue

            cx = frame_data[:, 2] + frame_data[:, 4] / 2
            cy = frame_data[:, 3] + frame_data[:, 5] / 2

            # Pairwise distances
            dists = []
            for i in range(n_obj):
                for j in range(i + 1, n_obj):
                    d = np.sqrt((cx[i] - cx[j])**2 + (cy[i] - cy[j])**2)
                    dists.append(d)
                    all_inter_distances.append(d)

                    # Crossing: distance < average bbox size
                    avg_size = (frame_data[i, 4] + frame_data[i, 5] + frame_data[j, 4] + frame_data[j, 5]) / 4
                    if d < avg_size:
                        crossing_count += 1
                    total_pairs += 1

            frame_min_dists.append(min(dists))
            frame_inter_dists.append(np.mean(dists))

        all_min_distances.extend(frame_min_dists)

        crossing_rate = crossing_count / total_pairs if total_pairs > 0 else 0
        crossing_events_per_seq[seq_name] = crossing_count

        seq_spatial_stats.append({
            'seq': seq_name,
            'mean_min_dist': float(np.mean(frame_min_dists)) if frame_min_dists else 0,
            'mean_inter_dist': float(np.mean(frame_inter_dists)) if frame_inter_dists else 0,
            'crossing_rate': crossing_rate,
            'crossing_count': crossing_count,
            'n_tracks': len(np.unique(data[:, 1])),
        })

    all_min_distances = np.array(all_min_distances)

    print(f"\n--- Inter-Object Distance (closest pair per frame) ---")
    print(f"  Mean min distance: {np.mean(all_min_distances):.1f} px")
    print(f"  Median min distance: {np.median(all_min_distances):.1f} px")
    print(f"  Min of min distances: {np.min(all_min_distances):.1f} px")
    print(f"  10th percentile: {np.percentile(all_min_distances, 10):.1f} px")
    print(f"  25th percentile: {np.percentile(all_min_distances, 25):.1f} px")

    print(f"\n--- Track Crossing Frequency ---")
    print(f"{'Sequence':<20} {'Crossings':>10} {'CrossRate':>10} {'MeanMinDist':>12} {'MeanInterDist':>14} {'Tracks':>7}")
    print("-" * 75)
    for s in sorted(seq_spatial_stats, key=lambda x: x['crossing_rate'], reverse=True):
        print(f"{s['seq']:<20} {s['crossing_count']:>10} {s['crossing_rate']*100:>9.2f}% {s['mean_min_dist']:>11.1f} {s['mean_inter_dist']:>13.1f} {s['n_tracks']:>7}")

    # Occlusion analysis
    print(f"\n--- Occlusion / Track Gap Analysis ---")
    total_gaps = 0
    total_gap_frames = 0
    all_gap_lengths = []

    for seq_name, data in sorted(sequences.items()):
        tracks = np.unique(data[:, 1])
        seq_gaps = 0
        seq_gap_frames = 0

        for tid in tracks:
            mask = data[:, 1] == tid
            track_frames = np.sort(data[mask, 0])

            if len(track_frames) < 2:
                continue

            diffs = np.diff(track_frames)
            gaps = diffs[diffs > 1]

            for g in gaps:
                gap_len = int(g - 1)
                all_gap_lengths.append(gap_len)
                seq_gaps += 1
                seq_gap_frames += gap_len

        total_gaps += seq_gaps
        total_gap_frames += seq_gap_frames

    print(f"  Total track gaps (disappearances): {total_gaps}")
    print(f"  Total gap frames: {total_gap_frames}")
    if all_gap_lengths:
        all_gap_lengths = np.array(all_gap_lengths)
        print(f"  Mean gap length: {np.mean(all_gap_lengths):.1f} frames")
        print(f"  Median gap length: {np.median(all_gap_lengths):.1f} frames")
        print(f"  Max gap length: {np.max(all_gap_lengths)} frames")

        gap_bins = [1, 2, 5, 10, 20, 50, 100, 500]
        print(f"\n  Gap Length Distribution:")
        for i in range(len(gap_bins) - 1):
            count = np.sum((all_gap_lengths >= gap_bins[i]) & (all_gap_lengths < gap_bins[i+1]))
            pct = 100.0 * count / len(all_gap_lengths)
            bar = "#" * int(pct)
            print(f"    [{gap_bins[i]:>4}, {gap_bins[i+1]:>4}): {count:>4} ({pct:>5.1f}%) {bar}")
        count = np.sum(all_gap_lengths >= gap_bins[-1])
        pct = 100.0 * count / len(all_gap_lengths)
        print(f"    [{gap_bins[-1]:>4},  inf): {count:>4} ({pct:>5.1f}%)")

    return seq_spatial_stats


# ============================================================
# 4. HEIGHT/SIZE ANALYSIS
# ============================================================
def size_analysis(sequences):
    print("\n" + "=" * 80)
    print("4. HEIGHT / SIZE ANALYSIS")
    print("=" * 80)

    all_heights = []
    all_widths = []
    all_areas = []
    all_aspects = []

    per_track_height_var = []
    per_seq_height_similarity = []

    for seq_name, data in sorted(sequences.items()):
        heights = data[:, 5]
        widths = data[:, 4]
        all_heights.extend(heights.tolist())
        all_widths.extend(widths.tolist())
        all_areas.extend((widths * heights).tolist())
        all_aspects.extend((widths / np.maximum(heights, 1)).tolist())

        tracks = np.unique(data[:, 1])
        track_mean_heights = []

        for tid in tracks:
            mask = data[:, 1] == tid
            th = data[mask, 5]
            track_mean_heights.append(np.mean(th))
            # Height variation within track (CV = std/mean)
            if np.mean(th) > 0:
                cv = np.std(th) / np.mean(th)
                per_track_height_var.append({
                    'seq': seq_name,
                    'tid': tid,
                    'mean_h': float(np.mean(th)),
                    'std_h': float(np.std(th)),
                    'cv': float(cv),
                    'min_h': float(np.min(th)),
                    'max_h': float(np.max(th)),
                })

        # Height similarity between tracks in same sequence
        if len(track_mean_heights) >= 2:
            track_mean_heights = np.array(track_mean_heights)
            for i in range(len(track_mean_heights)):
                for j in range(i+1, len(track_mean_heights)):
                    h_diff = abs(track_mean_heights[i] - track_mean_heights[j])
                    h_avg = (track_mean_heights[i] + track_mean_heights[j]) / 2
                    rel_diff = h_diff / h_avg if h_avg > 0 else 0
                    per_seq_height_similarity.append({
                        'seq': seq_name,
                        'rel_diff': rel_diff,
                        'abs_diff': h_diff,
                    })

    all_heights = np.array(all_heights)
    all_widths = np.array(all_widths)
    all_areas = np.array(all_areas)
    all_aspects = np.array(all_aspects)

    print(f"\n--- Height Distribution (pixels) ---")
    print(f"  Mean: {np.mean(all_heights):.1f}")
    print(f"  Median: {np.median(all_heights):.1f}")
    print(f"  Std: {np.std(all_heights):.1f}")
    print(f"  Min: {np.min(all_heights):.1f}")
    print(f"  Max: {np.max(all_heights):.1f}")
    print(f"  25th pctl: {np.percentile(all_heights, 25):.1f}")
    print(f"  75th pctl: {np.percentile(all_heights, 75):.1f}")

    print(f"\n--- Width Distribution (pixels) ---")
    print(f"  Mean: {np.mean(all_widths):.1f}")
    print(f"  Median: {np.median(all_widths):.1f}")
    print(f"  Std: {np.std(all_widths):.1f}")

    print(f"\n--- Width-to-Height Ratio ---")
    print(f"  Mean: {np.mean(all_aspects):.3f}")
    print(f"  Median: {np.median(all_aspects):.3f}")
    print(f"  Std: {np.std(all_aspects):.3f}")

    print(f"\n--- Area Distribution (pixels^2) ---")
    print(f"  Mean: {np.mean(all_areas):.0f}")
    print(f"  Median: {np.median(all_areas):.0f}")
    print(f"  Std: {np.std(all_areas):.0f}")

    # Height variation within tracks
    cvs = [x['cv'] for x in per_track_height_var]
    cvs = np.array(cvs)
    print(f"\n--- Within-Track Height Variation (Coefficient of Variation) ---")
    print(f"  Mean CV: {np.mean(cvs):.3f}")
    print(f"  Median CV: {np.median(cvs):.3f}")
    print(f"  Max CV: {np.max(cvs):.3f}")
    print(f"  Interpretation: CV < 0.05 means height barely changes, CV > 0.2 means large variation")

    cv_bins = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    print(f"\n  CV Histogram:")
    for i in range(len(cv_bins) - 1):
        count = np.sum((cvs >= cv_bins[i]) & (cvs < cv_bins[i+1]))
        pct = 100.0 * count / len(cvs)
        bar = "#" * int(pct / 2)
        print(f"    [{cv_bins[i]:.2f}, {cv_bins[i+1]:.2f}): {count:>4} ({pct:>5.1f}%) {bar}")

    # Height similarity between tracks
    rel_diffs = [x['rel_diff'] for x in per_seq_height_similarity]
    rel_diffs = np.array(rel_diffs)
    print(f"\n--- Between-Track Height Similarity (same sequence) ---")
    print(f"  Mean relative height difference: {np.mean(rel_diffs):.3f}")
    print(f"  Median relative height difference: {np.median(rel_diffs):.3f}")
    print(f"  Fraction with <5% height difference: {np.mean(rel_diffs < 0.05)*100:.1f}%")
    print(f"  Fraction with <10% height difference: {np.mean(rel_diffs < 0.10)*100:.1f}%")
    print(f"  Fraction with <20% height difference: {np.mean(rel_diffs < 0.20)*100:.1f}%")
    print(f"  --> High similarity = hard to distinguish by height alone")

    return per_track_height_var, per_seq_height_similarity


# ============================================================
# 5. ASSOCIATION DIFFICULTY ANALYSIS
# ============================================================
def association_difficulty(sequences):
    print("\n" + "=" * 80)
    print("5. ASSOCIATION DIFFICULTY ANALYSIS")
    print("=" * 80)

    hard_frame_counts = defaultdict(int)
    seq_hard_stats = []

    for seq_name, data in sorted(sequences.items()):
        frames = np.unique(data[:, 0])
        tracks = np.unique(data[:, 1])

        n_hard_frames = 0
        min_dists_all = []

        for fr in frames:
            mask = data[:, 0] == fr
            frame_data = data[mask]
            n_obj = len(frame_data)

            if n_obj < 2:
                continue

            cx = frame_data[:, 2] + frame_data[:, 4] / 2
            cy = frame_data[:, 3] + frame_data[:, 5] / 2
            h = frame_data[:, 5]

            # Compute pairwise distances normalized by average height
            min_norm_dist = float('inf')
            for i in range(n_obj):
                for j in range(i+1, n_obj):
                    d = np.sqrt((cx[i] - cx[j])**2 + (cy[i] - cy[j])**2)
                    avg_h = (h[i] + h[j]) / 2
                    norm_d = d / avg_h if avg_h > 0 else d
                    min_norm_dist = min(min_norm_dist, norm_d)

            min_dists_all.append(min_norm_dist)

            # "Hard frame" = at least 2 tracks within 1.0x average height
            if min_norm_dist < 1.0:
                n_hard_frames += 1

        hard_pct = 100.0 * n_hard_frames / len(frames) if len(frames) > 0 else 0

        seq_hard_stats.append({
            'seq': seq_name,
            'n_hard_frames': n_hard_frames,
            'total_frames': len(frames),
            'hard_pct': hard_pct,
            'mean_min_norm_dist': float(np.mean(min_dists_all)) if min_dists_all else 0,
            'p10_min_norm_dist': float(np.percentile(min_dists_all, 10)) if min_dists_all else 0,
        })

    print(f"\n--- Hard Frames (closest pair < 1x avg height) ---")
    print(f"{'Sequence':<20} {'HardFrames':>11} {'TotalFrames':>12} {'HardPct':>8} {'MeanMinNormD':>13} {'P10MinNormD':>12}")
    print("-" * 80)
    for s in sorted(seq_hard_stats, key=lambda x: x['hard_pct'], reverse=True):
        print(f"{s['seq']:<20} {s['n_hard_frames']:>11} {s['total_frames']:>12} {s['hard_pct']:>7.1f}% {s['mean_min_norm_dist']:>12.2f} {s['p10_min_norm_dist']:>11.2f}")

    # Track fragmentation
    print(f"\n--- Track Fragmentation Analysis ---")
    total_tracks = 0
    tracks_with_gaps = 0
    total_gaps = 0

    for seq_name, data in sorted(sequences.items()):
        tracks = np.unique(data[:, 1])
        for tid in tracks:
            mask = data[:, 1] == tid
            track_frames = np.sort(data[mask, 0])
            total_tracks += 1

            if len(track_frames) < 2:
                continue

            diffs = np.diff(track_frames)
            gaps = np.sum(diffs > 1)
            if gaps > 0:
                tracks_with_gaps += 1
                total_gaps += gaps

    print(f"  Total tracks: {total_tracks}")
    print(f"  Tracks with gaps: {tracks_with_gaps} ({100*tracks_with_gaps/total_tracks:.1f}%)")
    print(f"  Total gaps: {total_gaps}")
    print(f"  Mean gaps per fragmented track: {total_gaps/max(tracks_with_gaps,1):.1f}")

    # ID switch risk: frames where 2+ tracks are within 0.5x avg height
    print(f"\n--- ID Switch Risk Zones (pairs within 0.5x avg height) ---")
    for seq_name, data in sorted(sequences.items()):
        frames = np.unique(data[:, 0])
        risky_frames = 0
        risky_pairs = 0

        for fr in frames:
            mask = data[:, 0] == fr
            frame_data = data[mask]
            n_obj = len(frame_data)

            if n_obj < 2:
                continue

            cx = frame_data[:, 2] + frame_data[:, 4] / 2
            cy = frame_data[:, 3] + frame_data[:, 5] / 2
            h = frame_data[:, 5]

            frame_risky = False
            for i in range(n_obj):
                for j in range(i+1, n_obj):
                    d = np.sqrt((cx[i] - cx[j])**2 + (cy[i] - cy[j])**2)
                    avg_h = (h[i] + h[j]) / 2
                    if avg_h > 0 and d / avg_h < 0.5:
                        risky_pairs += 1
                        frame_risky = True
            if frame_risky:
                risky_frames += 1

        if risky_frames > 0:
            print(f"  {seq_name}: {risky_frames} risky frames, {risky_pairs} risky pairs")

    return seq_hard_stats


# ============================================================
# 6. PER-SEQUENCE DIFFICULTY RANKING
# ============================================================
def difficulty_ranking(sequences, seq_motion_stats, seq_spatial_stats, seq_hard_stats):
    print("\n" + "=" * 80)
    print("6. PER-SEQUENCE DIFFICULTY RANKING")
    print("=" * 80)

    # Build composite difficulty score
    # Factors: n_tracks, crossing_rate, speed_std, hard_frame_pct, direction_change_rate

    motion_map = {s['seq']: s for s in seq_motion_stats}
    spatial_map = {s['seq']: s for s in seq_spatial_stats}
    hard_map = {s['seq']: s for s in seq_hard_stats}

    scores = []
    for seq_name in sorted(sequences.keys()):
        m = motion_map[seq_name]
        sp = spatial_map[seq_name]
        h = hard_map[seq_name]

        scores.append({
            'seq': seq_name,
            'n_tracks': sp['n_tracks'],
            'crossing_rate': sp['crossing_rate'],
            'mean_speed': m['mean_speed'],
            'speed_std': m['std_speed'],
            'dir_change_rate': m['mean_dir_change_rate'],
            'hard_frame_pct': h['hard_pct'],
            'mean_min_norm_dist': h['mean_min_norm_dist'],
        })

    # Normalize each factor to [0,1] and compute composite score
    factors = ['n_tracks', 'crossing_rate', 'mean_speed', 'speed_std', 'dir_change_rate', 'hard_frame_pct']

    for f in factors:
        vals = [s[f] for s in scores]
        vmin, vmax = min(vals), max(vals)
        rng = vmax - vmin if vmax > vmin else 1
        for s in scores:
            s[f'{f}_norm'] = (s[f] - vmin) / rng

    # Composite: equal weighting
    for s in scores:
        s['difficulty'] = sum(s[f'{f}_norm'] for f in factors) / len(factors)

    scores.sort(key=lambda x: x['difficulty'], reverse=True)

    print(f"\n--- Composite Difficulty Ranking (higher = harder for motion-only tracking) ---")
    print(f"{'Rank':>4} {'Sequence':<20} {'Score':>6} {'Tracks':>7} {'Cross%':>7} {'Speed':>7} {'SpdStd':>7} {'DirChg%':>8} {'Hard%':>6}")
    print("-" * 80)
    for i, s in enumerate(scores):
        print(f"{i+1:>4} {s['seq']:<20} {s['difficulty']:>6.3f} {s['n_tracks']:>7} {s['crossing_rate']*100:>6.2f}% {s['mean_speed']:>7.2f} {s['speed_std']:>7.2f} {s['dir_change_rate']*100:>7.1f}% {s['hard_frame_pct']:>5.1f}%")

    print(f"\n--- Key Insights for Motion-Only Tracking ---")

    # Top 5 hardest
    print(f"\n  TOP 5 HARDEST sequences:")
    for i, s in enumerate(scores[:5]):
        print(f"    {i+1}. {s['seq']} (score={s['difficulty']:.3f})")
        reasons = []
        if s['crossing_rate_norm'] > 0.7: reasons.append("high crossing rate")
        if s['hard_frame_pct_norm'] > 0.7: reasons.append("many hard frames")
        if s['dir_change_rate_norm'] > 0.7: reasons.append("frequent direction changes")
        if s['mean_speed_norm'] > 0.7: reasons.append("fast motion")
        if s['n_tracks_norm'] > 0.7: reasons.append("many tracks")
        if reasons:
            print(f"       Reasons: {', '.join(reasons)}")

    # Top 5 easiest
    print(f"\n  TOP 5 EASIEST sequences:")
    for i, s in enumerate(scores[-5:][::-1]):
        print(f"    {i+1}. {s['seq']} (score={s['difficulty']:.3f})")

    return scores


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("Loading DanceTrack validation dataset...")
    sequences = load_all_sequences()
    print(f"Loaded {len(sequences)} sequences.\n")

    seq_stats, all_track_lengths, all_objs_per_frame = dataset_statistics(sequences)
    seq_motion_stats, per_track_stats = motion_analysis(sequences)
    seq_spatial_stats = spatial_analysis(sequences)
    per_track_height_var, per_seq_height_sim = size_analysis(sequences)
    seq_hard_stats = association_difficulty(sequences)
    difficulty_scores = difficulty_ranking(sequences, seq_motion_stats, seq_spatial_stats, seq_hard_stats)

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
