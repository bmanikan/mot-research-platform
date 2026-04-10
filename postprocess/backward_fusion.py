"""
backward_fusion.py

Implements backward tracking and forward-backward fusion for UCMCTrack.

Usage (from run_ucmc.py or a sweep script):

    from postprocess.backward_fusion import run_forward_backward_fusion

    run_forward_backward_fusion(args,
                                det_path, cam_path, gmc_path,
                                out_path, exp_name, dataset)

The function replaces the normal run_ucmc call. It:
  1. Runs the tracker forward (frame 1 → N)  -> raw forward tracklets
  2. Runs the tracker backward (frame N → 1) -> raw backward tracklets
  3. Reverses backward frame IDs so they align with the forward timeline
  4. Fuses per-frame assignments: for each (frame, detection) slot, if forward
     and backward agree on the same track ID, keep it; if they disagree, prefer
     the track with the longer lifespan (more frames observed), because a longer
     track is statistically more reliable.
  5. Writes the fused result and runs DTI interpolation.

Design principles
-----------------
* Motion-only: no appearance, no ReID.
* Non-causal post-processing: both passes have access to the full sequence, so
  this is offline processing.  This is legitimate for DanceTrack val/test.
* The backward pass assigns NEW track IDs (KalmanTracker.count is global).  We
  remap backward IDs into the forward ID space via the fusion step so the output
  contains only forward-pass IDs (important: backward IDs are internal and are
  never written to the output file).
* For frames where only one pass has a detection, that pass wins by default.
* For frames where both passes have a detection assigned to DIFFERENT forward
  IDs, we pick the ID whose track has been seen in more frames overall.
"""

from __future__ import annotations

import os
import time
import copy
from collections import defaultdict

import numpy as np

from detection.detector import Detector, Detection
from core.tracker import UCMCTrack
from algorithms.kalman.kalman_filter import KalmanTracker
from core.track import Track, TrackStatus


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class _Tracklet:
    """Mirrors the Tracklet helper in run_ucmc.py."""

    def __init__(self, frame_id: int, box: list):
        self.is_active = False
        self.boxes: dict[int, list] = {frame_id: box}

    def add_box(self, frame_id: int, box: list):
        self.boxes[frame_id] = box

    def activate(self):
        self.is_active = True


def _run_pass(
    detector: Detector,
    args,
    dataset: str,
    frame_order: list[int],
    use_hp: bool,
) -> dict[int, dict[int, list]]:
    """
    Run one tracking pass over *frame_order* (can be forward or reversed).

    Returns a dict:
        pass_result[forward_frame_id][track_id] = [bb_left, bb_top, bb_width, bb_height, conf]

    For the backward pass, *frame_order* is reversed, but the returned dict
    always keys on the ORIGINAL (forward) frame ID — the reversal mapping is
    performed by the caller.
    """

    from core.config import TrackerConfig, build_tracker

    a1 = args.a
    a2 = args.a2 if args.a2 is not None else args.a
    fps = args.fps
    cdt = args.cdt
    wx = args.wx
    wy = args.wy
    vmax = args.vmax
    high_score = args.high_score
    conf_thresh = args.conf_thresh

    config = TrackerConfig(
        a1=a1, a2=a2, wx=wx, wy=wy, vmax=vmax,
        max_age=int(cdt), fps=fps, dataset=dataset,
        high_score=high_score, conf_thresh=conf_thresh,
        cmc="ground_plane" if args.cmc else "none",
    )
    tracker = build_tracker(config, detector)

    tracklets: dict[int, _Tracklet] = {}
    # result[frame_id_in_pass_order][track_id] = box+conf
    raw: dict[int, dict[int, list]] = {}

    for step, frame_id in enumerate(frame_order, start=1):
        dets = detector.get_dets(frame_id, conf_thresh)
        # UCMCTrack.update expects a "frame_id" for CMC lookup; pass the real
        # frame_id so any CMC warp uses the correct affine.
        tracker.update(dets, frame_id)

        raw[frame_id] = {}

        if use_hp:
            for i in tracker.tentative_idx:
                t = tracker.trackers[i]
                if t.detidx < 0 or t.detidx >= len(dets):
                    continue
                box = dets[t.detidx].get_box()
                if t.id not in tracklets:
                    tracklets[t.id] = _Tracklet(frame_id, box)
                else:
                    tracklets[t.id].add_box(frame_id, box)

            for i in tracker.confirmed_idx:
                t = tracker.trackers[i]
                if t.detidx < 0 or t.detidx >= len(dets):
                    continue
                box = dets[t.detidx].get_box()
                if t.id not in tracklets:
                    tracklets[t.id] = _Tracklet(frame_id, box)
                else:
                    tracklets[t.id].add_box(frame_id, box)
                tracklets[t.id].activate()
        else:
            for i in tracker.confirmed_idx:
                t = tracker.trackers[i]
                if t.detidx < 0 or t.detidx >= len(dets):
                    continue
                d = dets[t.detidx]
                raw[frame_id][t.id] = [d.bb_left, d.bb_top, d.bb_width,
                                       d.bb_height, d.conf]

    # For hp mode, build raw from the activated tracklets
    if use_hp:
        for tid, tlet in tracklets.items():
            if not tlet.is_active:
                continue
            for fid, box in tlet.boxes.items():
                if fid not in raw:
                    raw[fid] = {}
                # conf=-1 sentinel (same as run_ucmc.py hp output)
                raw[fid][tid] = [box[0], box[1], box[2], box[3], -1.0]

    return raw


def _track_lengths(pass_result: dict[int, dict[int, list]]) -> dict[int, int]:
    """Count how many frames each track ID appears in."""
    lengths: dict[int, int] = defaultdict(int)
    for fid, id_box in pass_result.items():
        for tid in id_box:
            lengths[tid] += 1
    return lengths


# ---------------------------------------------------------------------------
# Backward ID → Forward ID mapping
# ---------------------------------------------------------------------------

def _build_backward_to_forward_map(
    fwd: dict[int, dict[int, list]],
    bwd_aligned: dict[int, dict[int, list]],
    seq_length: int,
) -> dict[int, int]:
    """
    For each backward track ID, find the forward track ID it corresponds to by
    maximising co-occurrence (same frame, bbox IoU > 0.5).

    Returns a dict: backward_id -> best_forward_id  (unmapped IDs are absent).
    """

    def _iou(a: list, b: list) -> float:
        ax1, ay1, aw, ah = a[:4]
        bx1, by1, bw, bh = b[:4]
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / max(union, 1e-6)

    # votes[bwd_id][fwd_id] = overlap_count
    votes: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))

    for fid in range(1, seq_length + 1):
        fwd_frame = fwd.get(fid, {})
        bwd_frame = bwd_aligned.get(fid, {})
        for bid, bbox in bwd_frame.items():
            for fid2, fbox in fwd_frame.items():
                if _iou(bbox, fbox) > 0.5:
                    votes[bid][fid2] += 1

    b2f: dict[int, int] = {}
    for bid, fvotes in votes.items():
        if fvotes:
            best_fid = max(fvotes, key=fvotes.__getitem__)
            b2f[bid] = best_fid
    return b2f


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def _fuse(
    fwd: dict[int, dict[int, list]],
    bwd_aligned: dict[int, dict[int, list]],
    seq_length: int,
) -> dict[int, dict[int, list]]:
    """
    Fuse forward and backward results into a single per-frame assignment.

    Strategy (pure motion, no oracle):
    1. Map backward IDs to forward IDs via IoU co-occurrence.
    2. For each frame:
       a. Start with the forward result as the base.
       b. For every backward detection that maps to a forward ID:
          - If the forward result does NOT have that forward ID in this frame
            (the backward pass saw it but forward missed it): add it.
          - If both passes assigned the same forward ID to what appears to be
            the same bbox (IoU > 0.5): keep it, the consensus is strong.
          - If they assigned DIFFERENT forward IDs to the same detection
            (spatial conflict): prefer the ID whose track has more total frames.
    3. Return the merged dict.

    All output IDs are forward-pass IDs.
    """

    fwd_lengths = _track_lengths(fwd)
    b2f = _build_backward_to_forward_map(fwd, bwd_aligned, seq_length)
    bwd_lengths_raw = _track_lengths(bwd_aligned)

    # Convert backward track lengths to equivalent forward track lengths for
    # comparison: use the mapped forward id's known length, or fall back to the
    # backward count.
    def _fwd_len_for_bwd(bid: int) -> int:
        fwd_id = b2f.get(bid)
        if fwd_id is not None:
            return fwd_lengths.get(fwd_id, 0)
        return bwd_lengths_raw.get(bid, 0)

    def _bbox_iou(a: list, b: list) -> float:
        ax1, ay1, aw, ah = a[:4]
        bx1, by1, bw, bh = b[:4]
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        return inter / max(union, 1e-6)

    fused: dict[int, dict[int, list]] = {}

    for fid in range(1, seq_length + 1):
        fwd_frame = dict(fwd.get(fid, {}))   # fwd_id -> box+conf
        bwd_frame = bwd_aligned.get(fid, {})  # bwd_id -> box+conf

        result_frame: dict[int, list] = dict(fwd_frame)  # start with forward

        for bid, bbox in bwd_frame.items():
            mapped_fid = b2f.get(bid)

            if mapped_fid is None:
                # Unmapped backward track: skip (we can't safely assign an ID)
                continue

            # Check if forward already has this forward ID in this frame
            if mapped_fid in result_frame:
                # Both passes agree on this track ID in this frame — keep as-is
                # (forward bbox is already there; average them for robustness)
                # Both passes agree on this ID — keep forward bbox as-is
                # (forward bbox position is generally more reliable)
                pass
            else:
                # Forward missed this track in this frame.
                # Check if the backward bbox conflicts with any existing fwd det.
                conflict_fid = None
                for existing_fid, existing_box in result_frame.items():
                    if _bbox_iou(bbox, existing_box) > 0.5:
                        conflict_fid = existing_fid
                        break

                if conflict_fid is None:
                    # No spatial conflict: backward found something forward missed.
                    # Be conservative: do NOT add new detections from backward pass
                    # to avoid inflating FPs.
                    pass
                else:
                    # Spatial conflict: same detection, different ID assignments.
                    # Prefer the track with the longer lifespan.
                    fwd_len = fwd_lengths.get(conflict_fid, 0)
                    bwd_len_as_fwd = _fwd_len_for_bwd(bid)
                    if bwd_len_as_fwd > fwd_len:
                        # Replace the forward assignment with the backward-mapped one
                        del result_frame[conflict_fid]
                        result_frame[mapped_fid] = bbox
                    # else: keep forward assignment

        fused[fid] = result_frame

    return fused


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_forward_backward_fusion(
    args,
    det_path: str = "det_results/dancetrack_yolox_x",
    cam_path: str = "cam_para/DanceTrack",
    gmc_path: str = "gmc/dancetrack",
    out_path: str = "output/dancetrack",
    exp_name: str = "val",
    dataset: str = "DanceTrack",
):
    """
    Drop-in replacement for run_ucmc() that adds backward tracking + fusion.

    Call signature is identical to run_ucmc() so it is easy to swap in.
    """

    seq_name = args.seq
    eval_path = os.path.join(out_path, exp_name)
    orig_save_path = os.path.join(eval_path, seq_name)
    if not os.path.exists(orig_save_path):
        os.makedirs(orig_save_path)

    if dataset == "MOT17":
        det_file = os.path.join(det_path, f"{seq_name}-SDP.txt")
        cam_para = os.path.join(cam_path, f"{seq_name}-SDP.txt")
        result_file = os.path.join(orig_save_path, f"{seq_name}-SDP.txt")
    else:
        # DanceTrack and MOT20
        det_file = os.path.join(det_path, f"{seq_name}.txt")
        cam_para = os.path.join(cam_path, f"{seq_name}.txt")
        result_file = os.path.join(orig_save_path, f"{seq_name}.txt")

    gmc_file = os.path.join(gmc_path, f"GMC-{seq_name}.txt")
    if not os.path.exists(gmc_file):
        gmc_file = None

    print(det_file)
    print(cam_para)

    # ------------------------------------------------------------------
    # Load detector (shared across both passes — read-only after load)
    # ------------------------------------------------------------------
    detector = Detector(args.add_cam_noise)
    detector.load(cam_para, det_file, gmc_file)
    seq_length = detector.seq_length
    print(f"seq_length = {seq_length}")

    t0 = time.time()

    forward_frames = list(range(1, seq_length + 1))
    backward_frames = list(range(seq_length, 0, -1))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    print(f"[backward_fusion] Running forward pass for {seq_name} ...")
    # Save and reset KalmanTracker counter so both passes start from 1
    saved_count = KalmanTracker.count
    KalmanTracker.count = 1
    Track.reset_id_counter(1)
    fwd_result = _run_pass(detector, args, dataset, forward_frames, args.hp)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------
    print(f"[backward_fusion] Running backward pass for {seq_name} ...")
    # Reset counter so backward IDs don't overlap with forward IDs
    bwd_start_id = KalmanTracker.count  # first unused forward ID
    KalmanTracker.count = 10_000_000   # large offset so backward IDs are distinct
    Track.reset_id_counter(10_000_000)
    bwd_result_raw = _run_pass(detector, args, dataset, backward_frames, args.hp)
    KalmanTracker.count = bwd_start_id  # restore for any subsequent use
    Track.reset_id_counter(bwd_start_id)

    # The backward result uses REVERSED frame IDs as dictionary keys
    # (the tracker received frames in reverse order but they are keyed
    # by their real frame_id since we pass frame_id directly to detector.get_dets).
    # So bwd_result_raw is already keyed by the true forward frame_id — no
    # remapping needed for the frame dimension.
    bwd_aligned = bwd_result_raw  # already in forward-frame-id space

    # ------------------------------------------------------------------
    # Fuse
    # ------------------------------------------------------------------
    print(f"[backward_fusion] Fusing results for {seq_name} ...")
    fused = _fuse(fwd_result, bwd_aligned, seq_length)

    # ------------------------------------------------------------------
    # Write fused result
    # ------------------------------------------------------------------
    with open(result_file, "w") as f:
        for frame_id in range(1, seq_length + 1):
            frame_data = fused.get(frame_id, {})
            for track_id, box in frame_data.items():
                bb_left, bb_top, bb_width, bb_height = box[:4]
                conf = box[4] if len(box) > 4 else -1.0
                f.write(
                    f"{frame_id},{track_id},"
                    f"{bb_left:.1f},{bb_top:.1f},"
                    f"{bb_width:.1f},{bb_height:.1f},"
                    f"{conf:.2f},-1,-1,-1\n"
                )

    # ------------------------------------------------------------------
    # DTI interpolation (same as run_ucmc.py)
    # ------------------------------------------------------------------
    from postprocess.pipeline import postprocess_directory
    postprocess_directory(orig_save_path, eval_path, is_enable=True)

    print(f"[backward_fusion] Done. Total time: {time.time() - t0:.2f}s")
