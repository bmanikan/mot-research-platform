"""
MeMoSORT Runner — Entry point for running MeMoSORT-style tracking.

Uses:
  - MeKF as sole motion model (no ground-plane KF)
  - Mo-IoU as cost function (expansion IoU * height IoU)
  - ByteTrack two-stage association (high-conf Mo-IoU, low-conf IoU)
  - No CMC, no Mahalanobis distance, no ground-plane projection

Usage:
    python run_memosort.py --seq dancetrack0004 --fps 20
    python run_memosort.py --seq dancetrack0004 --fps 20 --conf_thresh 0.1
"""

import os
import sys
import time
import argparse

from tracker.config import TrackerConfig, build_tracker
from tracker.memosort_detection import ImageSpaceDetectionProvider
from tracker.track import Track
from tracker.kalman import TrackStatus
from eval.interpolation import interpolate


def make_args():
    parser = argparse.ArgumentParser(description='MeMoSORT tracker')
    parser.add_argument('--seq', type=str, default='dancetrack0004', help='sequence name')
    parser.add_argument('--fps', type=float, default=20.0, help='fps')
    parser.add_argument('--high_score', type=float, default=0.6, help='high score threshold')
    parser.add_argument('--conf_thresh', type=float, default=0.1, help='detection confidence threshold')
    parser.add_argument('--a1', type=float, default=0.85, help='stage 1 assignment threshold (cost < a1 to match)')
    parser.add_argument('--a2', type=float, default=0.85, help='stage 2 assignment threshold')
    parser.add_argument('--max_age', type=int, default=30, help='max coasted frames before deletion')
    parser.add_argument('--det_path', type=str, default='det_results/dancetrack_yolox_x',
                        help='detection file directory')
    parser.add_argument('--out_path', type=str, default='output/memosort', help='output directory')
    parser.add_argument('--exp_name', type=str, default='val', help='experiment name')
    parser.add_argument('--dataset', type=str, default='DanceTrack', help='dataset name')
    parser.add_argument("--hp", action="store_true", help="use head padding or not")
    return parser.parse_args()


def run_memosort(args):
    seq_name = args.seq

    # Paths
    det_file = os.path.join(args.det_path, f"{seq_name}.txt")
    eval_path = os.path.join(args.out_path, args.exp_name)
    save_path = os.path.join(eval_path, seq_name)
    os.makedirs(save_path, exist_ok=True)
    result_file = os.path.join(save_path, f"{seq_name}.txt")

    print(f"Detection file: {det_file}")
    print(f"Output: {result_file}")

    # Load detections (image-space only, no ground-plane projection)
    det_provider = ImageSpaceDetectionProvider()
    det_provider.load(det_file)
    print(f"Sequence length: {det_provider.seq_length}")

    # Build tracker with MeMoSORT configuration
    config = TrackerConfig(
        motion_model="mekf_pure",
        cost_function="moiou",
        assignment="lapjv",
        association_strategy="memosort",
        lifecycle="default",
        cmc="none",
        detection_provider="image_space",
        a1=args.a1,
        a2=args.a2,
        high_score=args.high_score,
        conf_thresh=args.conf_thresh,
        fps=args.fps,
        max_age=args.max_age,
        dataset=args.dataset,
    )

    # Reset track ID counter
    Track.reset_id_counter(1)

    # Build tracker (no detector needed — we use ImageSpaceDetectionProvider)
    tracker = build_tracker(config, detector=None)

    t1 = time.time()

    with open(result_file, "w") as f:
        for frame_id in range(1, det_provider.seq_length + 1):
            dets = det_provider.get_dets(frame_id, args.conf_thresh)
            tracker.update(dets, frame_id)

            for i in tracker.confirmed_idx:
                t = tracker.trackers[i]
                if t.detidx < 0 or t.detidx >= len(dets):
                    continue
                d = dets[t.detidx]
                f.write(f"{frame_id},{t.id},{d.bb_left:.1f},{d.bb_top:.1f},"
                        f"{d.bb_width:.1f},{d.bb_height:.1f},{d.conf:.2f},-1,-1,-1\n")

    elapsed = time.time() - t1
    fps_actual = det_provider.seq_length / elapsed if elapsed > 0 else 0
    print(f"Time: {elapsed:.2f}s ({fps_actual:.1f} FPS)")

    # DTI interpolation
    interpolate(save_path, eval_path, n_min=3, n_dti=args.max_age, is_enable=True)
    print(f"Results saved to: {result_file}")


if __name__ == '__main__':
    args = make_args()
    run_memosort(args)
