"""UCMCTrack — unified research CLI.

Usage:
    python run.py track --seq dancetrack0004 [--preset dancetrack_default] [--backward-fusion]
    python run.py evaluate [--dataset DanceTrack] [--split val]
    python run.py train-mekf [--epochs 300]
    python run.py generate-dets [--dataset DanceTrack]
"""

import argparse
import os
import sys
import time


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

def cmd_track(args):
    from detection.detector import Detector, Detection
    from core.config import TrackerConfig, build_tracker, PRESETS
    from core.track import Track, TrackStatus
    from algorithms.kalman.kalman_filter import KalmanTracker
    from postprocess.pipeline import postprocess_directory

    # Resolve preset or build config from args
    if args.preset and args.preset in PRESETS:
        config = PRESETS[args.preset]
        # Override with any explicitly set args
        if args.a1 is not None:
            config.a1 = args.a1
        if args.a2 is not None:
            config.a2 = args.a2
        if args.wx is not None:
            config.wx = args.wx
        if args.wy is not None:
            config.wy = args.wy
        if args.fps is not None:
            config.fps = args.fps
        if args.max_age is not None:
            config.max_age = args.max_age
        if args.high_score is not None:
            config.high_score = args.high_score
        if args.conf_thresh is not None:
            config.conf_thresh = args.conf_thresh
        if args.ocm_weight is not None:
            config.ocm_weight = args.ocm_weight
        if args.hmiou:
            config.hmiou = True
        if args.traj_weight is not None:
            config.traj_weight = args.traj_weight
    else:
        config = TrackerConfig(
            a1=args.a1 or 34.0,
            a2=args.a2 or 20.0,
            wx=args.wx or 5.0,
            wy=args.wy or 10.0,
            vmax=args.vmax or 0.5,
            fps=args.fps or 20.0,
            max_age=args.max_age or 10,
            high_score=args.high_score or 0.6,
            conf_thresh=args.conf_thresh or 0.3,
            dataset=args.dataset,
        )

    seq_name = args.seq
    dataset = args.dataset

    # Per-sequence fps from seqinfo.ini (overrides preset fps)
    if args.use_seq_fps:
        seqinfo_candidates = [
            f"dataset/{dataset}/train/{seq_name}/seqinfo.ini",
            f"dataset/{dataset}/train/{seq_name}-SDP/seqinfo.ini",
            f"dataset/{dataset}/val/{seq_name}/seqinfo.ini",
        ]
        for sip in seqinfo_candidates:
            if os.path.exists(sip):
                with open(sip) as fh:
                    for line in fh:
                        if line.startswith("frameRate"):
                            try:
                                config.fps = float(line.split("=")[1].strip())
                                print(f"[per-seq fps] {seq_name} -> fps={config.fps}")
                            except Exception:
                                pass
                            break
                break

    # Resolve paths
    det_path = args.det_path
    cam_path = args.cam_path
    gmc_path = args.gmc_path
    out_path = args.out_path

    eval_path = os.path.join(out_path, "val")
    orig_save_path = os.path.join(eval_path, seq_name)
    os.makedirs(orig_save_path, exist_ok=True)

    if dataset == "MOT17":
        det_file = os.path.join(det_path, f"{seq_name}-SDP.txt")
        cam_para = os.path.join(cam_path, f"{seq_name}-SDP.txt")
        result_file = os.path.join(orig_save_path, f"{seq_name}-SDP.txt")
    else:
        det_file = os.path.join(det_path, f"{seq_name}.txt")
        cam_para = os.path.join(cam_path, f"{seq_name}.txt")
        result_file = os.path.join(orig_save_path, f"{seq_name}.txt")

    gmc_file = os.path.join(gmc_path, f"GMC-{seq_name}.txt")
    if not os.path.exists(gmc_file):
        gmc_file = None

    # Handle backward fusion
    if args.backward_fusion:
        from postprocess.backward_fusion import run_forward_backward_fusion
        # Build a compatible args namespace
        bf_args = argparse.Namespace(
            seq=seq_name, a=config.a1,
            a2=config.a2, fps=config.fps,
            cdt=config.max_age, wx=config.wx, wy=config.wy,
            vmax=config.vmax, high_score=config.high_score,
            conf_thresh=config.conf_thresh, cmc=(config.cmc == "ground_plane"),
            hp=args.hp, add_cam_noise=False,
        )
        run_forward_backward_fusion(
            bf_args, det_path, cam_path, gmc_path,
            out_path, "val", dataset)
        return

    print(f"Detection: {det_file}")
    print(f"Camera: {cam_para}")

    # Load detector
    detector = Detector(False)
    detector.load(cam_para, det_file, gmc_file)
    print(f"Sequence length: {detector.seq_length}")

    # Build tracker
    Track.reset_id_counter(1)
    KalmanTracker.count = 1
    tracker = build_tracker(config, detector)

    t1 = time.time()

    # Tracking loop
    tracklets = {}
    with open(result_file, "w") as f:
        for frame_id in range(1, detector.seq_length + 1):
            dets = detector.get_dets(frame_id, config.conf_thresh)
            tracker.update(dets, frame_id)

            if args.hp:
                # Head padding: include tentative tracks
                for i in tracker.tentative_idx + tracker.confirmed_idx:
                    t = tracker.trackers[i]
                    if t.detidx < 0 or t.detidx >= len(dets):
                        continue
                    box = dets[t.detidx].get_box()
                    if t.id not in tracklets:
                        tracklets[t.id] = {'active': False, 'boxes': {}}
                    tracklets[t.id]['boxes'][frame_id] = box
                    if t.status == TrackStatus.Confirmed:
                        tracklets[t.id]['active'] = True
            else:
                for i in tracker.confirmed_idx:
                    t = tracker.trackers[i]
                    if t.detidx < 0 or t.detidx >= len(dets):
                        continue
                    d = dets[t.detidx]
                    f.write(f"{frame_id},{t.id},{d.bb_left:.1f},{d.bb_top:.1f},"
                            f"{d.bb_width:.1f},{d.bb_height:.1f},{d.conf:.2f},-1,-1,-1\n")

        if args.hp:
            for frame_id in range(1, detector.seq_length + 1):
                for tid, tlet in tracklets.items():
                    if tlet['active'] and frame_id in tlet['boxes']:
                        box = tlet['boxes'][frame_id]
                        f.write(f"{frame_id},{tid},{box[0]:.1f},{box[1]:.1f},"
                                f"{box[2]:.1f},{box[3]:.1f},-1,-1,-1,-1\n")

    # Post-processing
    postprocess_directory(orig_save_path, eval_path, is_enable=True)

    print(f"Time: {time.time() - t1:.2f}s")
    print(f"Results: {result_file}")


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def cmd_evaluate(args):
    from evaluation.evaluate import eval

    dataset = args.dataset
    if dataset == "DanceTrack":
        dataset_path = "dataset/dancetrack/val"
        out_path = args.out_path or "output/dancetrack"
    elif dataset == "MOT17":
        dataset_path = f"dataset/MOT17/{args.split}"
        out_path = args.out_path or "output/mot17"
    else:
        dataset_path = f"dataset/{dataset}/{args.split}"
        out_path = args.out_path or f"output/{dataset.lower()}"

    exp_name = "val"
    seqmap = os.path.join(out_path, exp_name, "val_seqmap.txt")

    seq_dirs = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])

    with open(seqmap, "w") as f:
        f.write("name\n")
        for seq in seq_dirs:
            f.write(f"{seq}\n")

    print(f"Evaluating {len(seq_dirs)} sequences...")
    HOTA, IDF1, MOTA, AssA = eval(dataset_path, out_path, seqmap, exp_name, 1, args.half_eval)
    print(f"\nResults: HOTA={HOTA}, AssA={AssA}, IDF1={IDF1}, MOTA={MOTA}")


# ---------------------------------------------------------------------------
# Train MeKF
# ---------------------------------------------------------------------------

def cmd_train_mekf(args):
    """Delegate to tools/train_mekf.py."""
    sys.argv = ['train_mekf'] + args.extra_args
    from tools import train_mekf
    # The script uses argparse internally, so we just need to import it
    # and let it handle its own argument parsing via __main__
    import runpy
    runpy.run_path('tools/train_mekf.py', run_name='__main__')


# ---------------------------------------------------------------------------
# Generate Detections
# ---------------------------------------------------------------------------

def cmd_generate_dets(args):
    """Delegate to tools/generate_dets.py."""
    import runpy
    runpy.run_path('tools/generate_dets.py', run_name='__main__')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='UCMCTrack Research Platform')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # --- track ---
    p_track = subparsers.add_parser('track', help='Run tracker on a sequence')
    p_track.add_argument('--seq', type=str, required=True, help='Sequence name')
    p_track.add_argument('--preset', type=str, default='dancetrack_default',
                         help='Config preset name')
    p_track.add_argument('--dataset', type=str, default='DanceTrack')
    p_track.add_argument('--det-path', type=str, default='det_results/dancetrack_yolox_x')
    p_track.add_argument('--cam-path', type=str, default='cam_para/DanceTrack')
    p_track.add_argument('--gmc-path', type=str, default='gmc/dancetrack')
    p_track.add_argument('--out-path', type=str, default='output/dancetrack')
    p_track.add_argument('--backward-fusion', action='store_true',
                         help='Use forward-backward fusion')
    p_track.add_argument('--hp', action='store_true', help='Use head padding')
    p_track.add_argument('--a1', type=float, default=None)
    p_track.add_argument('--a2', type=float, default=None)
    p_track.add_argument('--wx', type=float, default=None)
    p_track.add_argument('--wy', type=float, default=None)
    p_track.add_argument('--vmax', type=float, default=None)
    p_track.add_argument('--fps', type=float, default=None)
    p_track.add_argument('--max-age', type=int, default=None)
    p_track.add_argument('--high-score', type=float, default=None)
    p_track.add_argument('--conf-thresh', type=float, default=None)
    p_track.add_argument('--use-seq-fps', action='store_true',
                         help='Read fps from seqinfo.ini per sequence')
    p_track.add_argument('--ocm-weight', type=float, default=None,
                         help='OCM (Observation-Centric Momentum) weight')
    p_track.add_argument('--hmiou', action='store_true',
                         help='Use Height-Modulated IoU (Hybrid-SORT style)')
    p_track.add_argument('--traj-weight', type=float, default=None,
                         help='Trajectory consistency cost weight')
    p_track.set_defaults(func=cmd_track)

    # --- evaluate ---
    p_eval = subparsers.add_parser('evaluate', help='Evaluate tracking results')
    p_eval.add_argument('--dataset', type=str, default='DanceTrack')
    p_eval.add_argument('--split', type=str, default='val')
    p_eval.add_argument('--out-path', type=str, default=None)
    p_eval.add_argument('--half-eval', action='store_true',
                        help='Use gt_val_half.txt instead of gt.txt (val-half eval)')
    p_eval.set_defaults(func=cmd_evaluate)

    # --- train-mekf ---
    p_train = subparsers.add_parser('train-mekf', help='Train MeKF model')
    p_train.add_argument('extra_args', nargs='*', help='Extra args passed to train_mekf.py')
    p_train.set_defaults(func=cmd_train_mekf)

    # --- generate-dets ---
    p_dets = subparsers.add_parser('generate-dets', help='Generate YOLO detections')
    p_dets.set_defaults(func=cmd_generate_dets)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == '__main__':
    main()
