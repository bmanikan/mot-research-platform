"""Run MOT benchmarks: MOT17 val, MOT20 train, DanceTrack val.

Uses per-sequence tuned parameters from the original UCMCTrack paper.
"""

import os
import sys
import time
import argparse

from detection.detector import Detector
from core.config import TrackerConfig, build_tracker
from core.track import Track, TrackStatus
from algorithms.kalman.kalman_filter import KalmanTracker
from postprocess.pipeline import postprocess_directory


# ---------------------------------------------------------------------------
# Per-sequence parameters (from original UCMCTrack paper)
# ---------------------------------------------------------------------------

MOT17_SEQ_PARAMS = {
    "MOT17-02": {"fps": 30, "wx": 0.1, "wy": 0.2, "a1": 10, "max_age": 30, "cmc": True},
    "MOT17-04": {"fps": 30, "wx": 0.5, "wy": 0.5, "a1": 10, "max_age": 30, "cmc": True},
    "MOT17-05": {"fps": 14, "wx": 0.1, "wy": 3.0, "a1": 10, "max_age": 10, "cmc": True},
    "MOT17-09": {"fps": 30, "wx": 0.5, "wy": 1.0, "a1": 10, "max_age": 30, "cmc": True},
    "MOT17-10": {"fps": 30, "wx": 5.0, "wy": 5.0, "a1": 60, "max_age": 10, "cmc": True},
    "MOT17-11": {"fps": 30, "wx": 5.0, "wy": 5.0, "a1": 40, "max_age": 10, "cmc": True},
    "MOT17-13": {"fps": 25, "wx": 5.0, "wy": 5.0, "a1": 40, "max_age": 10, "cmc": True},
}

MOT20_SEQ_PARAMS = {
    "MOT20-01": {"fps": 25, "wx": 0.3, "wy": 0.4, "a1": 10, "max_age": 30, "vmax": 0.5, "conf_thresh": 0.4, "cmc": False},
    "MOT20-02": {"fps": 25, "wx": 0.3, "wy": 0.4, "a1": 10, "max_age": 30, "vmax": 0.5, "conf_thresh": 0.4, "cmc": False},
    "MOT20-03": {"fps": 25, "wx": 0.3, "wy": 0.4, "a1": 10, "max_age": 30, "vmax": 0.5, "conf_thresh": 0.4, "cmc": False},
    "MOT20-05": {"fps": 25, "wx": 0.3, "wy": 0.4, "a1": 10, "max_age": 30, "vmax": 0.5, "conf_thresh": 0.4, "cmc": False},
}

DANCETRACK_SEQ_PARAMS = {}  # All sequences use same params

# ---------------------------------------------------------------------------
# Dataset configs
# ---------------------------------------------------------------------------

DATASET_CONFIGS = {
    "MOT17": {
        "det_path": "det_results/mot17/yolox_x_ablation",
        "cam_path": "cam_para/MOT17",
        "gmc_path": "gmc/mot17",
        "out_path": "output/mot17",
        "gt_path": "dataset/MOT17/train",
        "sequences": ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09",
                       "MOT17-10", "MOT17-11", "MOT17-13"],
        "suffix": "-SDP",
        "half_eval": True,
        "seq_params": MOT17_SEQ_PARAMS,
        "default_params": {
            "a1": 10.0, "a2": 10.0, "wx": 0.5, "wy": 0.5,
            "vmax": 0.5, "max_age": 30, "high_score": 0.6, "conf_thresh": 0.4,
            "cmc": True,
        },
    },
    "MOT20": {
        "det_path": "det_results/mot20",
        "cam_path": "cam_para/MOT20",
        "gmc_path": "gmc/mot20",
        "out_path": "output/mot20",
        "gt_path": "dataset/MOT20/train",
        "sequences": ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"],
        "suffix": "",
        "half_eval": True,
        "seq_params": MOT20_SEQ_PARAMS,
        "default_params": {
            "a1": 10.0, "a2": 10.0, "wx": 0.3, "wy": 0.4,
            "vmax": 0.5, "max_age": 30, "high_score": 0.6, "conf_thresh": 0.4,
            "cmc": False,
        },
    },
    "DanceTrack": {
        "det_path": "det_results/dancetrack_yolox_x",
        "cam_path": "cam_para/DanceTrack",
        "gmc_path": "gmc/dancetrack",
        "out_path": "output/dancetrack",
        "gt_path": "dataset/dancetrack/val",
        "sequences": None,  # auto-detect
        "suffix": "",
        "half_eval": False,  # DanceTrack val uses full gt.txt (no val_half convention)
        "seq_params": DANCETRACK_SEQ_PARAMS,
        "default_params": {
            "a1": 34.0, "a2": 20.0, "wx": 5.0, "wy": 10.0,
            "vmax": 0.5, "max_age": 10, "high_score": 0.6, "conf_thresh": 0.3,
            "cmc": False,
        },
    },
}


def run_sequence(seq_name, dataset_cfg, use_hp=True):
    """Track one sequence with per-sequence tuned parameters."""
    suffix = dataset_cfg["suffix"]
    det_path = dataset_cfg["det_path"]
    cam_path = dataset_cfg["cam_path"]
    gmc_path = dataset_cfg["gmc_path"]
    out_path = dataset_cfg["out_path"]

    # Merge default params with per-sequence overrides
    params = dict(dataset_cfg["default_params"])
    seq_overrides = dataset_cfg["seq_params"].get(seq_name, {})
    params.update(seq_overrides)

    fps = params.get("fps", 20.0)
    use_cmc = params.get("cmc", False)

    eval_path = os.path.join(out_path, "val")
    save_path = os.path.join(eval_path, seq_name)
    os.makedirs(save_path, exist_ok=True)

    det_file = os.path.join(det_path, f"{seq_name}{suffix}.txt")
    cam_para = os.path.join(cam_path, f"{seq_name}{suffix}.txt")
    result_file = os.path.join(save_path, f"{seq_name}{suffix}.txt")

    if not os.path.exists(det_file):
        print(f"  SKIP {seq_name}: {det_file} not found")
        return False

    gmc_file = os.path.join(gmc_path, f"GMC-{seq_name}.txt")
    if not os.path.exists(gmc_file):
        gmc_file = None

    detector = Detector(False)
    detector.load(cam_para, det_file, gmc_file)

    a2 = params.get("a2", params["a1"])
    config = TrackerConfig(
        a1=params["a1"], a2=a2,
        wx=params["wx"], wy=params["wy"],
        vmax=params.get("vmax", 0.5), fps=fps,
        max_age=params["max_age"],
        high_score=params.get("high_score", 0.6),
        conf_thresh=params.get("conf_thresh", 0.5),
        cmc="ground_plane" if use_cmc and gmc_file else "none",
        dataset=seq_name.split("-")[0] if "-" in seq_name else "DanceTrack",
    )

    Track.reset_id_counter(1)
    KalmanTracker.count = 1
    tracker = build_tracker(config, detector)

    tracklets = {}
    with open(result_file, "w") as f:
        for frame_id in range(1, detector.seq_length + 1):
            dets = detector.get_dets(frame_id, config.conf_thresh)
            tracker.update(dets, frame_id)

            if use_hp:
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

        if use_hp:
            for frame_id in range(1, detector.seq_length + 1):
                for tid, tlet in tracklets.items():
                    if tlet['active'] and frame_id in tlet['boxes']:
                        box = tlet['boxes'][frame_id]
                        f.write(f"{frame_id},{tid},{box[0]:.1f},{box[1]:.1f},"
                                f"{box[2]:.1f},{box[3]:.1f},-1,-1,-1,-1\n")

    return True


def evaluate_dataset(dataset_name, dataset_cfg):
    """Evaluate using TrackEval."""
    from evaluation.evaluate import eval

    gt_path = dataset_cfg["gt_path"]
    out_path = dataset_cfg["out_path"]
    half_eval = dataset_cfg["half_eval"]
    exp_name = "val"

    seqmap = os.path.join(out_path, exp_name, "val_seqmap.txt")
    seqs = dataset_cfg["sequences"]
    if seqs is None:
        seqs = sorted([d for d in os.listdir(gt_path)
                       if os.path.isdir(os.path.join(gt_path, d))])

    with open(seqmap, "w") as f:
        f.write("name\n")
        for seq in seqs:
            f.write(f"{seq}\n")

    HOTA, IDF1, MOTA, AssA = eval(gt_path, out_path, seqmap, exp_name, 1, half_eval)
    return {"HOTA": HOTA, "IDF1": IDF1, "MOTA": MOTA, "AssA": AssA}


def benchmark(datasets, use_hp=True):
    """Run full benchmark on specified datasets."""
    results = {}

    for ds_name in datasets:
        if ds_name not in DATASET_CONFIGS:
            print(f"Unknown dataset: {ds_name}")
            continue

        cfg = DATASET_CONFIGS[ds_name]
        seqs = cfg["sequences"]
        if seqs is None:
            det_path = cfg["det_path"]
            seqs = sorted([os.path.splitext(f)[0].replace(cfg["suffix"], "")
                          for f in os.listdir(det_path) if f.endswith(".txt")])

        print(f"\n{'='*60}")
        print(f"  {ds_name} — {len(seqs)} sequences")
        print(f"{'='*60}")

        t0 = time.time()
        tracked = 0
        for seq in seqs:
            print(f"  Tracking {seq}...", end=" ", flush=True)
            ok = run_sequence(seq, cfg, use_hp=use_hp)
            if ok:
                tracked += 1
                print("done")

        # Post-process
        eval_path = os.path.join(cfg["out_path"], "val")
        for seq in seqs:
            seq_path = os.path.join(eval_path, seq)
            if os.path.isdir(seq_path):
                postprocess_directory(seq_path, eval_path, is_enable=True)

        elapsed = time.time() - t0
        print(f"\n  Tracked {tracked} sequences in {elapsed:.1f}s")

        # Evaluate
        gt_path = cfg["gt_path"]
        if os.path.exists(gt_path):
            print(f"  Evaluating...")
            try:
                metrics = evaluate_dataset(ds_name, cfg)
                results[ds_name] = metrics
                print(f"\n  {ds_name} Results:")
                print(f"    HOTA={metrics['HOTA']}, MOTA={metrics['MOTA']}, "
                      f"IDF1={metrics['IDF1']}, AssA={metrics['AssA']}")
            except Exception as e:
                print(f"  Evaluation failed: {e}")
                results[ds_name] = {"error": str(e)}
        else:
            print(f"  No GT at {gt_path} — skipping evaluation")

    # Summary
    print(f"\n{'='*60}")
    print("  BENCHMARK SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Dataset':<15} {'HOTA':>8} {'MOTA':>8} {'IDF1':>8} {'AssA':>8}")
    print(f"  {'-'*47}")
    for ds_name, m in results.items():
        if "error" in m:
            print(f"  {ds_name:<15} {'ERROR':>8}")
        else:
            print(f"  {ds_name:<15} {m['HOTA']:>8} {m['MOTA']:>8} {m['IDF1']:>8} {m['AssA']:>8}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MOT Benchmark")
    parser.add_argument("--datasets", nargs="+",
                        default=["MOT17", "MOT20", "DanceTrack"],
                        help="Datasets to benchmark")
    parser.add_argument("--no-hp", action="store_true", help="Disable head padding")
    args = parser.parse_args()

    benchmark(args.datasets, use_hp=not args.no_hp)
