"""Convert DiffMOT per-frame YOLOX detections to UCMCTrack single-file format.

Input format (per-frame txt):  class_id, x1, y1, w, h, confidence
Output format (per-seq txt):   frame_id, det_id, x1, y1, w, h, confidence, class, -1, -1
"""
import os
import glob

SRC_DIR = "/tmp/DanceTrack/detections_yolox_x/val"
DST_DIR = "det_results/dancetrack_yolox_x"

os.makedirs(DST_DIR, exist_ok=True)

seq_dirs = sorted(glob.glob(os.path.join(SRC_DIR, "dancetrack*")))
print(f"Converting {len(seq_dirs)} sequences...")

for seq_dir in seq_dirs:
    seq_name = os.path.basename(seq_dir)
    frame_files = sorted(glob.glob(os.path.join(seq_dir, "*.txt")))

    out_file = os.path.join(DST_DIR, f"{seq_name}.txt")
    with open(out_file, "w") as fout:
        for local_idx, frame_file in enumerate(frame_files, start=1):
            frame_id = local_idx  # Use 1-based local frame numbering
            with open(frame_file, "r") as fin:
                det_id = 1
                for line in fin:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    cls_id = int(parts[0])
                    x1 = float(parts[1])
                    y1 = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    conf = float(parts[5])
                    # class 1 in YOLOX = person, map to 0 for UCMCTrack
                    fout.write(f"{frame_id},{det_id},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.4f},0,-1,-1\n")
                    det_id += 1

    num_lines = sum(1 for _ in open(out_file))
    print(f"  {seq_name}: {len(frame_files)} frames, {num_lines} detections")

print("Done!")
