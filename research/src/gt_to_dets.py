"""Convert GT annotations to detection format (perfect detections)."""
import os, sys, glob

def convert(gt_dir, out_dir, visibility_thresh=0.0):
    os.makedirs(out_dir, exist_ok=True)
    for seq_dir in sorted(glob.glob(os.path.join(gt_dir, "*"))):
        if not os.path.isdir(seq_dir):
            continue
        seq = os.path.basename(seq_dir)
        gt_file = os.path.join(seq_dir, "gt", "gt.txt")
        if not os.path.exists(gt_file):
            continue
        out_file = os.path.join(out_dir, f"{seq}.txt")
        with open(gt_file) as fin, open(out_file, "w") as fout:
            for line in fin:
                parts = line.strip().split(",")
                if len(parts) < 8:
                    continue
                frame = int(parts[0])
                # parts[6]=conf, parts[7]=class, parts[8]=visibility (if exists)
                cls = int(parts[7])
                if cls != 1:  # pedestrian class in MOT GT
                    continue
                conf = float(parts[6])
                if conf <= 0:
                    conf = 1.0
                vis = float(parts[8]) if len(parts) > 8 else 1.0
                if vis < visibility_thresh:
                    continue
                bb_left = float(parts[2])
                bb_top = float(parts[3])
                bb_width = float(parts[4])
                bb_height = float(parts[5])
                fout.write(f"{frame},{-1},{bb_left:.1f},{bb_top:.1f},{bb_width:.1f},{bb_height:.1f},{conf:.4f},0,-1,-1\n")
        n = sum(1 for _ in open(out_file))
        print(f"  {seq}: {n} dets")

if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.0)
