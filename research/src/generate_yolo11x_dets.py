"""Generate YOLO11x detections for DanceTrack val in MOT format."""
import os
import sys
import glob
from pathlib import Path
from ultralytics import YOLO

DATASET_DIR = "dataset/dancetrack/val"
OUTPUT_DIR = "det_results/dancetrack_yolo11x"
MODEL = "yolo11x.pt"
CONF_THRESH = 0.01
PERSON_CLASS = 0

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = YOLO(MODEL)

    seqs = sorted([d for d in os.listdir(DATASET_DIR)
                   if os.path.isdir(os.path.join(DATASET_DIR, d))])
    print(f"Processing {len(seqs)} sequences...")

    for seq in seqs:
        img_dir = os.path.join(DATASET_DIR, seq, "img1")
        if not os.path.isdir(img_dir):
            print(f"  SKIP {seq}: no img1/")
            continue

        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        out_file = os.path.join(OUTPUT_DIR, f"{seq}.txt")

        with open(out_file, "w") as f:
            for frame_idx, img_path in enumerate(imgs, start=1):
                results = model(img_path, conf=CONF_THRESH, verbose=False)
                for r in results:
                    boxes = r.boxes
                    for i in range(len(boxes)):
                        cls = int(boxes.cls[i])
                        if cls != PERSON_CLASS:
                            continue
                        conf = float(boxes.conf[i])
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        w, h = x2 - x1, y2 - y1
                        f.write(f"{frame_idx},{-1},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.4f},-1,-1,-1\n")

        n_dets = sum(1 for _ in open(out_file))
        print(f"  {seq}: {len(imgs)} frames, {n_dets} dets -> {out_file}")

    print("Done.")

if __name__ == "__main__":
    main()
