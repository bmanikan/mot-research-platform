"""Generate YOLO11x detections for DanceTrack val in UCMCTrack CSV format.

Output format: frame_id, det_id, bb_left, bb_top, bb_width, bb_height, confidence, class, -1, -1
Only class 0 (person) detections are saved.
"""

import os
import glob
from ultralytics import YOLO

DATASET_PATH = "dataset/dancetrack/val"
OUTPUT_PATH = "det_results/dancetrack"
MODEL = "yolo11x.pt"
CONF_THRESH = 0.1  # Low threshold, tracker will filter further
IMG_SIZE = 1920

def main():
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    model = YOLO(MODEL)

    seq_dirs = sorted(glob.glob(os.path.join(DATASET_PATH, "dancetrack*")))
    print(f"Found {len(seq_dirs)} sequences")

    for seq_dir in seq_dirs:
        seq_name = os.path.basename(seq_dir)
        img_dir = os.path.join(seq_dir, "img1")
        if not os.path.isdir(img_dir):
            print(f"Skipping {seq_name}: no img1 directory")
            continue

        images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if not images:
            images = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        if not images:
            print(f"Skipping {seq_name}: no images found")
            continue

        print(f"Processing {seq_name} ({len(images)} frames)...")
        out_file = os.path.join(OUTPUT_PATH, f"{seq_name}.txt")

        with open(out_file, "w") as f:
            for img_path in images:
                # Extract frame ID from filename (e.g., 00000001.jpg -> 1)
                fname = os.path.basename(img_path)
                frame_id = int(os.path.splitext(fname)[0])

                results = model(img_path, imgsz=IMG_SIZE, conf=CONF_THRESH, verbose=False)

                det_id = 1
                for r in results:
                    boxes = r.boxes
                    for i in range(len(boxes)):
                        cls = int(boxes.cls[i].item())
                        if cls != 0:  # Only person class
                            continue
                        conf = boxes.conf[i].item()
                        x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                        bb_left = x1
                        bb_top = y1
                        bb_width = x2 - x1
                        bb_height = y2 - y1
                        f.write(f"{frame_id},{det_id},{bb_left:.1f},{bb_top:.1f},{bb_width:.1f},{bb_height:.1f},{conf:.4f},0,-1,-1\n")
                        det_id += 1

        print(f"  Saved {out_file}")

    print("Done!")

if __name__ == "__main__":
    main()
