"""Re-predict DT val with fine-tuned YOLO11x at higher resolution."""
import os, glob
from ultralytics import YOLO

MODEL = "/tmp/yolo_full/runs/ft_full/weights/best.pt"
VAL_DIR = "dataset/dancetrack/val"
OUT = "det_results/dancetrack_yolo11x_ft_1280"
os.makedirs(OUT, exist_ok=True)

model = YOLO(MODEL)

for seq in sorted(os.listdir(VAL_DIR)):
    img_dir = os.path.join(VAL_DIR, seq, "img1")
    if not os.path.isdir(img_dir):
        continue
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    out_file = os.path.join(OUT, f"{seq}.txt")
    with open(out_file, "w") as f:
        for frame_idx, img_path in enumerate(imgs, start=1):
            results = model(img_path, conf=0.01, imgsz=1280, verbose=False)
            for r in results:
                for i in range(len(r.boxes)):
                    if int(r.boxes.cls[i]) != 0:
                        continue
                    conf = float(r.boxes.conf[i])
                    x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                    w, h = x2 - x1, y2 - y1
                    f.write(f"{frame_idx},{-1},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.4f},0,-1,-1\n")
    print(f"  {seq}: {sum(1 for _ in open(out_file))} dets")
print("Done.")
