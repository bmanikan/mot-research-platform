"""Fine-tune YOLO11x on FULL DanceTrack train (40 seqs) and predict on val (25 seqs).

No cross-val needed — train on real train split, predict on val. Clean.
"""
import os, sys, glob, shutil, yaml
import numpy as np
from PIL import Image
from collections import defaultdict

TRAIN_DIR = "/tmp/dt_train/extracted"  # should contain train1/, train2/ or nested seq dirs
VAL_DIR = "dataset/dancetrack/val"
OUT_DETS = "det_results/dancetrack_yolo11x_ft_full"
WORK_DIR = "/tmp/yolo_full"
BASE_MODEL = "yolo11x.pt"
EPOCHS = 15
IMGSZ = 640
BATCH = 8
CONF_THRESH = 0.01

def find_seq_dirs(root):
    """Return list of (seq_name, seq_dir) for all DT sequences under root."""
    out = []
    for d in glob.glob(os.path.join(root, "**"), recursive=True):
        if os.path.isdir(d) and os.path.basename(d).startswith("dancetrack") and os.path.isdir(os.path.join(d, "img1")):
            out.append((os.path.basename(d), d))
    return sorted(set(out))

def gt_to_yolo_labels(seq_dir, label_dir):
    gt_file = os.path.join(seq_dir, "gt", "gt.txt")
    img_dir = os.path.join(seq_dir, "img1")
    if not os.path.exists(gt_file) or not os.path.isdir(img_dir):
        return 0
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not imgs:
        return 0
    img = Image.open(imgs[0])
    W, H = img.size

    per_frame = defaultdict(list)
    with open(gt_file) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame = int(parts[0])
            try:
                cls = int(parts[7])
            except Exception:
                cls = 1
            if cls != 1:
                continue
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if vis < 0.1:
                continue
            x, y, w, h = map(float, parts[2:6])
            cx = (x + w/2) / W
            cy = (y + h/2) / H
            nw = w / W
            nh = h / H
            cx = max(0, min(1, cx)); cy = max(0, min(1, cy))
            nw = max(0.001, min(1, nw)); nh = max(0.001, min(1, nh))
            per_frame[frame].append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    os.makedirs(label_dir, exist_ok=True)
    count = 0
    for img_path in imgs:
        fname = os.path.splitext(os.path.basename(img_path))[0]
        frame = int(fname)
        with open(os.path.join(label_dir, f"{fname}.txt"), "w") as f:
            for lbl in per_frame.get(frame, []):
                f.write(lbl + "\n"); count += 1
    return count

def setup_dataset():
    """Build flat images/train, images/val, labels/train, labels/val for YOLO."""
    for split in ["train", "val"]:
        img_d = os.path.join(WORK_DIR, "images", split)
        lbl_d = os.path.join(WORK_DIR, "labels", split)
        os.makedirs(img_d, exist_ok=True); os.makedirs(lbl_d, exist_ok=True)

    print("Scanning train dir...")
    train_seqs = find_seq_dirs(TRAIN_DIR)
    print(f"  Found {len(train_seqs)} train seqs")
    for seq, seq_dir in train_seqs:
        seq_img = os.path.join(WORK_DIR, "images", "train", seq)
        seq_lbl = os.path.join(WORK_DIR, "labels", "train", seq)
        if os.path.exists(seq_img): shutil.rmtree(seq_img)
        os.symlink(os.path.abspath(os.path.join(seq_dir, "img1")), seq_img)
        n = gt_to_yolo_labels(seq_dir, seq_lbl)
        print(f"  train {seq}: {n} labels")

    print("Scanning val dir...")
    val_seqs = find_seq_dirs(VAL_DIR)
    print(f"  Found {len(val_seqs)} val seqs")
    for seq, seq_dir in val_seqs:
        seq_img = os.path.join(WORK_DIR, "images", "val", seq)
        seq_lbl = os.path.join(WORK_DIR, "labels", "val", seq)
        if os.path.exists(seq_img): shutil.rmtree(seq_img)
        os.symlink(os.path.abspath(os.path.join(seq_dir, "img1")), seq_img)
        n = gt_to_yolo_labels(seq_dir, seq_lbl)

    data_yaml = {
        "path": os.path.abspath(WORK_DIR),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person"},
        "nc": 1,
    }
    yaml_path = os.path.join(WORK_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f)
    return yaml_path, val_seqs

def predict_val(model_path, val_seqs):
    from ultralytics import YOLO
    model = YOLO(model_path)
    os.makedirs(OUT_DETS, exist_ok=True)
    for seq, seq_dir in val_seqs:
        img_dir = os.path.join(seq_dir, "img1")
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        out_file = os.path.join(OUT_DETS, f"{seq}.txt")
        with open(out_file, "w") as f:
            for frame_idx, img_path in enumerate(imgs, start=1):
                results = model(img_path, conf=CONF_THRESH, verbose=False)
                for r in results:
                    for i in range(len(r.boxes)):
                        if int(r.boxes.cls[i]) != 0:
                            continue
                        conf = float(r.boxes.conf[i])
                        x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                        w_, h_ = x2 - x1, y2 - y1
                        f.write(f"{frame_idx},{-1},{x1:.1f},{y1:.1f},{w_:.1f},{h_:.1f},{conf:.4f},0,-1,-1\n")
        print(f"  {seq}: {sum(1 for _ in open(out_file))} dets")

def main():
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    yaml_path, val_seqs = setup_dataset()

    from ultralytics import YOLO
    model = YOLO(BASE_MODEL)
    model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        workers=4,
        project=os.path.join(WORK_DIR, "runs"),
        name="ft_full",
        exist_ok=True,
        verbose=False,
    )
    best = os.path.join(WORK_DIR, "runs", "ft_full", "weights", "best.pt")
    if not os.path.exists(best):
        best = os.path.join(WORK_DIR, "runs", "ft_full", "weights", "last.pt")
    print(f"Predicting on {len(val_seqs)} val seqs...")
    predict_val(best, val_seqs)
    print("Done!")

if __name__ == "__main__":
    main()
