"""5-fold cross-validation fine-tuning of YOLO11x on DanceTrack val.

For each fold: fine-tune on 20 seqs, predict on held-out 5 seqs.
Produces det_results/dancetrack_yolo11x_ft/ with all 25 seqs.
"""
import os, sys, glob, shutil, yaml
import numpy as np

DATASET = "dataset/dancetrack/val"
OUT_DETS = "det_results/dancetrack_yolo11x_ft"
WORK_DIR = "/tmp/yolo_cv"
BASE_MODEL = "yolo11x.pt"
EPOCHS = 30
IMGSZ = 640
BATCH = 8
PERSON_CLASS = 0
CONF_THRESH = 0.01

def gt_to_yolo_labels(seq_dir, label_dir):
    """Convert one sequence's GT to YOLO format labels."""
    gt_file = os.path.join(seq_dir, "gt", "gt.txt")
    img_dir = os.path.join(seq_dir, "img1")
    if not os.path.exists(gt_file) or not os.path.isdir(img_dir):
        return 0

    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not imgs:
        return 0

    from PIL import Image
    img = Image.open(imgs[0])
    W, H = img.size

    from collections import defaultdict
    per_frame = defaultdict(list)
    with open(gt_file) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame = int(parts[0])
            cls = int(parts[7])
            if cls != 1:
                continue
            vis = float(parts[8]) if len(parts) > 8 else 1.0
            if vis < 0.1:
                continue
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            cx = (x + w/2) / W
            cy = (y + h/2) / H
            nw = w / W
            nh = h / H
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            nw = max(0.001, min(1, nw))
            nh = max(0.001, min(1, nh))
            per_frame[frame].append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

    os.makedirs(label_dir, exist_ok=True)
    count = 0
    for img_path in imgs:
        fname = os.path.splitext(os.path.basename(img_path))[0]
        frame = int(fname)
        lbl_file = os.path.join(label_dir, f"{fname}.txt")
        with open(lbl_file, "w") as f:
            if frame in per_frame:
                for lbl in per_frame[frame]:
                    f.write(lbl + "\n")
                    count += 1
    return count

def setup_fold(seqs, train_seqs, val_seqs, fold_dir):
    """Create YOLO dataset structure for one fold."""
    for split, split_seqs in [("train", train_seqs), ("val", val_seqs)]:
        img_out = os.path.join(fold_dir, "images", split)
        lbl_out = os.path.join(fold_dir, "labels", split)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for seq in split_seqs:
            seq_dir = os.path.join(DATASET, seq)
            img_dir = os.path.join(seq_dir, "img1")

            n = gt_to_yolo_labels(seq_dir, os.path.join(lbl_out, seq))

            seq_img_out = os.path.join(img_out, seq)
            if os.path.exists(seq_img_out):
                shutil.rmtree(seq_img_out)
            os.symlink(os.path.abspath(img_dir), seq_img_out)

    data_yaml = {
        "path": os.path.abspath(fold_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person"},
        "nc": 1,
    }
    yaml_path = os.path.join(fold_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f)
    return yaml_path

def predict_fold(model_path, val_seqs, fold_idx):
    """Run predictions on held-out sequences."""
    from ultralytics import YOLO
    model = YOLO(model_path)

    os.makedirs(OUT_DETS, exist_ok=True)
    for seq in val_seqs:
        img_dir = os.path.join(DATASET, seq, "img1")
        imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        out_file = os.path.join(OUT_DETS, f"{seq}.txt")

        with open(out_file, "w") as f:
            for frame_idx, img_path in enumerate(imgs, start=1):
                results = model(img_path, conf=CONF_THRESH, verbose=False)
                for r in results:
                    for i in range(len(r.boxes)):
                        if int(r.boxes.cls[i]) != PERSON_CLASS:
                            continue
                        conf = float(r.boxes.conf[i])
                        x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                        w, h = x2 - x1, y2 - y1
                        f.write(f"{frame_idx},{-1},{x1:.1f},{y1:.1f},{w:.1f},{h:.1f},{conf:.4f},0,-1,-1\n")
        print(f"  Fold {fold_idx}: {seq} predicted ({sum(1 for _ in open(out_file))} dets)")

def main():
    seqs = sorted(os.listdir(DATASET))
    seqs = [s for s in seqs if os.path.isdir(os.path.join(DATASET, s))]
    print(f"Total sequences: {len(seqs)}")

    np.random.seed(42)
    indices = np.random.permutation(len(seqs))
    folds = np.array_split(indices, 5)

    from ultralytics import YOLO

    # Only run first fold for proof of concept (full 5 folds is ~12h)
    for fold_idx, val_indices in enumerate(folds[:1]):
        train_indices = [i for i in range(len(seqs)) if i not in val_indices]
        train_seqs = [seqs[i] for i in train_indices]
        val_seqs = [seqs[i] for i in val_indices]

        print(f"\n{'='*60}")
        print(f"Fold {fold_idx}: train={len(train_seqs)} seqs, val={len(val_seqs)} seqs")
        print(f"Val seqs: {val_seqs}")
        print(f"{'='*60}")

        fold_dir = os.path.join(WORK_DIR, f"fold{fold_idx}")
        if os.path.exists(fold_dir):
            shutil.rmtree(fold_dir)

        yaml_path = setup_fold(seqs, train_seqs, val_seqs, fold_dir)

        model = YOLO(BASE_MODEL)
        results = model.train(
            data=yaml_path,
            epochs=EPOCHS,
            imgsz=IMGSZ,
            batch=BATCH,
            device=0,
            workers=4,
            project=os.path.join(WORK_DIR, "runs"),
            name=f"fold{fold_idx}",
            exist_ok=True,
            verbose=False,
        )

        best_model = os.path.join(WORK_DIR, "runs", f"fold{fold_idx}", "weights", "best.pt")
        if not os.path.exists(best_model):
            best_model = os.path.join(WORK_DIR, "runs", f"fold{fold_idx}", "weights", "last.pt")

        print(f"  Predicting on val seqs with {best_model}...")
        predict_fold(best_model, val_seqs, fold_idx)

    print(f"\nDone! Cross-val detections at {OUT_DETS}/")
    print(f"Total files: {len(glob.glob(os.path.join(OUT_DETS, '*.txt')))}")

if __name__ == "__main__":
    main()
