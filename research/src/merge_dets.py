"""Merge two detection files with NMS deduplication."""
import sys
import numpy as np
from collections import defaultdict

def iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0]+box1[2], box2[0]+box2[2])
    y2 = min(box1[1]+box1[3], box2[1]+box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    a1 = box1[2] * box1[3]
    a2 = box2[2] * box2[3]
    return inter / max(a1+a2-inter, 1e-6)

def nms_merge(dets, iou_thresh=0.5):
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d[4], reverse=True)
    keep = []
    for d in dets:
        dup = False
        for k in keep:
            if iou(d[:4], k[:4]) > iou_thresh:
                dup = True
                break
        if not dup:
            keep.append(d)
    return keep

def merge_files(file1, file2, outfile, iou_thresh=0.5):
    per_frame = defaultdict(list)
    for fname in [file1, file2]:
        with open(fname) as f:
            for line in f:
                parts = line.strip().split(',')
                frame = int(parts[0])
                bb = [float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])]
                conf = float(parts[6])
                per_frame[frame].append(bb + [conf])

    with open(outfile, 'w') as f:
        for frame in sorted(per_frame.keys()):
            merged = nms_merge(per_frame[frame], iou_thresh)
            for i, d in enumerate(merged):
                f.write(f"{frame},{i+1},{d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.1f},{d[4]:.4f},0,-1,-1\n")

if __name__ == "__main__":
    merge_files(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv)>4 else 0.5)
