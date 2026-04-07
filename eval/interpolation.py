import numpy as np
import os
import glob
import shutil
import sys

def mkdir_if_missing(d):
    if not os.path.exists(d):
        os.makedirs(d)

def write_results_score(filename, results):
    save_format = '{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n'
    with open(filename, 'w') as f:
        for i in range(results.shape[0]):
            frame_data = results[i]
            frame_id = int(frame_data[0])
            track_id = int(frame_data[1])
            x1, y1, w, h = frame_data[2:6]
            score = frame_data[6]
            line = save_format.format(frame=frame_id, id=track_id, x1=x1, y1=y1, w=w, h=h, s=-1)
            f.write(line)


def dti(txt_path, save_path, n_min=25, n_dti=20):
    seq_txts = sorted(glob.glob(os.path.join(txt_path, '*.txt')))
    for seq_txt in seq_txts:
        seq_name = os.path.basename(seq_txt)
        seq_data = np.loadtxt(seq_txt, dtype=np.float64, delimiter=',')
        # Iterative merge: run merge_fragments multiple times to handle chains
        for _ in range(3):
            seq_data = merge_fragments(seq_data, max_gap=100, max_dist=250, max_h_ratio=0.18)
        from tracker.global_opt import optimize_global_assignment
        seq_data = optimize_global_assignment(seq_data, max_gap=150, max_dist=400, max_h_ratio=0.18)
        # Second round of merge after global opt finds new merge opportunities
        seq_data = merge_fragments(seq_data, max_gap=100, max_dist=250, max_h_ratio=0.15)
        # Remove short tracks (< 10 frames) — likely fragments or false positives
        track_ids_all = np.unique(seq_data[:, 1]).astype(int)
        for tid in track_ids_all:
            mask = seq_data[:, 1] == tid
            if np.sum(mask) < 25:
                seq_data = seq_data[~mask]
        min_id = int(np.min(seq_data[:, 1]))
        max_id = int(np.max(seq_data[:, 1]))
        seq_results = np.zeros((1, 10), dtype=np.float64)
        dti_results = np.zeros((1, 10), dtype=np.float64)
        for track_id in range(min_id, max_id + 1):
            index = (seq_data[:, 1] == track_id)
            tracklet = seq_data[index]
            tracklet_dti = tracklet
            if tracklet.shape[0] == 0:
                continue
            n_frame = tracklet.shape[0]
            n_conf = np.sum(tracklet[:, 6] > 0.5)
            if n_frame > n_min:
                frames = tracklet[:, 0]
                frames_dti = {}
                for i in range(0, n_frame):
                    right_frame = frames[i]
                    if i > 0:
                        left_frame = frames[i - 1]
                    else:
                        left_frame = frames[i]
                    # disconnected track interpolation
                    if 1 < right_frame - left_frame < n_dti:
                        num_bi = int(right_frame - left_frame - 1)
                        right_bbox = tracklet[i, 2:6]
                        left_bbox = tracklet[i - 1, 2:6]
                        for j in range(1, num_bi + 1):
                            curr_frame = j + left_frame
                            curr_bbox = (curr_frame - left_frame) * (right_bbox - left_bbox) / \
                                        (right_frame - left_frame) + left_bbox
                            frames_dti[curr_frame] = curr_bbox
                num_dti = len(frames_dti.keys())
                if num_dti > 0:
                    data_dti = np.zeros((num_dti, 10), dtype=np.float64)
                    for n in range(num_dti):
                        data_dti[n, 0] = list(frames_dti.keys())[n]
                        data_dti[n, 1] = track_id
                        data_dti[n, 2:6] = frames_dti[list(frames_dti.keys())[n]]
                        data_dti[n, 6:] = [1, -1, -1, -1]
                    tracklet_dti = np.vstack((tracklet, data_dti))
            if n_frame > n_min and num_dti > 0:
                dti_results = np.vstack((dti_results, data_dti))        
            seq_results = np.vstack((seq_results, tracklet_dti))
        save_seq_txt = os.path.join(save_path, seq_name)
        seq_results = seq_results[1:]
        seq_results = seq_results[seq_results[:, 0].argsort()]
        # GSI: Gaussian smoothing (sigma=0.5) on all bbox coordinates
        from scipy.ndimage import gaussian_filter1d
        track_ids_gsi = np.unique(seq_results[:, 1]).astype(int)
        for tid in track_ids_gsi:
            mask = seq_results[:, 1] == tid
            tracklet = seq_results[mask]
            if tracklet.shape[0] < 5:
                continue
            sorted_idx = np.argsort(tracklet[:, 0])
            indices = np.where(mask)[0][sorted_idx]
            for col in [2, 3, 4, 5]:
                vals = seq_results[indices, col].copy()
                smoothed = gaussian_filter1d(vals, sigma=0.5)
                seq_results[indices, col] = smoothed
        write_results_score(save_seq_txt, seq_results)

        # save_dti_txt = os.path.join(save_path, "dti.txt")
        # dti_results = dti_results[1:]
        # dti_results = dti_results[dti_results[:, 0].argsort()]
        # write_results_score(save_dti_txt, dti_results)


def merge_fragments(seq_data, max_gap=20, max_dist=100, max_h_ratio=0.15):
    """Merge track fragments that likely belong to the same person."""
    if seq_data.shape[0] == 0:
        return seq_data
    min_id = int(np.min(seq_data[:, 1]))
    max_id = int(np.max(seq_data[:, 1]))

    # Collect track info: last frame, last bbox, first frame, first bbox, height
    tracks = {}
    for track_id in range(min_id, max_id + 1):
        mask = seq_data[:, 1] == track_id
        tracklet = seq_data[mask]
        if tracklet.shape[0] < 5:
            continue
        frames = tracklet[:, 0]
        first_frame = int(np.min(frames))
        last_frame = int(np.max(frames))
        first_idx = np.argmin(frames)
        last_idx = np.argmax(frames)
        first_bbox = tracklet[first_idx, 2:6]
        last_bbox = tracklet[last_idx, 2:6]
        avg_h = np.mean(tracklet[:, 5])
        tracks[track_id] = {
            'first_frame': first_frame, 'last_frame': last_frame,
            'first_bbox': first_bbox, 'last_bbox': last_bbox,
            'avg_h': avg_h, 'n_frames': tracklet.shape[0]
        }

    # Build cost matrix for global optimal merge using Hungarian algorithm
    from scipy.optimize import linear_sum_assignment
    track_ids = sorted(tracks.keys(), key=lambda t: tracks[t]['last_frame'])

    # Identify potential end-tracks (sources) and start-tracks (targets)
    # For each pair, compute merge cost
    n = len(track_ids)
    BIG = 1e6
    cost = np.full((n, n), BIG)
    for i in range(n):
        tid_a = track_ids[i]
        ta = tracks[tid_a]
        for j in range(n):
            tid_b = track_ids[j]
            if tid_b == tid_a:
                continue
            tb = tracks[tid_b]
            gap = tb['first_frame'] - ta['last_frame']
            if gap < 1 or gap > max_gap:
                continue
            h_ratio = abs(ta['avg_h'] - tb['avg_h']) / max(ta['avg_h'], 1)
            if h_ratio > max_h_ratio:
                continue
            cx_a = ta['last_bbox'][0] + ta['last_bbox'][2] / 2
            cy_a = ta['last_bbox'][1] + ta['last_bbox'][3] / 2
            cx_b = tb['first_bbox'][0] + tb['first_bbox'][2] / 2
            cy_b = tb['first_bbox'][1] + tb['first_bbox'][3] / 2
            dist = np.sqrt((cx_a - cx_b)**2 + (cy_a - cy_b)**2)
            if dist < max_dist:
                cost[i, j] = dist + h_ratio * 100 + gap * 0.5

    # Run Hungarian
    row_ind, col_ind = linear_sum_assignment(cost)
    merges = {}
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < BIG:
            tid_a = track_ids[r]
            tid_b = track_ids[c]
            merges[tid_b] = tid_a

    # Apply merges
    if merges:
        for idx in range(seq_data.shape[0]):
            old_id = int(seq_data[idx, 1])
            if old_id in merges:
                seq_data[idx, 1] = merges[old_id]

    return seq_data


def interpolate(txt_path, save_path, n_min=3, n_dti=20, is_enable = True):
    mkdir_if_missing(txt_path)
    mkdir_if_missing(save_path)
    if is_enable:
        dti(txt_path, save_path, n_min, n_dti)
    else:
        #拷贝txt_path下的文件到save_path
        for file in os.listdir(txt_path):
            if file.endswith(".txt"):
                shutil.copy(os.path.join(txt_path,file),os.path.join(save_path,file))


if __name__ == '__main__':
    txt_path = sys.argv[1] #'E:/datasets/DanceTrack/val/dancetrack0007/eval/raw'
    save_path = sys.argv[2] #'E:/datasets/DanceTrack/val/dancetrack0007/eval'
    n_min = int(sys.argv[3])
    n_dti = int(sys.argv[4])
    
    mkdir_if_missing(txt_path)
    mkdir_if_missing(save_path)
    dti(txt_path, save_path, n_min, n_dti)
