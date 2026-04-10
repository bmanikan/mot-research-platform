"""
MeKF Training Pipeline.

Trains the Memory-Enhanced Kalman Filter on DanceTrack ground-truth
trajectories. The training loop runs the full differentiable KF
(predict -> update) over sliding windows extracted from GT tracks.

Usage:
    python -m tracker.mekf_train                     # train with defaults
    python -m tracker.mekf_train --epochs 300 --lr 1e-4 --hidden 64

Data layout expected:
    dataset/dancetrack/train/train1/dancetrack*/gt/gt.txt
    dataset/dancetrack/train/train2/dancetrack*/gt/gt.txt

GT format (MOTChallenge):
    frame, id, bb_left, bb_top, bb_width, bb_height, conf, class, visibility
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Resolve project root so we can import tracker modules
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from algorithms.memosort.mekf_model import MeKF


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def load_gt_trajectories(gt_dirs, min_track_len=5):
    """Load all GT trajectories from a list of sequence directories.

    Args:
        gt_dirs: list of paths like ".../dancetrack0001"
        min_track_len: discard tracks shorter than this

    Returns:
        List of numpy arrays, each (T_i, 5) with columns [frame, cx, cy, w, h].
        Sorted by frame within each track.
    """
    trajectories = []
    for seq_dir in sorted(gt_dirs):
        gt_file = os.path.join(seq_dir, 'gt', 'gt.txt')
        if not os.path.exists(gt_file):
            continue
        gt = np.loadtxt(gt_file, delimiter=',')
        if gt.ndim == 1:
            gt = gt.reshape(1, -1)

        track_ids = np.unique(gt[:, 1]).astype(int)
        for tid in track_ids:
            mask = gt[:, 1] == tid
            tracklet = gt[mask]
            if len(tracklet) < min_track_len:
                continue

            # Sort by frame
            order = np.argsort(tracklet[:, 0])
            tracklet = tracklet[order]

            frames = tracklet[:, 0]
            bb_left = tracklet[:, 2]
            bb_top = tracklet[:, 3]
            bb_w = tracklet[:, 4]
            bb_h = tracklet[:, 5]

            cx = bb_left + bb_w / 2.0
            cy = bb_top + bb_h / 2.0

            traj = np.stack([frames, cx, cy, bb_w, bb_h], axis=1)  # (T, 5)
            trajectories.append(traj)

    return trajectories


def build_sliding_windows(trajectories, window_len=30, stride=5,
                          max_gap=3):
    """Extract fixed-length sliding windows from trajectories.

    Handles missing frames: if the gap between consecutive GT frames is
    <= max_gap, we linearly interpolate. Larger gaps cause a window break.

    Args:
        trajectories: list of (T_i, 5) arrays [frame, cx, cy, w, h]
        window_len: number of frames per training window
        stride: sliding stride
        max_gap: max allowed frame gap before splitting

    Returns:
        windows: (N, window_len, 4)  -- bbox sequences [cx, cy, w, h]
        masks:   (N, window_len)     -- True where bbox is real (not interpolated)
    """
    windows = []
    masks = []

    for traj in trajectories:
        # Interpolate to fill small gaps
        frames = traj[:, 0].astype(int)
        bboxes = traj[:, 1:]  # (T, 4) -- cx, cy, w, h

        # Find segments with no gap > max_gap
        segments = []
        seg_start = 0
        for i in range(1, len(frames)):
            if frames[i] - frames[i - 1] > max_gap:
                segments.append((seg_start, i))
                seg_start = i
        segments.append((seg_start, len(frames)))

        for seg_start_idx, seg_end_idx in segments:
            seg_frames = frames[seg_start_idx:seg_end_idx]
            seg_bboxes = bboxes[seg_start_idx:seg_end_idx]

            if len(seg_frames) < 2:
                continue

            # Create dense frame array (interpolating small gaps)
            f_min, f_max = seg_frames[0], seg_frames[-1]
            dense_frames = np.arange(f_min, f_max + 1)
            dense_bboxes = np.zeros((len(dense_frames), 4), dtype=np.float32)
            dense_mask = np.zeros(len(dense_frames), dtype=bool)

            # Fill in observed frames
            for i, f in enumerate(seg_frames):
                idx = f - f_min
                dense_bboxes[idx] = seg_bboxes[i]
                dense_mask[idx] = True

            # Linear interpolation for missing interior frames
            for col in range(4):
                observed_idx = np.where(dense_mask)[0]
                if len(observed_idx) < 2:
                    continue
                dense_bboxes[:, col] = np.interp(
                    np.arange(len(dense_frames)),
                    observed_idx,
                    dense_bboxes[observed_idx, col]
                )

            # Extract sliding windows
            n_dense = len(dense_frames)
            if n_dense < window_len:
                continue

            for start in range(0, n_dense - window_len + 1, stride):
                w = dense_bboxes[start:start + window_len]
                m = dense_mask[start:start + window_len]
                windows.append(w)
                masks.append(m)

    if len(windows) == 0:
        return np.zeros((0, window_len, 4), dtype=np.float32), \
               np.zeros((0, window_len), dtype=bool)

    return np.array(windows, dtype=np.float32), np.array(masks)


class TrajectoryDataset(Dataset):
    """PyTorch dataset wrapping sliding windows of bbox sequences."""

    def __init__(self, windows, masks, normalize=True):
        """
        Args:
            windows: (N, T, 4)  raw bbox values
            masks:   (N, T) bool
            normalize: if True, z-score normalize per-feature
        """
        self.raw_windows = windows
        self.masks = masks
        self.normalize = normalize

        if normalize and len(windows) > 0:
            # Compute mean/std from observed entries only
            all_obs = windows[masks]  # (M, 4)
            self.mean = all_obs.mean(axis=0)  # (4,)
            self.std = all_obs.std(axis=0) + 1e-6
        else:
            self.mean = np.zeros(4, dtype=np.float32)
            self.std = np.ones(4, dtype=np.float32)

        # Normalize
        self.windows = (windows - self.mean) / self.std

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return (torch.from_numpy(self.windows[idx]),    # (T, 4)
                torch.from_numpy(self.masks[idx]))       # (T,)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_mekf(args):
    """Main training routine."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ----- Load data -----
    gt_dirs = []
    for split in ['train1', 'train2']:
        pattern = os.path.join(args.data_root, 'train', split, 'dancetrack*')
        gt_dirs.extend(glob.glob(pattern))
    # Also add val data if requested (for more training data)
    if args.use_val:
        pattern = os.path.join(args.data_root, 'val', 'dancetrack*')
        gt_dirs.extend(glob.glob(pattern))

    if len(gt_dirs) == 0:
        print(f"ERROR: No GT directories found under {args.data_root}")
        print("Expected: dataset/dancetrack/train/train1/dancetrack*/gt/gt.txt")
        sys.exit(1)

    print(f"Loading GT from {len(gt_dirs)} sequences...")
    trajectories = load_gt_trajectories(gt_dirs, min_track_len=args.min_track_len)
    print(f"  {len(trajectories)} tracks loaded")

    track_lens = [len(t) for t in trajectories]
    print(f"  Track lengths: min={min(track_lens)}, max={max(track_lens)}, "
          f"mean={np.mean(track_lens):.1f}, median={np.median(track_lens):.1f}")

    # ----- Build dataset -----
    windows, masks = build_sliding_windows(
        trajectories, window_len=args.window_len,
        stride=args.stride, max_gap=args.max_gap
    )
    print(f"  {len(windows)} training windows (T={args.window_len}, stride={args.stride})")

    if len(windows) == 0:
        print("ERROR: No training windows produced. Check data paths and window_len.")
        sys.exit(1)

    dataset = TrajectoryDataset(windows, masks, normalize=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=2, pin_memory=True, drop_last=True)

    # ----- Model -----
    model = MeKF(
        hidden_size=args.hidden_size,
        mlp_hidden=args.mlp_hidden,
        state_size=4,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  MeKF parameters: {n_params:,}")

    # ----- Optimiser -----
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs,
                                                            eta_min=args.lr * 0.01)

    # ----- Training loop -----
    best_loss = float('inf')
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_pred_loss = 0.0
        epoch_innov_loss = 0.0
        epoch_total = 0.0
        n_batch = 0

        t0 = time.time()
        for obs_batch, mask_batch in loader:
            obs_batch = obs_batch.to(device)    # (B, T, 4)
            mask_batch = mask_batch.to(device)  # (B, T)

            # Forward pass: get one-step-ahead predictions and posteriors
            predictions, posteriors = model(obs_batch, mask_batch)

            # --- Loss 1: Prediction error (MSE between prediction and observation) ---
            # predictions[:, t, :] should match observations[:, t, :] for t >= 1
            pred_target = obs_batch[:, 1:, :]          # (B, T-1, 4)
            pred_output = predictions[:, 1:, :]        # (B, T-1, 4)
            pred_mask = mask_batch[:, 1:].unsqueeze(2)  # (B, T-1, 1)

            pred_err = (pred_output - pred_target) ** 2  # (B, T-1, 4)
            pred_loss = (pred_err * pred_mask).sum() / (pred_mask.sum() * 4 + 1e-8)

            # --- Loss 2: Innovation consistency (posterior should be close to observation) ---
            post_target = obs_batch[:, 1:, :]
            post_output = posteriors[:, 1:, :]
            innov_err = (post_output - post_target) ** 2
            innov_loss = (innov_err * pred_mask).sum() / (pred_mask.sum() * 4 + 1e-8)

            # Combined loss
            loss = pred_loss + args.innov_weight * innov_loss

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_pred_loss += pred_loss.item()
            epoch_innov_loss += innov_loss.item()
            epoch_total += loss.item()
            n_batch += 1

        scheduler.step()

        avg_pred = epoch_pred_loss / max(n_batch, 1)
        avg_innov = epoch_innov_loss / max(n_batch, 1)
        avg_total = epoch_total / max(n_batch, 1)
        elapsed = time.time() - t0

        if epoch % 10 == 0 or epoch <= 5:
            print(f"Epoch {epoch:4d}/{args.epochs}  "
                  f"pred={avg_pred:.6f}  innov={avg_innov:.6f}  "
                  f"total={avg_total:.6f}  lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"({elapsed:.1f}s)")

        # Early stopping / best model saving
        if avg_total < best_loss:
            best_loss = avg_total
            patience_counter = 0
            # Save best model
            save_dict = {
                'model': model.state_dict(),
                'hidden_size': args.hidden_size,
                'mlp_hidden': args.mlp_hidden,
                'state_size': 4,
                'mean': dataset.mean.tolist(),
                'std': dataset.std.tolist(),
                'epoch': epoch,
                'loss': best_loss,
                'window_len': args.window_len,
            }
            torch.save(save_dict, args.save_path)
        else:
            patience_counter += 1

        if args.patience > 0 and patience_counter >= args.patience:
            print(f"Early stopping at epoch {epoch} (patience={args.patience})")
            break

    print(f"\nTraining complete. Best loss: {best_loss:.6f}")
    print(f"Model saved to: {args.save_path}")

    # ----- Quick evaluation: sample predictions -----
    model.eval()
    with torch.no_grad():
        sample_obs, sample_mask = dataset[0]
        sample_obs = sample_obs.unsqueeze(0).to(device)
        sample_mask = sample_mask.unsqueeze(0).to(device)
        preds, posts = model(sample_obs, sample_mask)

        # Denormalize for display
        mean_t = torch.tensor(dataset.mean, device=device)
        std_t = torch.tensor(dataset.std, device=device)
        obs_real = sample_obs[0] * std_t + mean_t
        pred_real = preds[0] * std_t + mean_t

        print("\nSample predictions (first 5 steps):")
        for t in range(1, min(6, args.window_len)):
            obs = obs_real[t].cpu().numpy()
            pred = pred_real[t].cpu().numpy()
            err = np.abs(obs - pred)
            print(f"  t={t}: obs=[{obs[0]:.1f},{obs[1]:.1f},{obs[2]:.1f},{obs[3]:.1f}]  "
                  f"pred=[{pred[0]:.1f},{pred[1]:.1f},{pred[2]:.1f},{pred[3]:.1f}]  "
                  f"err=[{err[0]:.1f},{err[1]:.1f},{err[2]:.1f},{err[3]:.1f}]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Train MeKF on DanceTrack GT')
    parser.add_argument('--data-root', type=str,
                        default=os.path.join(PROJECT_ROOT, 'dataset', 'dancetrack'),
                        help='Path to dataset/dancetrack/')
    parser.add_argument('--save-path', type=str,
                        default=os.path.join(PROJECT_ROOT, 'weights', 'mekf_weights.pth'),
                        help='Where to save trained model')
    parser.add_argument('--hidden-size', type=int, default=64,
                        help='LSTM hidden size')
    parser.add_argument('--mlp-hidden', type=int, default=64,
                        help='MLP hidden layer size')
    parser.add_argument('--window-len', type=int, default=30,
                        help='Training window length (frames)')
    parser.add_argument('--stride', type=int, default=5,
                        help='Sliding window stride')
    parser.add_argument('--max-gap', type=int, default=3,
                        help='Max frame gap before splitting trajectory')
    parser.add_argument('--min-track-len', type=int, default=10,
                        help='Minimum GT track length to include')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--innov-weight', type=float, default=0.1,
                        help='Weight for innovation consistency loss')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience (0 = disabled)')
    parser.add_argument('--use-val', action='store_true',
                        help='Also use validation set for training')
    args = parser.parse_args()

    train_mekf(args)


if __name__ == '__main__':
    main()
