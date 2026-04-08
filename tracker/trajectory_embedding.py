"""
Trajectory Contrastive Embedding — Motion-Only Identity Features.

Maps bbox trajectory sequences to embedding vectors where:
- Same-person trajectories → similar embeddings
- Different-person trajectories → dissimilar embeddings

This is "motion-only ReID" — extracting identity from coordinate patterns,
not from pixel appearance.

Architecture: 1D-CNN over (N, 4) normalized delta sequences → 128-dim embedding.
Training: InfoNCE contrastive loss on DanceTrack GT trajectories.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import glob
from collections import defaultdict


# ============================================================
# Encoder Architectures
# ============================================================

class CNNTrajectoryEncoder(nn.Module):
    """1D-CNN that maps (N, 4) trajectory to 128-dim embedding."""

    def __init__(self, input_dim=4, embed_dim=128, seq_len=30):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(128, embed_dim),
        )

    def forward(self, x):
        """x: (batch, seq_len, input_dim) → (batch, embed_dim)"""
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_len)
        x = self.conv(x).squeeze(-1)  # (batch, 128)
        x = self.head(x)
        return F.normalize(x, dim=-1)  # L2 normalize


class TransformerTrajectoryEncoder(nn.Module):
    """Transformer that maps (N, 4) trajectory to 128-dim embedding."""

    def __init__(self, input_dim=4, embed_dim=128, seq_len=30,
                 d_model=128, nhead=4, num_layers=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_enc = nn.Parameter(torch.randn(1, seq_len + 1, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, embed_dim)

    def forward(self, x):
        """x: (batch, seq_len, input_dim) → (batch, embed_dim)"""
        batch = x.shape[0]
        x = self.input_proj(x)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_enc[:, :x.size(1), :]
        x = self.transformer(x)
        cls_out = x[:, 0]  # CLS token output
        return F.normalize(self.head(cls_out), dim=-1)


# ============================================================
# Contrastive Loss
# ============================================================

def info_nce_loss(embeddings, labels, temperature=0.07):
    """
    InfoNCE contrastive loss.

    embeddings: (batch, embed_dim) L2-normalized
    labels: (batch,) integer track IDs — same ID = positive pair
    temperature: softmax temperature
    """
    sim = torch.mm(embeddings, embeddings.t()) / temperature
    batch = sim.size(0)

    # Positive mask: same track ID
    label_mat = labels.unsqueeze(0) == labels.unsqueeze(1)  # (batch, batch)
    label_mat.fill_diagonal_(False)  # exclude self

    # For each anchor, InfoNCE over all positives vs all negatives
    loss = 0.0
    count = 0
    for i in range(batch):
        pos_mask = label_mat[i]
        if pos_mask.sum() == 0:
            continue
        # Numerator: log-sum-exp of positives
        neg_mask = ~label_mat[i]
        neg_mask[i] = False  # exclude self

        pos_sim = sim[i][pos_mask]
        neg_sim = sim[i][neg_mask]

        # For each positive, compute InfoNCE
        for p in range(pos_sim.size(0)):
            logit_pos = pos_sim[p].unsqueeze(0)
            logits = torch.cat([logit_pos, neg_sim], dim=0)
            loss += -F.log_softmax(logits, dim=0)[0]
            count += 1

    return loss / max(count, 1)


# ============================================================
# Dataset
# ============================================================

def extract_trajectory_windows(gt_path, window_len=30, stride=10, min_track_len=50):
    """
    Extract trajectory windows from GT for contrastive training.

    Features per frame (8-dim):
    - Normalized absolute position: [cx/img_w, cy/img_h] — WHERE the dancer is
    - Normalized size: [w/img_w, h/img_h] — HOW BIG the dancer is
    - Normalized velocity: [dcx/w, dcy/h] — HOW the dancer moves
    - Normalized size change: [dw/w, dh/h] — HOW size changes

    The absolute position is critical — it's where identity lives.
    Dancers at different spatial locations are different people even
    if their motion patterns are identical.

    Returns:
        windows: list of (track_id, seq_name, window) where window is (N, 8)
        track_map: dict mapping (seq_name, gt_track_id) to unique global ID
    """
    windows = []
    track_map = {}
    global_id = 0

    # Approximate image size for normalization (DanceTrack is 1920x1080)
    img_w, img_h = 1920.0, 1080.0

    for seq_dir in sorted(glob.glob(os.path.join(gt_path, 'dancetrack*'))):
        seq_name = os.path.basename(seq_dir)
        gt_file = os.path.join(seq_dir, 'gt', 'gt.txt')
        if not os.path.exists(gt_file):
            continue

        gt = np.loadtxt(gt_file, delimiter=',')
        track_ids = np.unique(gt[:, 1]).astype(int)

        for tid in track_ids:
            mask = gt[:, 1] == tid
            tracklet = gt[mask]
            if tracklet.shape[0] < min_track_len:
                continue

            sorted_idx = np.argsort(tracklet[:, 0])
            tracklet = tracklet[sorted_idx]

            bboxes = tracklet[:, 2:6]
            cx = bboxes[:, 0] + bboxes[:, 2] / 2
            cy = bboxes[:, 1] + bboxes[:, 3] / 2
            w = bboxes[:, 2]
            h = bboxes[:, 3]

            # 8-dim features per frame (using frame i and delta from i-1 to i)
            # For frame 0, delta is 0
            dcx = np.zeros_like(cx)
            dcy = np.zeros_like(cy)
            dw = np.zeros_like(w)
            dh = np.zeros_like(h)
            dcx[1:] = np.diff(cx) / np.maximum(w[:-1], 1)
            dcy[1:] = np.diff(cy) / np.maximum(h[:-1], 1)
            dw[1:] = np.diff(w) / np.maximum(w[:-1], 1)
            dh[1:] = np.diff(h) / np.maximum(h[:-1], 1)

            features = np.stack([
                cx / img_w,      # normalized absolute x position
                cy / img_h,      # normalized absolute y position
                w / img_w,       # normalized width
                h / img_h,       # normalized height
                dcx,             # normalized x velocity
                dcy,             # normalized y velocity
                dw,              # normalized width change
                dh,              # normalized height change
            ], axis=1)  # (T, 8)

            key = (seq_name, tid)
            if key not in track_map:
                track_map[key] = global_id
                global_id += 1
            gid = track_map[key]

            for i in range(0, len(features) - window_len + 1, stride):
                win = features[i:i + window_len]
                windows.append((gid, seq_name, win.astype(np.float32)))

    return windows, track_map


class TrajectoryContrastiveDataset(torch.utils.data.Dataset):
    """Dataset that returns pairs for contrastive learning."""

    def __init__(self, windows, hard_negative=False):
        self.windows = windows
        self.hard_negative = hard_negative

        # Group by track ID for positive sampling
        self.track_to_indices = defaultdict(list)
        for i, (gid, seq, _) in enumerate(windows):
            self.track_to_indices[gid].append(i)

        # Group by sequence for hard negative sampling
        self.seq_to_indices = defaultdict(list)
        for i, (gid, seq, _) in enumerate(windows):
            self.seq_to_indices[seq].append(i)

        self.track_ids = list(self.track_to_indices.keys())

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        gid, seq, win = self.windows[idx]
        # Add noise augmentation
        noise = np.random.randn(*win.shape).astype(np.float32) * 0.02
        win_aug = win + noise

        # Random temporal flip with 30% probability
        if np.random.rand() < 0.3:
            win_aug = win_aug[::-1].copy()

        return {
            'trajectory': torch.from_numpy(win_aug),
            'track_id': gid,
            'seq': seq,
        }


# ============================================================
# Training
# ============================================================

class BalancedBatchSampler:
    """
    Samples batches with K tracks and M windows per track.
    Guarantees every anchor has M-1 positive pairs in the batch.
    This prevents contrastive collapse.
    """
    def __init__(self, dataset, tracks_per_batch=32, windows_per_track=4):
        self.dataset = dataset
        self.K = tracks_per_batch
        self.M = windows_per_track
        self.track_to_indices = dataset.track_to_indices
        # Only use tracks with enough windows
        self.valid_tracks = [tid for tid, indices in self.track_to_indices.items()
                            if len(indices) >= self.M]
        self.n_batches = max(1, len(dataset) // (self.K * self.M))

    def __iter__(self):
        for _ in range(self.n_batches):
            # Sample K tracks
            tracks = np.random.choice(self.valid_tracks, size=min(self.K, len(self.valid_tracks)),
                                       replace=False)
            indices = []
            for tid in tracks:
                pool = self.track_to_indices[tid]
                chosen = np.random.choice(pool, size=min(self.M, len(pool)), replace=False)
                indices.extend(chosen.tolist())
            yield indices

    def __len__(self):
        return self.n_batches


def train_trajectory_encoder(gt_dirs, encoder_type='cnn', window_len=30,
                              embed_dim=128, epochs=200, lr=1e-3,
                              tracks_per_batch=32, windows_per_track=4,
                              temperature=0.07,
                              save_path='tracker/traj_embed.pth'):
    """Train trajectory contrastive encoder with balanced batch sampling."""

    # Extract data
    all_windows = []
    for gd in gt_dirs:
        wins, _ = extract_trajectory_windows(gd, window_len=window_len, stride=5)
        all_windows.extend(wins)

    n_tracks = len(set(w[0] for w in all_windows))
    print(f"Training data: {len(all_windows)} windows from {n_tracks} tracks")

    dataset = TrajectoryContrastiveDataset(all_windows)
    sampler = BalancedBatchSampler(dataset, tracks_per_batch=tracks_per_batch,
                                    windows_per_track=windows_per_track)
    loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    input_dim = 8  # absolute pos + size + velocity + size change
    if encoder_type == 'cnn':
        model = CNNTrajectoryEncoder(input_dim=input_dim, embed_dim=embed_dim, seq_len=window_len).to(device)
    elif encoder_type == 'transformer':
        model = TransformerTrajectoryEncoder(input_dim=input_dim, embed_dim=embed_dim, seq_len=window_len).to(device)
    else:
        raise ValueError(f"Unknown encoder: {encoder_type}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Encoder: {encoder_type}, params: {n_params}, embed_dim: {embed_dim}")
    print(f"Batch: {tracks_per_batch} tracks × {windows_per_track} windows = {tracks_per_batch*windows_per_track} samples")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        n_batch = 0

        for batch in loader:
            traj = batch['trajectory'].to(device)
            track_ids = batch['track_id'].to(device)

            embeddings = model(traj)
            loss = info_nce_loss(embeddings, track_ids, temperature)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batch += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batch, 1)

        if avg_loss < best_loss:
            best_loss = avg_loss
            state = {
                'model': model.state_dict(),
                'encoder_type': encoder_type,
                'embed_dim': embed_dim,
                'window_len': window_len,
                'input_dim': input_dim,
                'epoch': epoch,
                'loss': avg_loss,
            }
            torch.save(state, save_path)

        if epoch % 20 == 0:
            print(f"  Epoch {epoch}/{epochs}  loss={avg_loss:.4f}  best={best_loss:.4f}", flush=True)

    print(f"\nDone. Best loss: {best_loss:.4f} saved to {save_path}")
    return model


# ============================================================
# Inference
# ============================================================

class TrajectoryEmbedder:
    """Inference wrapper for trajectory embedding."""

    def __init__(self, weights_path='tracker/traj_embed.pth', device=None):
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device

        checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
        self.window_len = checkpoint['window_len']
        self.embed_dim = checkpoint['embed_dim']

        if checkpoint['encoder_type'] == 'cnn':
            self.model = CNNTrajectoryEncoder(
                input_dim=checkpoint.get('input_dim', 4),
                embed_dim=self.embed_dim,
                seq_len=self.window_len
            ).to(device)
        elif checkpoint['encoder_type'] == 'transformer':
            self.model = TransformerTrajectoryEncoder(
                input_dim=checkpoint.get('input_dim', 4),
                embed_dim=self.embed_dim,
                seq_len=self.window_len
            ).to(device)

        self.model.load_state_dict(checkpoint['model'])
        self.model.eval()
        print(f"TrajectoryEmbedder loaded: {checkpoint['encoder_type']}, "
              f"dim={self.embed_dim}, window={self.window_len}, "
              f"epoch={checkpoint.get('epoch','?')}")

    @torch.no_grad()
    def embed(self, trajectory):
        """
        Compute embedding for a trajectory.

        trajectory: (N, 4) array of [cx, cy, w, h] absolute coordinates

        Returns: (embed_dim,) numpy array, L2-normalized
        """
        traj = np.array(trajectory, dtype=np.float32)
        if traj.shape[0] < self.window_len:
            return None

        img_w, img_h = 1920.0, 1080.0
        cx = traj[:, 0]
        cy = traj[:, 1]
        w = traj[:, 2]
        h = traj[:, 3]

        # Velocity features
        dcx = np.zeros_like(cx)
        dcy = np.zeros_like(cy)
        dw = np.zeros_like(w)
        dh = np.zeros_like(h)
        dcx[1:] = np.diff(cx) / np.maximum(w[:-1], 1)
        dcy[1:] = np.diff(cy) / np.maximum(h[:-1], 1)
        dw[1:] = np.diff(w) / np.maximum(w[:-1], 1)
        dh[1:] = np.diff(h) / np.maximum(h[:-1], 1)

        features = np.stack([
            cx / img_w, cy / img_h, w / img_w, h / img_h,
            dcx, dcy, dw, dh
        ], axis=1)

        # Use last window_len frames
        if len(features) >= self.window_len:
            window = features[-self.window_len:]
        else:
            pad = np.zeros((self.window_len - len(features), 8), dtype=np.float32)
            window = np.vstack([pad, features])

        inp = torch.from_numpy(window.astype(np.float32)).unsqueeze(0).to(self.device)
        emb = self.model(inp).cpu().numpy()[0]
        return emb

    def compute_similarity(self, emb1, emb2):
        """Cosine similarity between two embeddings."""
        if emb1 is None or emb2 is None:
            return 0.0
        return float(np.dot(emb1, emb2))


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    import sys
    encoder = sys.argv[1] if len(sys.argv) > 1 else 'cnn'
    train_trajectory_encoder(
        gt_dirs=['dataset/dancetrack/train/train1', 'dataset/dancetrack/train/train2'],
        encoder_type=encoder,
        window_len=30,
        embed_dim=128,
        epochs=200,
        lr=1e-3,
        tracks_per_batch=32,
        windows_per_track=4,
        save_path='tracker/traj_embed.pth'
    )
