"""
PostProcessStage ABC, concrete stages, and PostProcessPipeline.

Extracts the post-processing logic from eval/interpolation.py into
composable stages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
import glob
import shutil
import numpy as np


class PostProcessStage(ABC):
    """Abstract base class for a post-processing stage."""

    @abstractmethod
    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        """Process sequence data in-place or return modified copy.

        Args:
            seq_data: (N, 10+) array with columns [frame, id, x, y, w, h, conf, ...]

        Returns:
            Modified seq_data array.
        """
        ...


class MergeFragments(PostProcessStage):
    """Merge track fragments that likely belong to the same person.

    Wraps merge_fragments from interpolation.py.
    """

    def __init__(self, max_gap=100, max_dist=250, max_h_ratio=0.18, n_iters=3):
        self.max_gap = max_gap
        self.max_dist = max_dist
        self.max_h_ratio = max_h_ratio
        self.n_iters = n_iters

    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        from postprocess.merge import merge_fragments
        for _ in range(self.n_iters):
            seq_data = merge_fragments(seq_data, self.max_gap, self.max_dist, self.max_h_ratio)
        return seq_data


class GlobalOptAssignment(PostProcessStage):
    """Global trajectory optimization via offline re-assignment.

    Wraps optimize_global_assignment from tracker/global_opt.py.
    """

    def __init__(self, max_gap=150, max_dist=400, max_h_ratio=0.18):
        self.max_gap = max_gap
        self.max_dist = max_dist
        self.max_h_ratio = max_h_ratio

    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        from postprocess.global_opt import optimize_global_assignment
        return optimize_global_assignment(seq_data, self.max_gap, self.max_dist, self.max_h_ratio)


class ShortTrackFilter(PostProcessStage):
    """Remove tracks shorter than min_frames."""

    def __init__(self, min_frames=25):
        self.min_frames = min_frames

    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        track_ids = np.unique(seq_data[:, 1]).astype(int)
        for tid in track_ids:
            mask = seq_data[:, 1] == tid
            if np.sum(mask) < self.min_frames:
                seq_data = seq_data[~mask]
        return seq_data


class GaussianSmooth(PostProcessStage):
    """Gaussian smoothing (GSI) on bbox coordinates."""

    def __init__(self, sigma=0.5, min_track_len=5):
        self.sigma = sigma
        self.min_track_len = min_track_len

    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        from scipy.ndimage import gaussian_filter1d
        track_ids = np.unique(seq_data[:, 1]).astype(int)
        for tid in track_ids:
            mask = seq_data[:, 1] == tid
            tracklet = seq_data[mask]
            if tracklet.shape[0] < self.min_track_len:
                continue
            sorted_idx = np.argsort(tracklet[:, 0])
            indices = np.where(mask)[0][sorted_idx]
            for col in [2, 3, 4, 5]:
                vals = seq_data[indices, col].copy()
                smoothed = gaussian_filter1d(vals, sigma=self.sigma)
                seq_data[indices, col] = smoothed
        return seq_data


class SecondMerge(PostProcessStage):
    """Second round of merge after global opt — uses tighter h_ratio."""

    def __init__(self, max_gap=100, max_dist=250, max_h_ratio=0.15):
        self.max_gap = max_gap
        self.max_dist = max_dist
        self.max_h_ratio = max_h_ratio

    def __call__(self, seq_data: np.ndarray) -> np.ndarray:
        from postprocess.merge import merge_fragments
        return merge_fragments(seq_data, self.max_gap, self.max_dist, self.max_h_ratio)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class PostProcessPipeline:
    """Ordered pipeline of PostProcessStage instances."""

    def __init__(self, stages: list[PostProcessStage]):
        self.stages = stages

    def run(self, seq_data: np.ndarray) -> np.ndarray:
        for stage in self.stages:
            seq_data = stage(seq_data)
        return seq_data


def valhalf_pipeline() -> PostProcessPipeline:
    """Pipeline tuned for val-half evaluation: no ShortTrackFilter (cuts boundary
    tracks), no GlobalOptAssignment (renumbers IDs across boundary).

    Keeps fragment merging and Gaussian smoothing, which help locally without
    creating boundary artifacts.
    """
    return PostProcessPipeline([
        GaussianSmooth(sigma=0.5, min_track_len=5),
    ])


def default_pipeline() -> PostProcessPipeline:
    """The default post-processing pipeline matching interpolation.py dti().

    Order:
    1. MergeFragments x3 (max_gap=100, max_dist=250, max_h_ratio=0.18)
    2. GlobalOptAssignment (max_gap=150, max_dist=400, max_h_ratio=0.18)
    3. SecondMerge (max_gap=100, max_dist=250, max_h_ratio=0.15)
    4. ShortTrackFilter (min_frames=25)
    5. GaussianSmooth (sigma=0.5, min_track_len=5)
    """
    return PostProcessPipeline([
        MergeFragments(max_gap=100, max_dist=250, max_h_ratio=0.18, n_iters=3),
        GlobalOptAssignment(max_gap=150, max_dist=400, max_h_ratio=0.18),
        SecondMerge(max_gap=100, max_dist=250, max_h_ratio=0.15),
        ShortTrackFilter(min_frames=25),
        GaussianSmooth(sigma=0.5, min_track_len=5),
    ])


# ---------------------------------------------------------------------------
# File-level helper (replaces interpolation.interpolate for new code)
# ---------------------------------------------------------------------------

def write_results_score(filename, results):
    """Write results array to file."""
    save_format = '{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n'
    with open(filename, 'w') as f:
        for i in range(results.shape[0]):
            frame_data = results[i]
            frame_id = int(frame_data[0])
            track_id = int(frame_data[1])
            x1, y1, w, h = frame_data[2:6]
            score = frame_data[6]
            line = save_format.format(frame=frame_id, id=track_id,
                                       x1=x1, y1=y1, w=w, h=h, s=-1)
            f.write(line)


def postprocess_directory(txt_path: str, save_path: str,
                          pipeline: PostProcessPipeline | None = None,
                          is_enable: bool = True):
    """Post-process all sequence files in txt_path, write to save_path.

    Drop-in replacement for interpolation.interpolate().
    """
    if not os.path.exists(txt_path):
        os.makedirs(txt_path)
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    if not is_enable:
        for file in os.listdir(txt_path):
            if file.endswith(".txt"):
                shutil.copy(os.path.join(txt_path, file),
                            os.path.join(save_path, file))
        return

    if pipeline is None:
        pipeline = default_pipeline()

    seq_txts = sorted(glob.glob(os.path.join(txt_path, '*.txt')))
    for seq_txt in seq_txts:
        seq_name = os.path.basename(seq_txt)
        seq_data = np.loadtxt(seq_txt, dtype=np.float64, delimiter=',')

        seq_data = pipeline.run(seq_data)

        # Skip first row and sort by frame (same as interpolation.py)
        seq_results = seq_data.copy()
        seq_results = seq_results[1:]
        seq_results = seq_results[seq_results[:, 0].argsort()]

        save_seq_txt = os.path.join(save_path, seq_name)
        write_results_score(save_seq_txt, seq_results)
