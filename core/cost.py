"""CostFunction abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class CostFunction(ABC):
    """Abstract base class for cost matrix computation."""

    @abstractmethod
    def compute(self, tracks, dets, track_indices, det_indices, stage="high") -> np.ndarray:
        """Compute cost matrix between tracks and detections.

        Returns:
            cost_matrix: (len(det_indices), len(track_indices)) array
        """
        ...
