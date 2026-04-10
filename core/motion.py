"""
MotionModel and MotionModelFactory abstract base classes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class MotionModel(ABC):
    """Abstract base class for per-track motion models."""

    @abstractmethod
    def predict(self) -> np.ndarray:
        """Predict next measurement. Returns predicted observation."""
        ...

    @abstractmethod
    def update(self, y, R) -> None:
        """Update with measurement y and noise covariance R."""
        ...

    @abstractmethod
    def distance(self, y, R) -> float:
        """Compute association cost (e.g. Mahalanobis distance)."""
        ...

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Return current state estimate."""
        ...

    def get_position(self) -> tuple:
        """Return (x, y) position for CMC. Override if needed."""
        state = self.get_state()
        return float(state[0, 0]), float(state[2, 0])

    def set_position(self, x, y) -> None:
        """Set position after CMC. Override if needed."""
        pass

    def get_predicted_bb(self):
        """Return predicted [x,y,w,h] image-space bbox or None."""
        return None


class MotionModelFactory(ABC):
    """Creates MotionModel instances for new tracks."""

    @abstractmethod
    def create(self, det, wx, wy, vmax, dt) -> MotionModel:
        """Create a new MotionModel from a detection."""
        ...
