"""
Track class with composition: has a MotionModel + lifecycle state.

The Track delegates motion operations to its MotionModel, and carries
lifecycle state (age, death_count, birth_count, status, etc.).
"""

from __future__ import annotations

from enum import Enum
import numpy as np


class TrackStatus(Enum):
    Tentative = 0
    Confirmed = 1
    Coasted = 2


class Track:
    """A single tracked object."""

    _next_id = 1

    def __init__(self, motion, w: float, h: float):
        self.motion = motion
        self.id = Track._next_id
        Track._next_id += 1
        self.age = 0
        self.death_count = 0
        self.birth_count = 0
        self.detidx = -1
        self.status = TrackStatus.Tentative
        self.w = w
        self.h = h
        self.last_bb = None
        self.obs_history = []  # list of (x_gp, y_gp) ground-plane observations

    # --- Delegation to motion model ---

    def predict(self):
        return self.motion.predict()

    def update(self, y, R):
        self.motion.update(y, R)
        try:
            self.obs_history.append((float(y[0, 0]), float(y[1, 0])))
            if len(self.obs_history) > 10:
                self.obs_history = self.obs_history[-10:]
        except Exception:
            pass

    def distance(self, y, R):
        return self.motion.distance(y, R)

    def get_state(self):
        return self.motion.get_state()

    @property
    def kf(self):
        """Provide access to the underlying KalmanFilter for CMC code."""
        return getattr(self.motion, 'kf', None)

    @property
    def _mekf(self):
        """Provide access to MeKF auxiliary if present."""
        return getattr(self.motion, '_mekf', None)

    # --- ID management ---

    @classmethod
    def reset_id_counter(cls, val=1):
        cls._next_id = val

    @classmethod
    def get_id_counter(cls):
        return cls._next_id
