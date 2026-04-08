"""
Track class with composition: has a MotionModel + lifecycle state.

Replaces the direct use of KalmanTracker as track objects in the tracker.
The Track delegates motion operations to its MotionModel, and carries
lifecycle state (age, death_count, birth_count, status, etc.).
"""

from __future__ import annotations

import numpy as np

from .kalman import TrackStatus
from .motion import MotionModel, KalmanWithMeKFAux


class Track:
    """A single tracked object."""

    _next_id = 1

    def __init__(self, motion: MotionModel, w: float, h: float):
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

    # --- Delegation to motion model ---

    def predict(self):
        return self.motion.predict()

    def update(self, y, R):
        self.motion.update(y, R)

    def distance(self, y, R):
        return self.motion.distance(y, R)

    def get_state(self):
        return self.motion.get_state()

    # --- Legacy compatibility ---
    # Code that accesses track.kf.x (e.g. CMC in data_association) needs this

    @property
    def kf(self):
        """Provide access to the underlying KalmanFilter for legacy CMC code."""
        # KalmanMotion and KalmanWithMeKFAux store the KalmanTracker as self.kf
        # MeKFMotion has no .kf — return None
        return getattr(self.motion, 'kf', None)

    @property
    def _mekf(self):
        """Provide access to MeKF auxiliary if present."""
        if isinstance(self.motion, KalmanWithMeKFAux):
            return self.motion._mekf
        return None

    # --- ID management ---

    @classmethod
    def reset_id_counter(cls, val=1):
        cls._next_id = val

    @classmethod
    def get_id_counter(cls):
        return cls._next_id
