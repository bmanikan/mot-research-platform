"""
CMCProvider ABC and concrete implementations.

GroundPlaneCMC wraps the existing detector.cmc() for ground-plane CMC.
NullCMC does nothing (for image-space trackers without camera params).
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class CMCProvider(ABC):
    """Abstract base class for camera motion compensation."""

    @abstractmethod
    def compensate(self, track, frame_id) -> None:
        """Apply camera motion compensation to a track's position."""
        ...


class GroundPlaneCMC(CMCProvider):
    """Ground-plane CMC using detector.cmc() — exact logic from ucmc_legacy.py."""

    def __init__(self, detector):
        self.detector = detector

    def compensate(self, track, frame_id) -> None:
        x, y = track.motion.get_position()
        w, h = track.w, track.h
        new_x, new_y = self.detector.cmc(x, y, w, h, frame_id)
        track.motion.set_position(new_x, new_y)


class NullCMC(CMCProvider):
    """No camera motion compensation."""

    def compensate(self, track, frame_id) -> None:
        pass
