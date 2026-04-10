"""CMCProvider abstract base class + NullCMC."""

from __future__ import annotations

from abc import ABC, abstractmethod


class CMCProvider(ABC):
    """Abstract base class for camera motion compensation."""

    @abstractmethod
    def compensate(self, track, frame_id) -> None:
        """Apply camera motion compensation to a track's position."""
        ...


class NullCMC(CMCProvider):
    """No camera motion compensation."""

    def compensate(self, track, frame_id) -> None:
        pass
