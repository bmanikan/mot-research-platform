"""TrackLifecycle abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod


class TrackLifecycle(ABC):
    """Abstract base class for track lifecycle management."""

    @abstractmethod
    def cleanup(self, tracks) -> None:
        """Delete old/dead tracks. Modifies the list in-place."""
        ...

    @abstractmethod
    def update_status(self, tracker, dets) -> None:
        """Update track appearance and status indices after association."""
        ...
