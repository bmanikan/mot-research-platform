"""
TrackLifecycle ABC and concrete implementations.

DefaultLifecycle extracts delete_old_trackers + update_status from ucmc_legacy.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .kalman import TrackStatus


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


class DefaultLifecycle(TrackLifecycle):
    """Default lifecycle: exact logic from ucmc_legacy.py.

    - cleanup: increment death_count, delete coasted tracks >= max_age,
      delete tentative tracks >= 2 death_count
    - update_status: EMA height/width update (alpha=0.3), update last_bb,
      rebuild confirmed/coasted/tentative index lists
    """

    def __init__(self, max_age: int = 10):
        self.max_age = max_age

    def cleanup(self, tracks) -> None:
        """delete_old_trackers from ucmc_legacy.py — exact logic."""
        i = len(tracks)
        for trk in reversed(tracks):
            trk.death_count += 1
            i -= 1
            if ((trk.status == TrackStatus.Coasted and trk.death_count >= self.max_age) or
                    (trk.status == TrackStatus.Tentative and trk.death_count >= 2)):
                tracks.pop(i)

    def update_status(self, tracker, dets) -> None:
        """update_status from ucmc_legacy.py — exact logic."""
        tracker.confirmed_idx = []
        tracker.coasted_idx = []
        tracker.tentative_idx = []
        for i in range(len(tracker.trackers)):
            detidx = tracker.trackers[i].detidx
            if 0 <= detidx < len(dets):
                alpha = 0.3
                tracker.trackers[i].h = alpha * dets[detidx].bb_height + (1 - alpha) * tracker.trackers[i].h
                tracker.trackers[i].w = alpha * dets[detidx].bb_width + (1 - alpha) * tracker.trackers[i].w
                tracker.trackers[i].last_bb = [dets[detidx].bb_left, dets[detidx].bb_top,
                                               dets[detidx].bb_width, dets[detidx].bb_height]

            if tracker.trackers[i].status == TrackStatus.Confirmed:
                tracker.confirmed_idx.append(i)
            elif tracker.trackers[i].status == TrackStatus.Coasted:
                tracker.coasted_idx.append(i)
            elif tracker.trackers[i].status == TrackStatus.Tentative:
                tracker.tentative_idx.append(i)
