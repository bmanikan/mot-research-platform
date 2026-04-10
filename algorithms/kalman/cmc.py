"""GroundPlaneCMC: ground-plane camera motion compensation."""

from __future__ import annotations

from core.cmc import CMCProvider


class GroundPlaneCMC(CMCProvider):
    """Ground-plane CMC using detector.cmc()."""

    def __init__(self, detector):
        self.detector = detector

    def compensate(self, track, frame_id) -> None:
        x, y = track.motion.get_position()
        w, h = track.w, track.h
        new_x, new_y = self.detector.cmc(x, y, w, h, frame_id)
        track.motion.set_position(new_x, new_y)
