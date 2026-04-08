"""
MotionModel ABCs and concrete implementations.

KalmanMotion wraps KalmanTracker from kalman.py.
KalmanWithMeKFAux adds MeKF auxiliary prediction on top.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
import os as _os

from .kalman import KalmanTracker

# Check for MeKF availability once at import time
_USE_MEKF = _os.path.exists(_os.path.join(_os.path.dirname(__file__), 'mekf_weights.pth'))
if _USE_MEKF:
    try:
        from .mekf_tracker import MeKFTracker, create_mekf_tracker
    except Exception:
        _USE_MEKF = False


# ---------------------------------------------------------------------------
# ABCs
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# KalmanMotion — wraps KalmanTracker
# ---------------------------------------------------------------------------

class KalmanMotion(MotionModel):
    """Wraps KalmanTracker from kalman.py."""

    def __init__(self, kf: KalmanTracker):
        self.kf = kf

    def predict(self) -> np.ndarray:
        return self.kf.predict()

    def update(self, y, R) -> None:
        self.kf.update(y, R)

    def distance(self, y, R) -> float:
        return self.kf.distance(y, R)

    def get_state(self) -> np.ndarray:
        return self.kf.get_state()

    def get_position(self) -> tuple:
        return float(self.kf.kf.x[0, 0]), float(self.kf.kf.x[2, 0])

    def set_position(self, x, y) -> None:
        self.kf.kf.x[0, 0] = x
        self.kf.kf.x[2, 0] = y


# ---------------------------------------------------------------------------
# KalmanWithMeKFAux — KalmanMotion + MeKF auxiliary
# ---------------------------------------------------------------------------

class KalmanWithMeKFAux(KalmanMotion):
    """KalmanMotion with an attached MeKF auxiliary for bbox prediction.

    The MeKF is used for:
    - Predicted bbox for coasted tracks (C-BIoU gating in cost function)
    - Image-space prediction (optional future use)

    The _mekf attribute is attached to the underlying KalmanTracker for
    backward compatibility with code that checks getattr(track, '_mekf').
    """

    def __init__(self, kf: KalmanTracker, mekf=None):
        super().__init__(kf)
        self._mekf = mekf
        # Also attach to the KalmanTracker for legacy access patterns
        self.kf._mekf = mekf

    def predict(self) -> np.ndarray:
        result = super().predict()
        # Also predict MeKF if attached
        if self._mekf is not None:
            try:
                self._mekf.predict()
            except Exception:
                pass
        return result

    def update_mekf(self, det) -> None:
        """Update MeKF with image-space bbox from detection."""
        if self._mekf is not None:
            try:
                self._mekf.update(det.y, det.R,
                                  bb_left=det.bb_left, bb_top=det.bb_top,
                                  bb_width=det.bb_width, bb_height=det.bb_height)
            except Exception:
                pass

    def get_predicted_bb(self):
        """Return MeKF predicted tlwh or None."""
        if self._mekf is not None:
            return self._mekf.get_predicted_tlwh()
        return None


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

class KalmanMotionFactory(MotionModelFactory):
    """Creates KalmanMotion instances (no MeKF)."""

    def create(self, det, wx, wy, vmax, dt) -> KalmanMotion:
        kf = KalmanTracker(det.y, det.R, wx, wy, vmax,
                           det.bb_width, det.bb_height, dt)
        return KalmanMotion(kf)


class KalmanWithMeKFAuxFactory(MotionModelFactory):
    """Creates KalmanWithMeKFAux instances (KF + MeKF auxiliary)."""

    def create(self, det, wx, wy, vmax, dt) -> KalmanWithMeKFAux:
        kf = KalmanTracker(det.y, det.R, wx, wy, vmax,
                           det.bb_width, det.bb_height, dt)
        mekf = None
        if _USE_MEKF:
            try:
                mekf = create_mekf_tracker(det.y, det.R, wx, wy, vmax,
                                           det.bb_width, det.bb_height, dt)
                mekf.set_image_bbox(det.bb_left, det.bb_top,
                                    det.bb_width, det.bb_height)
            except Exception:
                mekf = None
        return KalmanWithMeKFAux(kf, mekf)
