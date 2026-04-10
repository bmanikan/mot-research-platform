"""
MeKF Pure Motion Model — MeKF as the SOLE motion model (no ground-plane KF).

This implements the MeMoSORT-style tracker where:
  - State is [cx, cy, w, h] in image space
  - MeKF (LSTM + 4 MLPs) is the only motion model
  - No fallback ground-plane Kalman filter
  - No Mahalanobis distance — distance() returns 1 - IoU
"""

from __future__ import annotations

import numpy as np
import os

from core.motion import MotionModel, MotionModelFactory
from .mekf_tracker import load_mekf_model


class MeKFMotion(MotionModel):
    """Pure MeKF motion model operating entirely in image space.

    State: [cx, cy, w, h] — bounding box center + size.
    Velocity is implicitly captured by the LSTM memory.
    """

    def __init__(self, bbox_init: np.ndarray, model, norm, device):
        """
        Args:
            bbox_init: [cx, cy, w, h] in image pixels
            model: shared MeKF neural network (singleton)
            norm: dict with 'mean' and 'std' arrays for normalization
            device: torch device
        """
        self.model = model
        self.norm = norm
        self.device = device

        # Current image-space bbox [cx, cy, w, h]
        self._image_bbox = np.array(bbox_init, dtype=np.float32)

        # Previous image-space bbox (for velocity computation)
        self._prev_image_bbox = self._image_bbox.copy()

        # Predicted image-space bbox after predict()
        self._pred_image_bbox = self._image_bbox.copy()

        # Initialize MeKF internal state (LSTM hidden, KF covariance, etc.)
        bbox_norm = (self._image_bbox - self.norm['mean']) / self.norm['std']
        self._mekf_state = self.model.get_init_state(bbox_norm, self.device)

        # Track whether we've been coasted (no measurement update)
        self._coasted = False

    def predict(self) -> np.ndarray:
        """Predict next state using MeKF (LSTM memory + MLP compensation).

        Returns:
            predicted position as (2,1) array [cx, cy] for Track interface.
        """
        # Store current as previous before prediction
        self._prev_image_bbox = self._image_bbox.copy()

        # Run MeKF prediction (normalized space)
        pred_norm = self.model.predict_single(self._mekf_state)  # (4,) numpy
        pred_image = pred_norm * self.norm['std'] + self.norm['mean']

        # Clamp w, h to be positive
        pred_image[2] = max(pred_image[2], 1.0)
        pred_image[3] = max(pred_image[3], 1.0)

        self._pred_image_bbox = pred_image

        # Return (2,1) position for compatibility with Track.predict()
        return np.array([[pred_image[0]], [pred_image[1]]])

    def update(self, y, R) -> None:
        """Update with measurement.

        For MeKFMotion, y and R are ignored — we update via update_with_det()
        which is called from the association. But to stay compatible with the
        Track interface which calls track.update(y, R), we handle both cases.

        If y is a (4,) or (4,1) array with [cx, cy, w, h], use it directly.
        If y is a (2,1) array, it's ground-plane — we skip MeKF update
        (the actual image-space update happens via update_with_det).
        """
        # If called with a 4-element vector, treat as image-space bbox
        y_flat = np.asarray(y).flatten()
        if len(y_flat) == 4:
            self._update_image_bbox(y_flat)
        # If 2-element (ground-plane), do nothing — update_with_det handles it

    def update_with_det(self, det) -> None:
        """Update MeKF with image-space bbox from a Detection object."""
        cx = det.bb_left + det.bb_width / 2.0
        cy = det.bb_top + det.bb_height / 2.0
        bbox = np.array([cx, cy, det.bb_width, det.bb_height], dtype=np.float32)
        self._update_image_bbox(bbox)
        self._coasted = False

    def _update_image_bbox(self, bbox: np.ndarray):
        """Internal: update MeKF with an image-space bbox [cx, cy, w, h]."""
        self._image_bbox = np.array(bbox, dtype=np.float32)

        # Normalize and run MeKF update
        z_norm = (self._image_bbox - self.norm['mean']) / self.norm['std']
        self.model.update_single(self._mekf_state, z_norm)

    def coast(self):
        """Called when track has no matching detection — keep prediction."""
        self.model.coast_single(self._mekf_state)
        # Use prediction as current state
        self._image_bbox = self._pred_image_bbox.copy()
        self._coasted = True

    def distance(self, y, R) -> float:
        """Compute association cost: 1 - IoU(predicted_bb, det_bb).

        For MeMoSORT, we don't use Mahalanobis. The cost function (MoIoUCost)
        handles the actual Mo-IoU computation. This method provides a simple
        IoU-based fallback for any code that calls track.distance() directly.

        Args:
            y: ignored (ground-plane measurement)
            R: ignored (measurement noise)

        Returns:
            A large constant (this method shouldn't be the primary cost).
        """
        # Return a neutral cost — actual cost comes from MoIoUCost
        return 1.0

    def get_state(self) -> np.ndarray:
        """Return current state as (4,1) array [cx, cy, w, h]."""
        return self._image_bbox.reshape(4, 1)

    def get_position(self) -> tuple:
        """Return (cx, cy) position in image space."""
        return float(self._image_bbox[0]), float(self._image_bbox[1])

    def set_position(self, x, y) -> None:
        """Set position (for CMC — not used in MeMoSORT)."""
        self._image_bbox[0] = x
        self._image_bbox[1] = y

    def get_predicted_bb(self):
        """Return predicted bbox as [bb_left, bb_top, w, h] (tlwh format)."""
        if self._pred_image_bbox is None:
            return None
        cx, cy, w, h = self._pred_image_bbox
        return np.array([cx - w / 2, cy - h / 2, w, h])

    def get_predicted_cxcywh(self):
        """Return predicted bbox as [cx, cy, w, h]."""
        return self._pred_image_bbox.copy() if self._pred_image_bbox is not None else None

    def get_normalized_velocity(self):
        """Compute normalized center velocity and height change rate.

        Returns:
            c_dot: normalized center displacement (scalar)
            l_dot: normalized height change rate (scalar)
            Returns (None, None) if insufficient data.
        """
        if self._pred_image_bbox is None or self._image_bbox is None:
            return None, None

        curr = self._prev_image_bbox
        pred = self._pred_image_bbox

        if curr[2] < 1 or curr[3] < 1:
            return None, None

        dx = (pred[0] - curr[0]) / curr[2]
        dy = (pred[1] - curr[1]) / curr[3]
        c_dot = np.sqrt(dx ** 2 + dy ** 2)

        dh = (pred[3] - curr[3]) / curr[3]
        l_dot = abs(dh)

        return float(c_dot), float(l_dot)


class MeKFMotionFactory(MotionModelFactory):
    """Creates MeKFMotion instances for new tracks.

    Loads the shared MeKF model once (singleton) and creates per-track
    MeKFMotion wrappers with independent internal states.
    """

    def __init__(self):
        self._model = None
        self._norm = None
        self._device = None

    def _ensure_model(self):
        """Lazy-load the MeKF model on first use."""
        if self._model is None:
            self._model, self._norm = load_mekf_model()
            from .mekf_tracker import _MEKF_DEVICE
            self._device = _MEKF_DEVICE

    def create(self, det, wx, wy, vmax, dt) -> MeKFMotion:
        """Create a MeKFMotion from a Detection.

        Args:
            det: Detection object with bb_left, bb_top, bb_width, bb_height
            wx, wy, vmax: ignored (no ground-plane KF)
            dt: ignored (MeKF uses implicit time step from training)

        Returns:
            MeKFMotion instance
        """
        self._ensure_model()

        cx = det.bb_left + det.bb_width / 2.0
        cy = det.bb_top + det.bb_height / 2.0
        bbox_init = np.array([cx, cy, det.bb_width, det.bb_height], dtype=np.float32)

        return MeKFMotion(bbox_init, self._model, self._norm, self._device)
