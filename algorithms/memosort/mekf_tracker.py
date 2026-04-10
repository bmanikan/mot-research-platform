"""
MeKF Tracker -- Drop-in replacement for KalmanTracker.

Wraps the trained MeKF neural network model to provide the same interface
as KalmanTracker (predict / update / distance / get_state), so it can be
used directly in the UCMCTrack association pipeline.

Key differences from KalmanTracker:
  - State is [cx, cy, w, h] in image space (no velocity, no ground plane)
  - Prediction uses LSTM memory + MLP compensation (neural KF)
  - Update uses MLP measurement compensation
  - The KF operations are a mix of numpy (for compatibility) and torch (for
    neural network inference)
"""

import os
import numpy as np
import torch

from .mekf_model import MeKF
from core.track import TrackStatus


# ---------------------------------------------------------------------------
# Singleton model loader (shared across all tracks)
# ---------------------------------------------------------------------------

_MEKF_MODEL = None
_MEKF_NORM = None  # {'mean': np.array, 'std': np.array}
_MEKF_DEVICE = None


def load_mekf_model(weights_path=None, device=None):
    """Load the trained MeKF model (singleton -- called once).

    Args:
        weights_path: path to mekf_weights.pth
        device: torch device (defaults to cuda if available)

    Returns:
        (model, norm_dict) where norm_dict has 'mean' and 'std' arrays
    """
    global _MEKF_MODEL, _MEKF_NORM, _MEKF_DEVICE

    if _MEKF_MODEL is not None:
        return _MEKF_MODEL, _MEKF_NORM

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _MEKF_DEVICE = device

    if weights_path is None:
        weights_path = os.path.join(os.path.dirname(__file__), '..', '..', 'weights', 'mekf_weights.pth')

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"MeKF weights not found at {weights_path}. "
            f"Train with: python -m tracker.mekf_train"
        )

    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)

    model = MeKF(
        hidden_size=checkpoint.get('hidden_size', 64),
        mlp_hidden=checkpoint.get('mlp_hidden', 64),
        state_size=checkpoint.get('state_size', 4),
    ).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    norm = {
        'mean': np.array(checkpoint['mean'], dtype=np.float32),
        'std': np.array(checkpoint['std'], dtype=np.float32),
    }

    _MEKF_MODEL = model
    _MEKF_NORM = norm
    print(f"MeKF model loaded from {weights_path} "
          f"(hidden={checkpoint.get('hidden_size', 64)}, "
          f"epoch={checkpoint.get('epoch', '?')}, "
          f"loss={checkpoint.get('loss', '?'):.6f})")

    return model, norm


# ---------------------------------------------------------------------------
# MeKFTracker -- per-track state
# ---------------------------------------------------------------------------

class MeKFTracker:
    """Per-track wrapper around MeKF, providing the same interface as KalmanTracker.

    Interface:
        predict()       -> predicted measurement (cx, cy) in ground plane coords
        update(y, R)    -> update with measurement
        distance(y, R)  -> cost for data association
        get_state()     -> current state estimate

    For compatibility with UCMCTrack which operates in ground-plane coordinates,
    this tracker maintains a mapping between image-space [cx,cy,w,h] and
    ground-plane [gx, gy].
    """

    count = 1

    def __init__(self, y, R, wx, wy, vmax, w, h, dt=1/30,
                 weights_path=None, device=None):
        """
        Args:
            y:  (2,1) initial measurement in ground-plane [gx, gy]
            R:  (2,2) measurement noise covariance (ground-plane)
            wx, wy: process noise parameters (kept for interface compat)
            vmax: max velocity (kept for interface compat)
            w, h: bounding box width and height in image pixels
            dt: time step
            weights_path: path to trained MeKF weights
            device: torch device
        """
        # Load shared model
        self.model, self.norm = load_mekf_model(weights_path, device)
        self.device = _MEKF_DEVICE

        # Track identity
        self.id = MeKFTracker.count
        MeKFTracker.count += 1
        self.age = 0
        self.death_count = 0
        self.birth_count = 0
        self.detidx = -1
        self.status = TrackStatus.Tentative

        # Image-space bbox (the MeKF state)
        self.w = w
        self.h = h
        # We need image-space center coords to init MeKF.
        # The caller passes ground-plane y, but we also get w, h.
        # Store ground-plane measurement for compatibility
        self._gx = float(y[0])
        self._gy = float(y[1])

        # We store the last known image-space bbox for MeKF
        # Initially we don't have image cx, cy -- we'll set them from the
        # first detection that provides bb_left, bb_top, etc.
        # For now, use placeholder: ground-plane coords as image proxy
        # (the caller can set self.image_bbox directly for proper init)
        self._image_bbox = None  # Will be set by set_image_bbox()

        # Initialise MeKF internal state (done lazily on first image bbox)
        self._mekf_state = None

        # Predicted image-space bbox (for Mo-IoU / C-BIoU cost)
        self._pred_image_bbox = None  # [cx, cy, w, h]

        # Fallback: simple velocity-based ground-plane KF for distance()
        # when MeKF image state is not yet initialised
        self._init_fallback_kf(y, R, wx, wy, vmax, dt)

        # Store last bounding box for C-BIoU
        self.last_bb = None  # [bb_left, bb_top, bb_width, bb_height]

    def _init_fallback_kf(self, y, R, wx, wy, vmax, dt):
        """Initialise a minimal ground-plane KF as fallback."""
        from filterpy.kalman import KalmanFilter
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([[1, dt, 0, 0],
                               [0, 1, 0, 0],
                               [0, 0, 1, dt],
                               [0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0],
                               [0, 0, 1, 0]])
        self.kf.R = R
        self.kf.P = np.zeros((4, 4))
        np.fill_diagonal(self.kf.P, [1, vmax**2 / 3.0, 1, vmax**2 / 3.0])

        G = np.zeros((4, 2))
        G[0, 0] = 0.5 * dt * dt
        G[1, 0] = dt
        G[2, 1] = 0.5 * dt * dt
        G[3, 1] = dt
        Q0 = np.array([[wx, 0], [0, wy]])
        self.kf.Q = np.dot(np.dot(G, Q0), G.T)
        self.Q_base = self.kf.Q.copy()

        self.kf.x[0] = y[0]
        self.kf.x[1] = 0
        self.kf.x[2] = y[1]
        self.kf.x[3] = 0

    def set_image_bbox(self, bb_left, bb_top, bb_width, bb_height):
        """Set the image-space bounding box (call after first detection).

        This initialises the MeKF internal state if not already done.
        """
        cx = bb_left + bb_width / 2.0
        cy = bb_top + bb_height / 2.0
        self._image_bbox = np.array([cx, cy, bb_width, bb_height], dtype=np.float32)
        self.w = bb_width
        self.h = bb_height
        self.last_bb = [bb_left, bb_top, bb_width, bb_height]

        if self._mekf_state is None:
            # Normalise and init MeKF
            bbox_norm = (self._image_bbox - self.norm['mean']) / self.norm['std']
            self._mekf_state = self.model.get_init_state(bbox_norm, self.device)

    def _ensure_mekf(self):
        """Ensure MeKF state is initialised (lazy init)."""
        if self._mekf_state is None and self._image_bbox is not None:
            bbox_norm = (self._image_bbox - self.norm['mean']) / self.norm['std']
            self._mekf_state = self.model.get_init_state(bbox_norm, self.device)

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def predict(self):
        """Predict next state. Returns ground-plane prediction (2,1)."""
        # Always run fallback KF for ground-plane prediction
        self.kf.predict()
        self.age += 1

        # Run MeKF prediction if initialised
        self._ensure_mekf()
        if self._mekf_state is not None:
            pred_norm = self.model.predict_single(self._mekf_state)  # (4,) numpy
            pred_image = pred_norm * self.norm['std'] + self.norm['mean']
            self._pred_image_bbox = pred_image  # [cx, cy, w, h]
            # Update w, h from prediction
            self.w = max(pred_image[2], 1.0)
            self.h = max(pred_image[3], 1.0)
        else:
            self._pred_image_bbox = None

        return np.dot(self.kf.H, self.kf.x)

    def update(self, y, R, bb_left=None, bb_top=None, bb_width=None, bb_height=None):
        """Update with measurement.

        Args:
            y: (2,1) ground-plane measurement [gx, gy]
            R: (2,2) measurement noise
            bb_left, bb_top, bb_width, bb_height: optional image-space bbox
                (if provided, also updates the MeKF)
        """
        # Update fallback KF
        innov = y - np.dot(self.kf.H, self.kf.x)
        S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
        try:
            SI = np.linalg.inv(S)
            nis = float(np.dot(innov.T, np.dot(SI, innov)))
        except np.linalg.LinAlgError:
            nis = 0.0
        if nis > 3.5:
            scale = min(nis / 4.0, 8.0)
            self.kf.Q = self.Q_base * scale
        else:
            self.kf.Q = self.Q_base.copy()
        self.kf.update(y, R)

        self._gx = float(self.kf.x[0])
        self._gy = float(self.kf.x[2])

        # Update MeKF if we have image-space bbox
        if bb_width is not None and bb_height is not None:
            cx = bb_left + bb_width / 2.0
            cy = bb_top + bb_height / 2.0
            self._image_bbox = np.array([cx, cy, bb_width, bb_height], dtype=np.float32)
            self.w = bb_width
            self.h = bb_height
            self.last_bb = [bb_left, bb_top, bb_width, bb_height]

            self._ensure_mekf()
            if self._mekf_state is not None:
                z_norm = (self._image_bbox - self.norm['mean']) / self.norm['std']
                self.model.update_single(self._mekf_state, z_norm)

    def coast(self):
        """Called when track has no matching detection this frame."""
        if self._mekf_state is not None:
            self.model.coast_single(self._mekf_state)

    def distance(self, y, R):
        """Compute association cost (Mahalanobis distance in ground plane).

        Uses the standard KF ground-plane distance for compatibility with
        UCMCTrack's existing association logic.
        """
        diff = y - np.dot(self.kf.H, self.kf.x)
        S = np.dot(self.kf.H, np.dot(self.kf.P, self.kf.H.T)) + R
        try:
            SI = np.linalg.inv(S)
            mahalanobis = np.dot(diff.T, np.dot(SI, diff))
            logdet = np.log(max(np.linalg.det(S), 1e-10))
        except np.linalg.LinAlgError:
            return 1e6
        return float(mahalanobis[0, 0]) + logdet

    def get_state(self):
        """Return current state estimate (ground-plane KF format)."""
        return self.kf.x

    # ------------------------------------------------------------------
    # MeKF-specific accessors
    # ------------------------------------------------------------------

    def get_predicted_bbox(self):
        """Return predicted image-space bbox [cx, cy, w, h] or None."""
        return self._pred_image_bbox

    def get_predicted_tlwh(self):
        """Return predicted bbox as [top_left_x, top_left_y, w, h] or None."""
        if self._pred_image_bbox is None:
            return None
        cx, cy, w, h = self._pred_image_bbox
        return np.array([cx - w / 2, cy - h / 2, w, h])

    def get_image_bbox(self):
        """Return current image-space bbox [cx, cy, w, h] or None."""
        if self._image_bbox is not None:
            return self._image_bbox.copy()
        return None

    def get_normalized_velocity(self):
        """Compute normalised center velocity for Motion-Adaptive Technique.

        Returns:
            c_dot: normalised center displacement (scalar)
            l_dot: normalised height change rate (scalar)
            Returns (None, None) if insufficient history.
        """
        if self._pred_image_bbox is None or self._image_bbox is None:
            return None, None

        # Velocity = (predicted - current) / bbox_size
        pred = self._pred_image_bbox
        curr = self._image_bbox
        if curr[2] < 1 or curr[3] < 1:
            return None, None

        dx = (pred[0] - curr[0]) / curr[2]
        dy = (pred[1] - curr[1]) / curr[3]
        c_dot = np.sqrt(dx ** 2 + dy ** 2)

        dh = (pred[3] - curr[3]) / curr[3]
        l_dot = abs(dh)

        return float(c_dot), float(l_dot)

    def moiou_params(self, theta_center=0.0406, theta_height=0.0090,
                     m_slow=2, m_fast=1, n_slow=0.5, n_fast=0.6):
        """Get motion-adaptive parameters p and q for Mo-IoU.

        Returns:
            p: expansion parameter
            q: height exponent
        """
        c_dot, l_dot = self.get_normalized_velocity()
        if c_dot is None:
            return m_slow, n_slow  # default to slow

        p = m_slow if c_dot <= theta_center else m_fast
        q = n_slow if l_dot <= theta_height else n_fast
        return p, q


# ---------------------------------------------------------------------------
# Factory function for UCMCTrack integration
# ---------------------------------------------------------------------------

def create_mekf_tracker(y, R, wx, wy, vmax, w, h, dt=1/30,
                        weights_path=None, device=None):
    """Create a MeKFTracker instance.

    This is a drop-in replacement for creating a KalmanTracker in ucmc.py.
    """
    return MeKFTracker(y, R, wx, wy, vmax, w, h, dt,
                       weights_path=weights_path, device=device)
