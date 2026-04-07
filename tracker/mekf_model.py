"""
Memory-Enhanced Kalman Filter (MeKF) -- Neural Network Components.

Implements the three gates from MeMoSORT (Wang et al., 2025):
  1. Memory Update Gate (MUG): LSTM that compresses trajectory history
  2. State Prediction Gate (SPG): MLPs that generate prediction compensation
  3. State Update Gate (SUG): MLPs that generate measurement compensation

State vector: b = [cx, cy, w, h] (image-space center + size, NO velocity).
Velocity is implicitly captured by the LSTM memory.

Reference equations from the paper:
  Prediction: b_hat'_t = F * b_hat_{t-1} + Delta^F_t          [Eq. 8]
              P'_t = F * P_{t-1} * F^T + P^F_t + Q             [Eq. 9]
  Update:     K_t = P'_t H^T (H P'_t H^T + R + P^H_t)^{-1}   [Eq. 10]
              b_hat_t = b_hat'_t + K_t(z_t - H b_hat'_t - Delta^H_t)  [Eq. 11]
              P_t = (I - K_t H) P'_t                            [Eq. 12]
"""

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class MemoryUpdateGate(nn.Module):
    """Gate 1 (MUG): LSTM that maintains compressed trajectory memory.

    The LSTM processes the previous bbox state at each timestep and outputs
    a memory vector that summarises the full trajectory history.

    Input per step : b_{t-1}  (4-D bbox state)
    Persistent     : (h, c) LSTM hidden / cell states
    Output         : m_t -- memory vector of size `hidden_size`
    """

    def __init__(self, input_size: int = 4, hidden_size: int = 64):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTMCell(input_size, hidden_size)

    def forward(self, bbox: torch.Tensor, hx: torch.Tensor, cx: torch.Tensor):
        """Single-step LSTM update.

        Args:
            bbox: (batch, 4) -- previous bbox state b_{t-1}
            hx:   (batch, hidden_size) -- previous hidden state
            cx:   (batch, hidden_size) -- previous cell state

        Returns:
            memory: (batch, hidden_size) -- updated memory m_t (= new hx)
            hx_new: (batch, hidden_size)
            cx_new: (batch, hidden_size)
        """
        hx_new, cx_new = self.lstm(bbox, (hx, cx))
        return hx_new, hx_new, cx_new  # memory = hidden state

    def init_hidden(self, batch_size: int, device: torch.device):
        """Return zero-initialised (h, c) pair."""
        zeros = torch.zeros(batch_size, self.hidden_size, device=device)
        return zeros.clone(), zeros.clone()


class StatePredictionGate(nn.Module):
    """Gate 2 (SPG): Two MLPs that produce prediction compensation terms.

    MLP1: memory m_t -> Delta^F_t   (4-D state bias correction)
    MLP2: memory m_t -> v_F          (vector whose outer product = P^F_t)

    P^F_t = v_F * v_F^T  is PSD by construction.
    """

    def __init__(self, memory_size: int = 64, state_size: int = 4, mlp_hidden: int = 64):
        super().__init__()
        self.state_size = state_size

        # MLP1: memory -> state bias Delta^F (4-D)
        self.mlp_delta_f = nn.Sequential(
            nn.Linear(memory_size, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, state_size),
        )

        # MLP2: memory -> vector v_F for PSD covariance inflation
        self.mlp_pf = nn.Sequential(
            nn.Linear(memory_size, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, state_size),
        )

    def forward(self, memory: torch.Tensor):
        """
        Args:
            memory: (batch, memory_size)

        Returns:
            delta_f: (batch, state_size)       -- state prediction bias
            pf:      (batch, state_size, state_size) -- PSD covariance inflation
        """
        delta_f = self.mlp_delta_f(memory)          # (B, 4)
        v_f = self.mlp_pf(memory)                    # (B, 4)
        # P^F = v_f * v_f^T  =>  (B, 4, 4), guaranteed PSD
        pf = torch.bmm(v_f.unsqueeze(2), v_f.unsqueeze(1))  # (B, 4, 1) x (B, 1, 4)
        return delta_f, pf


class StateUpdateGate(nn.Module):
    """Gate 3 (SUG): Two MLPs that produce measurement compensation terms.

    MLP3: predicted state b_hat'_t -> Delta^H_t  (4-D measurement bias)
    MLP4: predicted state b_hat'_t -> v_H         (vector -> P^H_t = v_H v_H^T)
    """

    def __init__(self, state_size: int = 4, mlp_hidden: int = 64):
        super().__init__()
        self.state_size = state_size

        # MLP3: predicted state -> measurement bias Delta^H (4-D)
        self.mlp_delta_h = nn.Sequential(
            nn.Linear(state_size, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, state_size),
        )

        # MLP4: predicted state -> vector for PSD measurement covariance inflation
        self.mlp_ph = nn.Sequential(
            nn.Linear(state_size, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, state_size),
        )

    def forward(self, predicted_state: torch.Tensor):
        """
        Args:
            predicted_state: (batch, state_size)

        Returns:
            delta_h: (batch, state_size)             -- measurement bias
            ph:      (batch, state_size, state_size)  -- PSD covariance inflation
        """
        delta_h = self.mlp_delta_h(predicted_state)  # (B, 4)
        v_h = self.mlp_ph(predicted_state)            # (B, 4)
        ph = torch.bmm(v_h.unsqueeze(2), v_h.unsqueeze(1))
        return delta_h, ph


# ---------------------------------------------------------------------------
# Full MeKF module (differentiable, for training)
# ---------------------------------------------------------------------------

class MeKF(nn.Module):
    """Complete Memory-Enhanced Kalman Filter.

    Combines:
      - MemoryUpdateGate  (LSTM)
      - StatePredictionGate (MLP1 + MLP2)
      - StateUpdateGate     (MLP3 + MLP4)

    The KF transition and observation matrices are defined here so that
    training can back-propagate through the full predict/update cycle.

    State: b = [cx, cy, w, h]  (4-D, no velocity -- LSTM captures dynamics)
    F = I_4  (identity -- "constant position"; real motion comes from Delta^F)
    H = I_4  (direct observation of full state)
    """

    def __init__(self, hidden_size: int = 64, mlp_hidden: int = 64,
                 state_size: int = 4, q_diag: float = 1.0, r_diag: float = 1.0):
        super().__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size

        # Sub-modules
        self.mug = MemoryUpdateGate(input_size=state_size, hidden_size=hidden_size)
        self.spg = StatePredictionGate(memory_size=hidden_size, state_size=state_size,
                                       mlp_hidden=mlp_hidden)
        self.sug = StateUpdateGate(state_size=state_size, mlp_hidden=mlp_hidden)

        # Fixed KF matrices (registered as buffers so they move with .to(device))
        self.register_buffer('F', torch.eye(state_size))
        self.register_buffer('H', torch.eye(state_size))
        self.register_buffer('I', torch.eye(state_size))

        # Base process / measurement noise (learnable scaling)
        self.log_q_diag = nn.Parameter(torch.full((state_size,), np.log(q_diag)))
        self.log_r_diag = nn.Parameter(torch.full((state_size,), np.log(r_diag)))

    @property
    def Q(self):
        """Process noise covariance (diagonal)."""
        return torch.diag(torch.exp(self.log_q_diag))

    @property
    def R(self):
        """Measurement noise covariance (diagonal)."""
        return torch.diag(torch.exp(self.log_r_diag))

    # ------------------------------------------------------------------
    # Single-step operations (used in both training and inference)
    # ------------------------------------------------------------------

    def predict_step(self, b_hat: torch.Tensor, P: torch.Tensor,
                     memory: torch.Tensor):
        """KF prediction with neural compensation (Eq. 8-9).

        Args:
            b_hat:  (B, 4)       -- posterior state estimate from previous step
            P:      (B, 4, 4)    -- posterior covariance
            memory: (B, hidden)  -- LSTM memory vector

        Returns:
            b_pred: (B, 4)       -- predicted (prior) state
            P_pred: (B, 4, 4)    -- predicted (prior) covariance
        """
        B = b_hat.shape[0]
        F = self.F.unsqueeze(0).expand(B, -1, -1)  # (B, 4, 4)
        Q = self.Q.unsqueeze(0).expand(B, -1, -1)

        # Neural compensation from SPG
        delta_f, pf = self.spg(memory)  # (B,4), (B,4,4)

        # Eq. 8: b_hat'_t = F b_hat_{t-1} + Delta^F_t
        b_pred = torch.bmm(F, b_hat.unsqueeze(2)).squeeze(2) + delta_f

        # Eq. 9: P'_t = F P_{t-1} F^T + P^F_t + Q
        P_pred = torch.bmm(torch.bmm(F, P), F.transpose(1, 2)) + pf + Q

        return b_pred, P_pred

    def update_step(self, b_pred: torch.Tensor, P_pred: torch.Tensor,
                    z: torch.Tensor):
        """KF update with neural compensation (Eq. 10-12).

        Args:
            b_pred: (B, 4)    -- predicted state
            P_pred: (B, 4, 4) -- predicted covariance
            z:      (B, 4)    -- measurement (detected bbox)

        Returns:
            b_post: (B, 4)    -- posterior state
            P_post: (B, 4, 4) -- posterior covariance
        """
        B = b_pred.shape[0]
        H = self.H.unsqueeze(0).expand(B, -1, -1)
        R = self.R.unsqueeze(0).expand(B, -1, -1)
        I = self.I.unsqueeze(0).expand(B, -1, -1)

        # Neural compensation from SUG
        delta_h, ph = self.sug(b_pred)  # (B,4), (B,4,4)

        # Eq. 10: K = P' H^T (H P' H^T + R + P^H)^{-1}
        S = torch.bmm(torch.bmm(H, P_pred), H.transpose(1, 2)) + R + ph  # (B,4,4)
        # Add small diagonal for numerical stability
        S = S + 1e-6 * I
        K = torch.bmm(torch.bmm(P_pred, H.transpose(1, 2)), torch.linalg.inv(S))

        # Eq. 11: b_hat_t = b_hat'_t + K (z_t - H b_hat'_t - Delta^H_t)
        innovation = z - torch.bmm(H, b_pred.unsqueeze(2)).squeeze(2) - delta_h
        b_post = b_pred + torch.bmm(K, innovation.unsqueeze(2)).squeeze(2)

        # Eq. 12: P_t = (I - K H) P'_t
        P_post = torch.bmm(I - torch.bmm(K, H), P_pred)

        return b_post, P_post

    # ------------------------------------------------------------------
    # Forward: run MeKF over a full sequence (for training)
    # ------------------------------------------------------------------

    def forward(self, observations: torch.Tensor, mask: torch.Tensor = None):
        """Process a sequence of bbox observations through the full MeKF.

        For training: we run predict -> compare with GT -> update at each step.

        Args:
            observations: (B, T, 4) -- sequence of bbox observations [cx,cy,w,h]
            mask:         (B, T) bool -- True where observation is valid
                          (handles variable-length tracks and missing frames)

        Returns:
            predictions: (B, T, 4)  -- one-step-ahead predictions for each t
                         predictions[:, t, :] is the prediction FOR time t
                         (made using observations up to t-1)
            b_posts:     (B, T, 4)  -- posterior estimates after update at each t
        """
        B, T, _ = observations.shape
        device = observations.device

        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=device)

        # Initialise state from first observation
        b_hat = observations[:, 0, :]                                   # (B, 4)
        P = torch.eye(self.state_size, device=device).unsqueeze(0).expand(B, -1, -1) * 100.0

        # Initialise LSTM hidden state
        hx, cx = self.mug.init_hidden(B, device)

        predictions = torch.zeros(B, T, self.state_size, device=device)
        b_posts = torch.zeros(B, T, self.state_size, device=device)

        # t=0: no prediction possible, posterior = first observation
        predictions[:, 0, :] = b_hat
        b_posts[:, 0, :] = b_hat

        for t in range(1, T):
            # --- Memory Update Gate ---
            # Feed previous posterior bbox into LSTM
            memory, hx, cx = self.mug(b_hat, hx, cx)

            # --- State Prediction Gate ---
            b_pred, P_pred = self.predict_step(b_hat, P, memory)
            predictions[:, t, :] = b_pred

            # --- State Update Gate ---
            # Where we have valid observations, do KF update;
            # where missing, keep the prediction as posterior.
            z_t = observations[:, t, :]
            b_post_full, P_post_full = self.update_step(b_pred, P_pred, z_t)

            # Handle missing observations via mask
            valid = mask[:, t].unsqueeze(1)  # (B, 1)
            b_hat = torch.where(valid, b_post_full, b_pred)
            P = torch.where(valid.unsqueeze(2), P_post_full, P_pred)

            b_posts[:, t, :] = b_hat

        return predictions, b_posts

    # ------------------------------------------------------------------
    # Utility: extract per-track state for inference
    # ------------------------------------------------------------------

    def get_init_state(self, bbox_0: np.ndarray, device: torch.device = None):
        """Initialise all internal states for a new track.

        Args:
            bbox_0: (4,) numpy array [cx, cy, w, h]

        Returns:
            dict with keys: b_hat, P, hx, cx (all torch tensors, batch=1)
        """
        if device is None:
            device = next(self.parameters()).device
        b_hat = torch.tensor(bbox_0, dtype=torch.float32, device=device).unsqueeze(0)
        P = torch.eye(self.state_size, device=device).unsqueeze(0) * 100.0
        hx, cx = self.mug.init_hidden(1, device)
        return {'b_hat': b_hat, 'P': P, 'hx': hx, 'cx': cx}

    @torch.no_grad()
    def predict_single(self, state: dict):
        """Single-step predict for one track during inference.

        Mutates `state` in-place and returns predicted bbox.
        """
        # Update memory with previous posterior
        memory, hx, cx = self.mug(state['b_hat'], state['hx'], state['cx'])
        state['hx'] = hx
        state['cx'] = cx

        # Predict
        b_pred, P_pred = self.predict_step(state['b_hat'], state['P'], memory)
        state['b_pred'] = b_pred
        state['P_pred'] = P_pred
        state['memory'] = memory
        return b_pred.squeeze(0).cpu().numpy()

    @torch.no_grad()
    def update_single(self, state: dict, z: np.ndarray):
        """Single-step update for one track during inference.

        Mutates `state` in-place.
        """
        device = state['b_pred'].device
        z_t = torch.tensor(z, dtype=torch.float32, device=device).unsqueeze(0)
        b_post, P_post = self.update_step(state['b_pred'], state['P_pred'], z_t)
        state['b_hat'] = b_post
        state['P'] = P_post

    @torch.no_grad()
    def coast_single(self, state: dict):
        """When no measurement is available, keep prediction as posterior."""
        state['b_hat'] = state['b_pred']
        state['P'] = state['P_pred']
