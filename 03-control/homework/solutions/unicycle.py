"""Unicycle cascade PID controller with SAC-based gain scheduling.

Architecture:
    Outer loop (navigation):
        distance + heading error  →  pitch_ref, roll_ref

    Inner loop (balance):
        pitch error  →  tau_wheel     (balance forward/backward lean)
        pelvis_y     →  tau_pelvis_y  (keep hip joint at zero)
        roll error   →  tau_pelvis_x  (balance side lean / steer)

Sign conventions verified empirically on the MuJoCo model:
    tau_wheel  > 0  →  moves forward, body pitch increases
    tau_pelvis_y > 0  →  body moves backward (reaction)
    tau_pelvis_x > 0  →  body moves in -Y direction (reaction)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Observation / state dimensions
# ---------------------------------------------------------------------------

OBS_DIM = 21  # raw unicycle observation

# Extra PID state appended to obs before passing to the network:
#   [i_pitch, i_roll, i_drive, i_heading,   <- 4 integrator states
#    dist, heading_err, heading_derr, fwd_speed]  <- 4 derived nav signals
PID_FEATURES_DIM = 8
STATE_DIM = OBS_DIM + PID_FEATURES_DIM  # 29 — network input size


# ---------------------------------------------------------------------------
# Gain metadata
# ---------------------------------------------------------------------------

# Ordered list of tunable gain names (defines actor output vector).
# Groups:
#   pitch_*       — tau_wheel   = -(kp*(pitch-pitch_ref) + ki*i_pitch + kd*pitch_rate)
#   hip_*         — tau_pelvis_y = -(kp*pelvis_y + kd*pelvis_y_vel)
#   roll_*        — tau_pelvis_x = -(kp*(roll-roll_ref) + ki*i_roll + kd*roll_rate)
#   nav_drive_*   — pitch_ref from distance to target
#   nav_heading_* — roll_ref from heading error (with sign flip)
#   max_*         — lean angle saturation limits
GAIN_NAMES = [
    "pitch_kp", "pitch_ki", "pitch_kd",
    "hip_kp",   "hip_kd",
    "roll_kp",  "roll_ki",  "roll_kd",
    "nav_drive_kp",   "nav_drive_ki",   "nav_drive_kd",
    "nav_heading_kp", "nav_heading_ki", "nav_heading_kd",
    "max_drive_lean", "max_heading_lean",
]
GAIN_DIM = len(GAIN_NAMES)  # 16

# Absolute gain bounds
GAIN_LOW = np.array([
    10.,  0.,  1.,   # pitch
    20.,  2.,        # hip
    10.,  0.,  1.,   # roll
    0.,   0.,  0.,   # nav_drive  (allow full suppression)
    0.,   0.,  0.,   # nav_heading
    0.03, 0.03,      # max lean
], dtype=np.float32)

GAIN_HIGH = np.array([
    200., 50., 40.,  # pitch
    300., 50.,       # hip
    200., 50., 40.,  # roll
    0.3,  0.05, 0.1,   # nav_drive
    0.5,  0.05, 0.15,  # nav_heading
    0.4,  0.5,         # max lean
], dtype=np.float32)

# Maximum additive delta per gain (symmetric ±).
# Actor outputs delta ∈ [-GAIN_DELTA_MAX, +GAIN_DELTA_MAX] added to default Gains.
GAIN_DELTA_MAX = (GAIN_HIGH - GAIN_LOW) / 2.0

# RL directly outputs lean setpoints [pitch_ref, roll_ref].
# Balance PID tracks these; RL learns navigation policy.
SETPOINT_DIM  = 2
SETPOINT_LOW  = np.array([-0.15, -0.25], dtype=np.float32)  # [pitch_ref, roll_ref]
SETPOINT_HIGH = np.array([ 0.15,  0.25], dtype=np.float32)


# ---------------------------------------------------------------------------
# Gains dataclass
# ---------------------------------------------------------------------------

@dataclass
class Gains:
    """All 16 PID gains in one place.

    RL interface:
        gains = Gains.from_array(actor_output_numpy)
        arr   = gains.to_array()
    """

    # tau_wheel = -(kp*(pitch-pitch_ref) + ki*i_pitch + kd*pitch_rate)
    pitch_kp: float = 80.0
    pitch_ki: float = 0.0
    pitch_kd: float = 50.0

    # tau_pelvis_y = -(kp*pelvis_y + kd*pelvis_y_vel)
    hip_kp: float = 80.0
    hip_kd: float = 10.0

    # tau_pelvis_x = -(kp*(roll-roll_ref) + ki*i_roll + kd*roll_rate)
    roll_kp: float = 30.0
    roll_ki: float = 0.0
    roll_kd: float = 15.0

    # pitch_ref = clip(kp*dist + ki*i_drive - kd*fwd_speed, 0, max_drive_lean)
    # defaults = 0 so RL starts from stable balance and discovers navigation
    nav_drive_kp: float = 0.0
    nav_drive_ki: float = 0.0
    nav_drive_kd: float = 0.0

    # roll_ref = -clip(kp*heading_err + ki*i_heading + kd*heading_derr, ±max_heading_lean)
    nav_heading_kp: float = 0.0
    nav_heading_ki: float = 0.0
    nav_heading_kd: float = 0.0

    # saturation on pitch_ref and roll_ref (rad)
    max_drive_lean:   float = 0.05
    max_heading_lean: float = 0.1

    # anti-windup clamp limits for each integrator
    pitch_i_max:       float = 0.1
    roll_i_max:        float = 0.1
    nav_drive_i_max:   float = 0.05
    nav_heading_i_max: float = 0.1

    # episode ends (success) when wheel is within this radius of target (m)
    arrival_radius: float = 0.45

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "Gains":
        g = cls()
        for name, val in zip(GAIN_NAMES, arr):
            setattr(g, name, float(val))
        return g

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in GAIN_NAMES], dtype=np.float32)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

class Actor(nn.Module):
    """Gaussian policy that outputs PID gains for SAC gain scheduling.

    Input  : state vector (STATE_DIM,) = obs ++ pid_features
    Output : (mean, log_std) each of shape (GAIN_DIM,)

    Output gains are tanh-squashed then linearly rescaled to [GAIN_LOW, GAIN_HIGH].
    Use mean_gains() at deployment, sample() during training.
    """

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        gain_dim: int = GAIN_DIM,
        hidden_dim: int = 256,
        gain_delta_max: np.ndarray = GAIN_DELTA_MAX,
    ):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
        )
        self.mean_head    = nn.Linear(hidden_dim, gain_dim)
        self.log_std_head = nn.Linear(hidden_dim, gain_dim)

        self.register_buffer("gain_delta_max", torch.tensor(gain_delta_max))

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mean    = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reparameterized sample with tanh squashing. Returns (gains, log_prob)."""
        mean, log_std = self.forward(state)
        std    = log_std.exp()
        z      = mean + std * torch.randn_like(mean)
        tanh_z = torch.tanh(z)
        log_prob = (
            torch.distributions.Normal(mean, std).log_prob(z)
            - torch.log(1.0 - tanh_z.pow(2) + 1e-6)
        ).sum(dim=-1, keepdim=True)
        return self._denormalize(tanh_z), log_prob

    def mean_gains(self, state: torch.Tensor) -> torch.Tensor:
        """Deterministic gains for deployment (no sampling)."""
        mean, _ = self.forward(state)
        return self._denormalize(torch.tanh(mean))

    def _denormalize(self, t: torch.Tensor) -> torch.Tensor:
        """Map t ∈ [-1, 1] → [-GAIN_DELTA_MAX, +GAIN_DELTA_MAX]."""
        return t * self.gain_delta_max


class Critic(nn.Module):
    """Double Q-network for SAC (Q1 and Q2 share this module).

    Input  : state (STATE_DIM,) concatenated with gains (GAIN_DIM,)
    Output : Q1, Q2 — both scalars
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        gain_dim: int = GAIN_DIM,
        hidden_dim: int = 256,
    ):
        super().__init__()
        in_dim = state_dim + gain_dim

        def _mlp() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = _mlp()
        self.q2 = _mlp()

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class UnicycleController:
    """Cascade PID controller with optional SAC gain-scheduling network.

    Without a checkpoint the default Gains are used.
    With a checkpoint the Actor replaces self.gains at every step.

    Checkpoint formats accepted:
        torch.save(actor.state_dict(), path)
        torch.save({"actor": actor.state_dict(), ...}, path)
    """

    def __init__(
        self,
        gains: Optional[Gains] = None,
        checkpoint: Optional[str | Path] = None,
    ):
        self.gains = gains if gains is not None else Gains()
        self._default_gains = Gains().to_array()   # fixed reference for additive delta
        self._dt   = 0.02  # policy_dt from UnicycleEnvConfig
        self._actor: Optional[Actor] = None
        self._last_pid_features = np.zeros(PID_FEATURES_DIM, dtype=np.float32)

        if checkpoint is not None:
            self._load_actor(Path(checkpoint))

        self.reset()

    def reset(self) -> None:
        self._prev_heading_err: float = 0.0
        self._i_pitch:   float = 0.0  # pitch balance integrator
        self._i_roll:    float = 0.0  # roll balance integrator
        self._i_drive:   float = 0.0  # navigation drive integrator
        self._i_heading: float = 0.0  # navigation heading integrator
        self._last_pid_features = np.zeros(PID_FEATURES_DIM, dtype=np.float32)

    def __call__(
        self,
        obs: np.ndarray,
        setpoints: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute torques.

        Args:
            obs: raw unicycle observation (21,)
            setpoints: optional [pitch_ref, roll_ref] from RL agent.
                       If None, computes setpoints from nav PID gains.
        """
        g = self.gains

        # unpack observation
        target_x, target_y = obs[0], obs[1]
        x, y           = obs[2], obs[3]
        qw, qx, qy, qz = obs[5], obs[6], obs[7], obs[8]
        pelvis_y       = obs[10]
        vx, vy         = obs[12], obs[13]
        pelvis_y_vel   = obs[19]
        pitch_rate     = obs[16]  # root_omega_y — body pitch angular velocity
        roll_rate      = obs[15]  # root_omega_x — body roll angular velocity

        # body lean angles derived from wheel free-joint quaternion
        pitch = float(np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))
        roll  = float(np.arcsin(np.clip(2.0 * (qw * qx + qy * qz), -1.0, 1.0)))

        # navigation error signals (always computed for pid_features)
        dx, dy = target_x - x, target_y - y
        dist   = float(np.hypot(dx, dy))

        heading_target = np.arctan2(dy, dx)
        heading_now    = _wheel_heading(qw, qx, qy, qz)
        heading_err    = _wrap(heading_target - heading_now)
        heading_derr   = (heading_err - self._prev_heading_err) / self._dt
        fwd_speed      = float(np.cos(heading_now) * vx + np.sin(heading_now) * vy)

        # outer loop: lean setpoints from RL agent or nav PID gains
        if dist < g.arrival_radius:
            pitch_ref = 0.0
            roll_ref  = 0.0
            self._i_drive   = 0.0
            self._i_heading = 0.0
        elif setpoints is not None:
            pitch_ref = float(setpoints[0])
            roll_ref  = float(setpoints[1])
        else:
            # optional: update gains from trained actor
            if self._actor is not None:
                feats = self.pid_features(dist, heading_err, heading_derr, fwd_speed)
                state = np.concatenate([obs.astype(np.float32), feats])
                with torch.no_grad():
                    delta = self._actor.mean_gains(
                        torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                    ).squeeze(0).numpy()
                gains_arr = np.clip(self._default_gains + delta, GAIN_LOW, GAIN_HIGH)
                self.gains = Gains.from_array(gains_arr)
                g = self.gains

            self._i_drive = float(np.clip(
                self._i_drive + dist * self._dt,
                -g.nav_drive_i_max, g.nav_drive_i_max,
            ))
            self._i_heading = float(np.clip(
                self._i_heading + heading_err * self._dt,
                -g.nav_heading_i_max, g.nav_heading_i_max,
            ))
            pitch_ref = float(np.clip(
                g.nav_drive_kp * dist + g.nav_drive_ki * self._i_drive - g.nav_drive_kd * fwd_speed,
                0.0, g.max_drive_lean,
            ))
            roll_ref = float(np.clip(
                -(g.nav_heading_kp * heading_err + g.nav_heading_ki * self._i_heading + g.nav_heading_kd * heading_derr),
                -g.max_heading_lean, g.max_heading_lean,
            ))

        # inner loop: pitch balance via wheel torque
        pitch_err = pitch - pitch_ref
        self._i_pitch = float(np.clip(
            self._i_pitch + pitch_err * self._dt,
            -g.pitch_i_max, g.pitch_i_max,
        ))
        tau_wheel = -(g.pitch_kp * pitch_err + g.pitch_ki * self._i_pitch + g.pitch_kd * pitch_rate)

        # inner loop: keep hip joint at zero (decouples upper body from wheel tilt)
        tau_pelvis_y = -(g.hip_kp * pelvis_y + g.hip_kd * pelvis_y_vel)

        # inner loop: roll balance / steering via pelvis_x torque
        roll_err = roll - roll_ref
        self._i_roll = float(np.clip(
            self._i_roll + roll_err * self._dt,
            -g.roll_i_max, g.roll_i_max,
        ))
        tau_pelvis_x = -(g.roll_kp * roll_err + g.roll_ki * self._i_roll + g.roll_kd * roll_rate)

        self._prev_heading_err  = heading_err
        self._last_pid_features = self.pid_features(dist, heading_err, heading_derr, fwd_speed)

        return np.array([tau_pelvis_y, tau_pelvis_x, tau_wheel])

    def pid_features(
        self,
        dist: float,
        heading_err: float,
        heading_derr: float,
        fwd_speed: float,
    ) -> np.ndarray:
        """8-dim PID state vector appended to obs as network input."""
        return np.array([
            self._i_pitch, self._i_roll, self._i_drive, self._i_heading,
            dist, heading_err, heading_derr, fwd_speed,
        ], dtype=np.float32)

    def _load_actor(self, path: Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = ckpt.get("actor", ckpt)
        actor = Actor()
        actor.load_state_dict(state_dict)
        actor.eval()
        self._actor = actor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wheel_heading(qw: float, qx: float, qy: float, qz: float) -> float:
    """World-frame yaw of the wheel body (direction it rolls toward)."""
    fwd_x = 1.0 - 2.0 * (qy * qy + qz * qz)
    fwd_y = 2.0 * (qx * qy + qw * qz)
    return float(np.arctan2(fwd_y, fwd_x))


def _wrap(angle: float) -> float:
    """Wrap angle to [-π, π]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
