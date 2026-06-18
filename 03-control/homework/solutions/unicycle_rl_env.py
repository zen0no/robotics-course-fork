"""Gym environment for SAC gain-scheduling of the unicycle PID controller.

The RL agent sets all PID gains at each step; the PID controller computes
the actual motor torques. This separates the gain-scheduling problem from
low-level torque control.

Observation : unicycle obs (21) ++ PID features (8)  →  shape (29,)
Action      : gain vector in physical units            →  shape (16,)
Reward      : +1 success | -1 fall/timeout | -0.01*dist per step (dense shaping)
"""
from __future__ import annotations

import random
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from lib.unicycle import UnicycleEnv, UnicycleEnvConfig, FIXED_TARGET_CASES
from solutions.unicycle import (
    UnicycleController,
    SETPOINT_DIM,
    SETPOINT_LOW,
    SETPOINT_HIGH,
    PID_FEATURES_DIM,
    STATE_DIM,
)


class GainSchedulingEnv(gym.Env):
    """Unicycle environment where the action is the full PID gain vector.

    Args:
        randomize_target: If True, sample target uniformly from FIXED_TARGET_CASES
                          at each reset. If False, cycle through them in order.
        config:           Override UnicycleEnvConfig (e.g. time_limit, success_radius).
        dense_reward_scale: Weight of the per-step distance penalty. Set to 0
                            for purely sparse reward.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        randomize_target: bool = True,
        config: Optional[UnicycleEnvConfig] = None,
        progress_scale: float = 1.0,
        survival_bonus: float = 0.005,
    ):
        super().__init__()
        self.randomize_target    = randomize_target
        self.progress_scale      = progress_scale
        self.survival_bonus      = survival_bonus
        self._config             = config or UnicycleEnvConfig(debug=True)
        self._episode_idx        = 0
        self._prev_dist: float   = 0.0

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(STATE_DIM,), dtype=np.float32
        )
        # action = [pitch_ref, roll_ref] lean setpoints in radians
        self.action_space = spaces.Box(
            low=SETPOINT_LOW, high=SETPOINT_HIGH, dtype=np.float32
        )

        self._base_env   = UnicycleEnv(self._config)
        self._controller = UnicycleController()
        self._last_unicycle_obs: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if options is None:
            options = {}

        if "target_xy" not in options:
            if self.randomize_target:
                options["target_xy"] = random.choice(FIXED_TARGET_CASES)
            else:
                options["target_xy"] = FIXED_TARGET_CASES[self._episode_idx % len(FIXED_TARGET_CASES)]
                self._episode_idx += 1

        obs, info = self._base_env.reset(options=options)
        self._controller.reset()
        self._last_unicycle_obs = obs
        self._prev_dist = info.get("distance_to_target", 0.0)

        return self._rl_obs(obs), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self._last_unicycle_obs is not None, "call reset() first"

        torques = self._controller(self._last_unicycle_obs, setpoints=action)

        obs, reward, terminated, truncated, info = self._base_env.step(torques)
        self._last_unicycle_obs = obs

        curr_dist = info["distance_to_target"]
        shaped = self._shape_reward(reward, info, terminated, truncated, curr_dist)
        self._prev_dist = curr_dist
        return self._rl_obs(obs), shaped, terminated, truncated, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _rl_obs(self, unicycle_obs: np.ndarray) -> np.ndarray:
        return np.concatenate([
            unicycle_obs.astype(np.float32),
            self._controller._last_pid_features,
        ])

    def _shape_reward(
        self, reward: float, info: dict, terminated: bool, truncated: bool, curr_dist: float
    ) -> float:
        if terminated or truncated:
            return float(reward)

        delta_dist = self._prev_dist - curr_dist  # positive when moving toward target
        return self.progress_scale * delta_dist
