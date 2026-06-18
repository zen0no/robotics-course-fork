"""Visualize a unicycle episode using MuJoCo passive viewer.

Usage:
    python solutions/visualize.py
    python solutions/visualize.py --target 2.0 0.0
    python solutions/visualize.py --checkpoint runs/sac_gains/final.pt
    python solutions/visualize.py --all_targets
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.unicycle import FIXED_TARGET_CASES, UnicycleEnv, UnicycleEnvConfig
from solutions.unicycle import UnicycleController


def run_episode(
    target_xy: tuple[float, float],
    checkpoint: str | None,
    playback_speed: float,
) -> None:
    env = UnicycleEnv(UnicycleEnvConfig(target_xy=target_xy, debug=True, time_limit=30.0))
    ctrl = UnicycleController(
        checkpoint=Path(checkpoint) if checkpoint else None
    )
    obs, _ = env.reset(options={"target_xy": target_xy})
    ctrl.reset()

    max_steps = int(env.config.time_limit / env.policy_dt)

    with mujoco.viewer.launch_passive(env.model, env.data) as v:
        v.cam.distance = 6.0
        v.cam.elevation = -20
        v.cam.azimuth = 120
        print(f"target={target_xy}  (close viewer window to continue)")
        for step in range(max_steps):
            torques = ctrl(obs)
            obs, _, terminated, truncated, info = env.step(torques)
            v.sync()
            time.sleep(env.policy_dt / playback_speed)
            if not v.is_running():
                break
            if terminated or truncated:
                print(
                    f"  step={step:3d}  status={info['status']}"
                    f"  dist={info['distance_to_target']:.3f}"
                    f"  com={info['com_height']:.3f}"
                )
                while v.is_running():
                    v.sync()
                    time.sleep(0.05)
                break


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=float, nargs=2, default=None,
                   metavar=("X", "Y"), help="Single target position")
    p.add_argument("--all_targets", action="store_true",
                   help="Run all fixed test targets sequentially")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path to actor checkpoint (.pt)")
    p.add_argument("--speed", type=float, default=1.0,
                   help="Playback speed multiplier")
    args = p.parse_args()

    if args.all_targets:
        targets = [list(t) for t in FIXED_TARGET_CASES]
    elif args.target:
        targets = [args.target]
    else:
        targets = [[2.0, 0.0]]

    for target in targets:
        run_episode(
            target_xy=tuple(target),
            checkpoint=args.checkpoint,
            playback_speed=args.speed,
        )


if __name__ == "__main__":
    main()
