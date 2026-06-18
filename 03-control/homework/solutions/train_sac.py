"""SAC training for unicycle PID gain scheduling.

Usage:
    python solutions/train_sac.py
    python solutions/train_sac.py --max_steps 2_000_000 --device cuda
    python solutions/train_sac.py --checkpoint runs/sac/ckpt_0500000.pt  # resume
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Make sure the homework root is on the path when running as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.unicycle import FIXED_TARGET_CASES
from solutions.unicycle import Actor, Critic, SETPOINT_DIM, SETPOINT_LOW, SETPOINT_HIGH, STATE_DIM
from solutions.unicycle_rl_env import GainSchedulingEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm().item() ** 2
    return total ** 0.5


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buf: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ) -> None:
        self._buf.append((
            state.astype(np.float32),
            action.astype(np.float32),
            np.float32(reward),
            next_state.astype(np.float32),
            np.float32(done),
        ))

    def sample(self, batch_size: int, device: torch.device):
        batch = random.sample(self._buf, batch_size)
        s, a, r, ns, d = zip(*batch)

        def to(x):
            return torch.tensor(np.stack(x), device=device)

        return to(s), to(a), to(r).unsqueeze(1), to(ns), to(d).unsqueeze(1)

    def __len__(self) -> int:
        return len(self._buf)


# ---------------------------------------------------------------------------
# SAC agent
# ---------------------------------------------------------------------------

class SAC:
    def __init__(
        self,
        state_dim: int = STATE_DIM,
        gain_dim: int = SETPOINT_DIM,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        critic_lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
        learn_alpha: bool = True,
        max_grad_norm: float = 10.0,
        device: str = "cpu",
    ):
        self.gamma         = gamma
        self.tau           = tau
        self.learn_alpha   = learn_alpha
        self.max_grad_norm = max_grad_norm
        self.gain_dim      = gain_dim
        self.device        = torch.device(device)

        setpoint_delta_max = (SETPOINT_HIGH - SETPOINT_LOW) / 2.0
        self.actor  = Actor(state_dim, gain_dim, hidden_dim, setpoint_delta_max).to(self.device)
        self.critic = Critic(state_dim, gain_dim, hidden_dim).to(self.device)

        self.critic_target = Critic(state_dim, gain_dim, hidden_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_opt  = torch.optim.Adam(self.actor.parameters(),  lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        if learn_alpha:
            self.log_alpha  = torch.tensor(np.log(init_alpha), dtype=torch.float32, requires_grad=True, device=self.device)
            self.alpha_opt  = torch.optim.Adam([self.log_alpha], lr=lr)
            self.target_entropy = float(-gain_dim)  # standard SAC heuristic: -|A|
        else:
            self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, device=self.device)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        if deterministic:
            action = self.actor.mean_gains(s)
        else:
            action, _ = self.actor.sample(s)
        return action.squeeze(0).cpu().numpy()

    def update(self, buffer: ReplayBuffer, batch_size: int) -> dict[str, float]:
        s, a, r, ns, d = buffer.sample(batch_size, self.device)

        # --- critic ---
        with torch.no_grad():
            na, log_prob = self.actor.sample(ns)
            q1_t, q2_t  = self.critic_target(ns, na)
            # normalize log_prob by action dim to keep entropy bonus scale-invariant
            log_prob_norm = log_prob / self.gain_dim
            q_target = r + self.gamma * (1.0 - d) * (torch.min(q1_t, q2_t) - self.alpha * log_prob_norm)

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        critic_grad_norm = _grad_norm(self.critic)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        # --- actor ---
        new_a, log_prob = self.actor.sample(s)
        _, log_std = self.actor.forward(s)
        actor_std = log_std.exp().mean().item()
        q1_new, q2_new  = self.critic(s, new_a)
        log_prob_norm = log_prob / self.gain_dim
        actor_loss = (self.alpha.detach() * log_prob_norm - torch.min(q1_new, q2_new)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        actor_grad_norm = _grad_norm(self.actor)
        self.actor_opt.step()

        # --- alpha ---
        alpha_loss = torch.tensor(0.0, device=self.device)
        if self.learn_alpha:
            alpha_loss = -(self.log_alpha * (log_prob_norm + self.target_entropy / self.gain_dim).detach()).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

        # --- soft target update ---
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.mul_(1.0 - self.tau).add_(p.data * self.tau)

        return {
            "critic_loss":      critic_loss.item(),
            "actor_loss":       actor_loss.item(),
            "alpha_loss":       alpha_loss.item(),
            "alpha":            self.alpha.item(),
            "critic_grad_norm": critic_grad_norm,
            "actor_grad_norm":  actor_grad_norm,
            "actor_std":        actor_std,
        }

    def save(self, path: Path) -> None:
        torch.save({
            "actor":  self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)
        print(f"saved → {path}")

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic"])
        print(f"loaded ← {path}")


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

def evaluate(agent: SAC, n_episodes: int = len(FIXED_TARGET_CASES)) -> float:
    env = GainSchedulingEnv(randomize_target=False)
    successes = 0
    for i in range(n_episodes):
        target = FIXED_TARGET_CASES[i % len(FIXED_TARGET_CASES)]
        state, _ = env.reset(options={"target_xy": target})
        done = False
        while not done:
            action = agent.select_action(state, deterministic=True)
            state, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        if info["status"] == "success":
            successes += 1
    return successes / n_episodes


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env    = GainSchedulingEnv(randomize_target=True)
    agent  = SAC(device=args.device, hidden_dim=args.hidden_dim, max_grad_norm=args.max_grad_norm, critic_lr=args.critic_lr,
                 init_alpha=args.init_alpha, learn_alpha=not args.no_learn_alpha, gain_dim=SETPOINT_DIM)
    buffer = ReplayBuffer(args.replay_size)

    if args.checkpoint:
        agent.load(Path(args.checkpoint))

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    state, _ = env.reset()
    total_steps = 0
    episode     = 0
    ep_reward   = 0.0
    ep_steps    = 0

    print(f"SAC | state_dim={STATE_DIM} action_dim={SETPOINT_DIM} [pitch_ref, roll_ref] device={args.device}")
    print(f"     replay={args.replay_size} batch={args.batch_size} warmup={args.warmup_steps}")

    while total_steps < args.max_steps:
        if total_steps < args.warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        buffer.push(state, action, reward, next_state, float(done))

        state      = next_state
        ep_reward += reward
        ep_steps   += 1
        total_steps += 1

        if done:
            episode += 1
            if episode % args.log_episodes == 0:
                warmup_tag = " [warmup]" if total_steps < args.warmup_steps else ""
                print(f"  ep={episode:5d}  steps={ep_steps:4d}  reward={ep_reward:.3f}  status={info['status']}{warmup_tag}")
            state, _ = env.reset()
            ep_reward = 0.0
            ep_steps  = 0

        if len(buffer) >= args.batch_size and total_steps >= args.warmup_steps:
            metrics = agent.update(buffer, args.batch_size)

            if total_steps % args.log_every == 0:
                print(
                    f"step={total_steps:8d}  ep={episode:5d}  "
                    f"critic={metrics['critic_loss']:.4f}  "
                    f"actor={metrics['actor_loss']:.4f}  "
                    f"α={metrics['alpha']:.4f}  "
                    f"∇critic={metrics['critic_grad_norm']:.3f}  "
                    f"∇actor={metrics['actor_grad_norm']:.3f}  "
                    f"std={metrics['actor_std']:.3f}"
                )

        if total_steps % args.eval_every == 0:
            sr = evaluate(agent)
            print(f"  >> eval  success_rate={sr:.2f}  (step {total_steps})")

        if total_steps % args.save_every == 0:
            agent.save(save_dir / f"ckpt_{total_steps:08d}.pt")

    agent.save(save_dir / "final.pt")
    print("Done.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAC gain scheduling for unicycle PID")
    p.add_argument("--max_steps",    type=int,   default=1_000_000)
    p.add_argument("--warmup_steps", type=int,   default=5_000)
    p.add_argument("--batch_size",   type=int,   default=256)
    p.add_argument("--replay_size",  type=int,   default=200_000)
    p.add_argument("--hidden_dim",   type=int,   default=256)
    p.add_argument("--eval_every",   type=int,   default=20_000)
    p.add_argument("--save_every",   type=int,   default=50_000)
    p.add_argument("--max_grad_norm", type=float, default=10.0)
    p.add_argument("--critic_lr",     type=float, default=1e-4)
    p.add_argument("--log_every",    type=int,   default=1_000)
    p.add_argument("--log_episodes", type=int,   default=10,
                   help="Print episode reward every N episodes")
    p.add_argument("--save_dir",     type=str,   default="runs/sac_gains")
    p.add_argument("--device",       type=str,   default="cpu")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--init_alpha",   type=float, default=0.2)
    p.add_argument("--no_learn_alpha", action="store_true",
                   help="Fix alpha at init_alpha instead of auto-tuning")
    p.add_argument("--checkpoint",   type=str,   default=None,
                   help="Resume from checkpoint path")
    return p.parse_args()


if __name__ == "__main__":
    train(_parse_args())
