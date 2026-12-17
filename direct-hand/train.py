"""Train the hand to pick up the ball by trial and error (PPO, CPU only).

PPO in one paragraph: run the current policy in many simulated copies at
once, score what happened with the reward, then nudge the neural network so
actions that led to more reward than expected become more likely. Repeat
millions of times.

Usage:
    ../finger-sim/.venv/bin/python train.py --steps 30000000 --name run1
Writes output/rl/<name>/: progress.csv, model.zip, vecnorm.pkl
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from env import GraspEnv, ResidualGraspEnv

HERE = Path(__file__).parent


class Progress(BaseCallback):
    """Every rollout: write episode success rate, lift and reward to a CSV."""

    def __init__(self, path, save_every=2_000_000, staged=False):
        super().__init__()
        self.staged, self.height = staged, 0.0
        self.path, self.save_every, self.next_save = path, save_every, save_every
        self.done_success, self.done_lift, self.done_ret = [], [], []
        self.ret = None
        self.t0 = time.time()

    def _on_training_start(self):
        self.ret = np.zeros(self.training_env.num_envs)
        with open(self.path / "progress.csv", "w") as f:
            csv.writer(f).writerow(["steps", "minutes", "episodes", "success_rate", "mean_lift_mm", "mean_return", "start_height"])

    def _on_step(self):
        self.ret += self.locals["rewards"]
        for i, done in enumerate(self.locals["dones"]):
            if done:
                info = self.locals["infos"][i]
                self.done_success.append(info.get("success", False))
                self.done_lift.append(info.get("lift", 0.0))
                self.done_ret.append(self.ret[i])
                self.ret[i] = 0
        return True

    def _on_rollout_end(self):
        if not self.done_success:
            return
        row = [self.num_timesteps, round((time.time() - self.t0) / 60, 1), len(self.done_success),
               round(float(np.mean(self.done_success)), 3), round(1000 * float(np.mean(self.done_lift)), 1),
               round(float(np.mean(self.done_ret)), 2)]
        if self.staged and row[3] > 0.6 and self.height < 0.06:
            # Doing well: start the next attempts a centimetre higher.
            self.height = round(self.height + 0.01, 3)
            self.training_env.env_method("set_start_height", self.height)
        row.append(self.height)
        with open(self.path / "progress.csv", "a") as f:
            csv.writer(f).writerow(row)
        print(*row, flush=True)
        self.done_success, self.done_lift, self.done_ret = [], [], []
        if self.num_timesteps >= self.next_save:
            self.model.save(self.path / "model")
            self.training_env.save(str(self.path / "vecnorm.pkl"))
            self.next_save += self.save_every


def make(seed, residual=False, **kw):
    def f():
        e = (ResidualGraspEnv if residual else GraspEnv)(**kw)
        e.reset(seed=seed)
        return e
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--name", default="run1")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--residual", action="store_true", help="learn corrections on top of the script")
    ap.add_argument("--staged", action="store_true", help="from scratch, with staged practice")
    ap.add_argument("--natural", action="store_true", help="score natural-looking grasps (see env.py)")
    ap.add_argument("--camera-noise", type=float, default=0.0, help="metres; see env.py")
    ap.add_argument("--from", dest="init", help="start from this run's model (fine-tune)")
    ap.add_argument("--hints-only", action="store_true",
                    help="with --staged: keep the reward hints but start at the full 6 cm from the beginning")
    args = ap.parse_args()
    torch.set_num_threads(2)
    out = HERE / "output" / "rl" / args.name
    out.mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make(1000 * i, residual=args.residual, randomize=not args.no_randomize,
                               **({"staged": True} if args.staged else {}),
                               **({"natural": True} if args.natural else {}),
                               **({"camera_noise": args.camera_noise} if args.camera_noise else {})) for i in range(args.envs)])
    if args.init:
        src = HERE / "models" / args.init
        venv = VecNormalize.load(str(src / "vecnorm.pkl"), venv)
        model = PPO.load(src / "model", env=venv, device="cpu")
    elif args.resume:
        venv = VecNormalize.load(str(out / "vecnorm.pkl"), venv)
        model = PPO.load(out / "model", env=venv, device="cpu")
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10, gamma=0.99)
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=4096, n_epochs=5, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5,
                    max_grad_norm=0.5, target_kl=0.02,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]),
                                       log_std_init=-1.5 if args.residual else -0.5),
                    device="cpu", seed=0, verbose=0)
    prog = Progress(out, staged=args.staged and not args.hints_only)
    if args.hints_only:
        venv.env_method("set_start_height", 0.06)
        prog.height = 0.06
    model.learn(args.steps, callback=prog, reset_num_timesteps=not args.resume)
    model.save(out / "model")
    venv.save(str(out / "vecnorm.pkl"))
    print("done", flush=True)
