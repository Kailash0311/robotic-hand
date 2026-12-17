"""Video of the policy learned from nothing (train.py --staged) on four unseen balls.

Usage:
    ../finger-sim/.venv/bin/python scratch_video.py --name stage1
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from compare_video import label
from env import GraspEnv

HERE = Path(__file__).parent


def make(**kw):
    e = GraspEnv(staged=True, **kw)
    e.set_start_height(0.06)
    return e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="stage1")
    args = ap.parse_args()
    d = HERE / "output" / "rl" / args.name
    d = d if d.exists() else HERE / "models" / args.name
    vn = VecNormalize.load(str(d / "vecnorm.pkl"), DummyVecEnv([make]))
    vn.training = False
    model = PPO.load(d / "model", device="cpu")
    cases = [(dict(size=(1.2, 1.25)), "big ball", 1), (dict(mass=(2.5, 3.0)), "heavy ball", 2),
             (dict(friction=(0.4, 0.45)), "slippery ball", 3), (dict(), "random ball", 4)]
    tiles = []
    for kw, text, seed in cases:
        env = make(**kw)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = (-0.03, 0.0, -0.03)
        cam.distance, cam.azimuth, cam.elevation = 0.42, 125, -12
        r = mujoco.Renderer(env.m, 360, 640)
        obs, _ = env.reset(seed=50_000_000 + seed)
        frames, done = [], False
        while not done:
            r.update_scene(env.d, cam)
            frames.append(r.render())
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        ok = info["success"]
        frames = [label(f, text) for f in frames[:-1]] + [label(frames[-1], text, ok)] * 26
        tiles.append(frames)
    n = max(len(t) for t in tiles)
    tiles = [t + [t[-1]] * (n - len(t)) for t in tiles]
    path = HERE / "output" / "learned_from_scratch.mp4"
    with imageio.get_writer(path, fps=25, codec="libx264", quality=8, macro_block_size=1) as w:
        for a, b, c, e in zip(*tiles):
            w.append_data(np.concatenate([np.concatenate([a, b], 1), np.concatenate([c, e], 1)], 0))
    print("wrote", path)
