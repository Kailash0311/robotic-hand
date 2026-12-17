"""Side-by-side video: the script alone vs the script plus learned corrections,
on unseen balls where the script fails.

Usage:
    ../finger-sim/.venv/bin/python compare_video.py --name res1
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import ResidualGraspEnv

HERE = Path(__file__).parent
FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)


def label(img, text, ok=None):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    box = dr.textbbox((0, 0), text, font=FONT)
    dr.rounded_rectangle((14, 14, 14 + box[2] + 20, 14 + box[3] + 14), 8, fill=(0, 0, 0))
    dr.text((24, 20), text, font=FONT, fill=(255, 255, 255))
    if ok is not None:
        t = "picked up" if ok else "failed"
        col = (60, 170, 90) if ok else (200, 70, 60)
        b = dr.textbbox((0, 0), t, font=FONT)
        dr.rounded_rectangle((14, 300, 14 + b[2] + 20, 300 + b[3] + 14), 8, fill=col)
        dr.text((24, 306), t, font=FONT, fill=(255, 255, 255))
    return np.asarray(im)


def rollout(env, seed, policy, model=None, vn=None):
    obs, _ = env.reset(seed=seed)
    frames, done = [env.render()], False
    while not done:
        if policy == "script":
            a = np.zeros(19)
        else:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, r, term, trunc, info = env.step(a)
        frames.append(env.render())
        done = term or trunc
    while len(frames) < env.max_steps + 1:
        frames.append(frames[-1])
    return frames, info["success"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="res1")
    ap.add_argument("--clips", type=int, default=3)
    args = ap.parse_args()
    d = HERE / "output" / "rl" / args.name
    d = d if d.exists() else HERE / "models" / args.name
    env = ResidualGraspEnv()
    vn = VecNormalize.load(str(d / "vecnorm.pkl"), DummyVecEnv([lambda: ResidualGraspEnv()]))
    vn.training = False
    model = PPO.load(d / "model", device="cpu")
    out, found, seed = [], 0, 20_000_000
    while found < args.clips and seed < 20_000_400:
        fs, ok_s = rollout(env, seed, "script")
        if not ok_s:
            fl, ok_l = rollout(env, seed, "learned", model, vn)
            if ok_l:
                found += 1
                for a, b in zip(fs, fl):
                    out.append(np.concatenate([label(a, "script only", ok_s if a is fs[-1] else None),
                                               label(b, "script + learned corrections",
                                                     ok_l if b is fl[-1] else None)], 1))
                # hold the last frame for a second with the verdicts
                last = np.concatenate([label(fs[-1], "script only", ok_s),
                                       label(fl[-1], "script + learned corrections", ok_l)], 1)
                out.extend([last] * 25)
        seed += 1
    path = HERE / "output" / "learned_vs_script.mp4"
    with imageio.get_writer(path, fps=25, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in out:
            w.append_data(f)
    print("clips", found, "wrote", path)
