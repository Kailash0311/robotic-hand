"""Test the script and a trained policy on balls never seen in training.

Two test sets, each with its own random seeds (training never used them):
    familiar            - balls drawn from the training ranges
    bigger              - x1.25-1.4 the nominal size (training: up to x1.25)
    more slippery       - friction 0.25-0.4 (training: 0.4-1.4)
    heavier             - x3-5 the nominal weight, 150-250 g (training: up to x3)
(A further-off-centre test was dropped: beyond about 11 mm the ball rolls
off its stand by itself before the hand arrives.)
Everything not named stays within the training ranges.

Usage:
    ../finger-sim/.venv/bin/python evaluate.py --name res1 [--episodes 300] [--video]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SETS = {
    "familiar": dict(),
    "bigger": dict(size=(1.25, 1.4)),
    "more slippery": dict(friction=(0.25, 0.4)),
    "heavier": dict(mass=(3.0, 5.0)),
}


KIND = {"value": "residual"}


def make_env(which, kind=None):
    from env import GraspEnv, ResidualGraspEnv
    kind = kind or KIND["value"]
    kw = dict(SETS[which])
    off_min = kw.pop("offset_min", 0.0)
    if kind == "residual":
        e = ResidualGraspEnv(**kw)
    else:  # learned from scratch with staged practice: test from the highest start
        e = GraspEnv(staged=True, **kw)
        e.set_start_height(0.06)
    e.offset_min = off_min
    return e


def episode(args):
    which, seed, name, kind = args
    KIND["value"] = kind
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    env = make_env(which)
    out = {}
    for policy in (("script", "learned") if kind == "residual" else ("learned",)):
        obs, _ = env.reset(seed=seed)
        if policy == "learned":
            if not hasattr(episode, "cache"):
                d = HERE / "output" / "rl" / name
                d = d if d.exists() else HERE / "models" / name
                vn = VecNormalize.load(str(d / "vecnorm.pkl"), DummyVecEnv([lambda: make_env(which)]))
                vn.training = False
                episode.cache = (PPO.load(d / "model", device="cpu"), vn)
            model, vn = episode.cache
        done = False
        while not done:
            if policy == "script":
                a = np.zeros(19)
            else:
                a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
                a = a[0]
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        out[policy] = bool(info["success"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="res1")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--scratch", action="store_true", help="policy learned from scratch (train.py --staged)")
    args = ap.parse_args()
    results = {}
    with Pool(8) as pool:
        for which in SETS:
            rows = pool.map(episode, [(which, 10_000_000 + k, args.name, "scratch" if args.scratch else "residual")
                                      for k in range(args.episodes)])
            results[which] = {p: sum(r[p] for r in rows) for p in rows[0]}
            print(which, {p: f"{v}/{args.episodes}" for p, v in results[which].items()}, flush=True)
    (HERE / "output" / f"eval_{args.name}.json").write_text(json.dumps(results, indent=1))
