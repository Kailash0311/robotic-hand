"""Seeing the ball: a small neural network that finds it in camera images.

The policies so far were told where the ball is. Here the robot's own camera
(`eye`, fixed in front of the work area) takes a 64x64 colour image every
40 ms, and a small convolutional network estimates the ball's position from
it. The grasp policy then uses that estimate instead of the true position.

    collect - run grasp policies on random balls (with a little extra
              randomness so the views vary), save images + true positions
    train   - fit the network (supervised: image in, position out)
    test    - pick-up success with the network's estimate, on unseen balls
    video   - the scene and the robot camera's view side by side

Usage:
    ../finger-sim/.venv/bin/python vision.py collect --episodes 640
    ../finger-sim/.venv/bin/python vision.py train
    ../finger-sim/.venv/bin/python vision.py test --policy cam1
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).parent
DATA = HERE / "output" / "vision"
RES = 64
CENTER = np.array([-0.03, 0.0, -0.06])  # positions are predicted relative to this, in cm
SCALE = 100.0


class BallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.ReLU(),   # 32x32
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # 16x16
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),  # 8x8
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),  # 4x4
            nn.Flatten(), nn.Linear(64 * 16, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, x):  # x: (N, 64, 64, 3) uint8
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return self.net(x)


def load_policy(name):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from env import GraspEnv
    d = HERE / "models" / name
    vn = VecNormalize.load(str(d / "vecnorm.pkl"), DummyVecEnv([lambda: GraspEnv(staged=True)]))
    vn.training = False
    return PPO.load(d / "model", device="cpu"), vn


def make_env(**kw):
    from env import GraspEnv
    e = GraspEnv(staged=True, **kw)
    e.set_start_height(0.06)
    return e


def collect_worker(args):
    seeds, policy = args
    torch.set_num_threads(1)
    model, vn = load_policy(policy)
    env = make_env(camera_noise=0.01)
    r = mujoco.Renderer(env.m, RES, RES)
    imgs, pos = [], []
    rng = np.random.default_rng(seeds[0])
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        jitter = rng.uniform(0, 0.6)  # some episodes wander more, for more varied views
        done = False
        while not done:
            r.update_scene(env.d, "eye")
            imgs.append(r.render().copy())
            pos.append(env.d.xpos[env.ball_body].copy())
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            a = np.clip(a + rng.normal(0, jitter, a.shape), -1, 1)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    return np.array(imgs, np.uint8), np.array(pos, np.float32)


def collect(episodes, policy):
    DATA.mkdir(parents=True, exist_ok=True)
    chunks = [(list(range(60_000_000 + i, 60_000_000 + episodes, 8)), policy) for i in range(8)]
    with Pool(8) as pool:
        out = pool.map(collect_worker, chunks)
    imgs = np.concatenate([o[0] for o in out])
    pos = np.concatenate([o[1] for o in out])
    np.savez_compressed(DATA / "data.npz", imgs=imgs, pos=pos)
    print("frames", len(imgs))


def train(epochs):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    d = np.load(DATA / "data.npz")
    x = torch.from_numpy(d["imgs"])
    y = torch.from_numpy((d["pos"] - CENTER) * SCALE).float()
    n = len(x)
    idx = torch.randperm(n)
    val, tr = idx[: n // 10], idx[n // 10:]
    net = BallNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    log = []
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 256):
            b = perm[i: i + 256]
            xb = x[b]
            # brightness / colour jitter so the network does not rely on exact shades
            xb = (xb.float() * torch.empty(len(b), 1, 1, 3).uniform_(0.8, 1.2)).clamp(0, 255).to(torch.uint8)
            loss = nn.functional.smooth_l1_loss(net(xb), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            err = torch.cat([(net(x[val[i: i + 1024]]) - y[val[i: i + 1024]]).norm(dim=1)
                             for i in range(0, len(val), 1024)])
        row = dict(epoch=ep + 1, median_mm=float(err.median() * 10), p90_mm=float(err.quantile(0.9) * 10))
        log.append(row)
        print(row, flush=True)
    torch.save(net.state_dict(), HERE / "models" / "ballnet.pt")
    (HERE / "output" / "vision_train.json").write_text(json.dumps(log, indent=1))


def test_worker(args):
    which, seeds, policy, use_net = args
    torch.set_num_threads(1)
    from evaluate import SETS
    model, vn = load_policy(policy)
    kw = dict(SETS[which])
    kw.pop("offset_min", None)
    env = make_env(**kw)
    errs = []
    if use_net:
        net = BallNet()
        net.load_state_dict(torch.load(HERE / "models" / "ballnet.pt"))
        net.eval()
        r = mujoco.Renderer(env.m, RES, RES)

        def estimate(e):
            r.update_scene(e.d, "eye")
            with torch.no_grad():
                p = net(torch.from_numpy(r.render().copy())[None])[0].numpy() / SCALE + CENTER
            errs.append(float(np.linalg.norm(p - e.d.xpos[e.ball_body])))
            return p
        env.estimator = estimate
    ok = 0
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        ok += info["success"]
    return ok, errs


def test(policy, episodes):
    from evaluate import SETS
    results = {}
    with Pool(8) as pool:
        for which in SETS:
            row = {}
            for use_net in (False, True):
                chunks = [(which, list(range(10_000_000 + i, 10_000_000 + episodes, 8)), policy, use_net)
                          for i in range(8)]
                out = pool.map(test_worker, chunks)
                row["camera" if use_net else "exact"] = sum(o[0] for o in out)
                if use_net:
                    errs = np.concatenate([o[1] for o in out]) * 1000
                    row["median_error_mm"] = round(float(np.median(errs)), 1)
            results[which] = row
            print(which, row, flush=True)
    (HERE / "output" / f"vision_test_{policy}.json").write_text(json.dumps(results, indent=1))


def video(policy="cam1", seeds=(10_000_003, 10_000_011, 10_000_020)):
    """Scene on the left, the robot camera's 64x64 view (enlarged) on the right."""
    import imageio.v2 as imageio
    from compare_video import label
    model, vn = load_policy(policy)
    env = make_env()
    net = BallNet()
    net.load_state_dict(torch.load(HERE / "models" / "ballnet.pt"))
    net.eval()
    eye = mujoco.Renderer(env.m, RES, RES)
    scene = mujoco.Renderer(env.m, 360, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (-0.03, 0.0, -0.05)
    cam.distance, cam.azimuth, cam.elevation = 0.40, 125, -12
    shown = {}

    def estimate(e):
        eye.update_scene(e.d, "eye")
        img = eye.render().copy()
        shown["img"] = img
        with torch.no_grad():
            p = net(torch.from_numpy(img)[None])[0].numpy() / SCALE + CENTER
        shown["err"] = 1000 * np.linalg.norm(p - e.d.xpos[e.ball_body])
        return p
    env.estimator = estimate
    frames = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            scene.update_scene(env.d, cam)
            left = label(scene.render(), "what happens")
            big = np.kron(shown["img"], np.ones((5, 5, 1), np.uint8))[:, :, :3]
            big = np.pad(big, ((20, 20), (0, 0), (0, 0)))
            right = label(big, f"robot camera · off by {shown['err']:.0f} mm")
            frames.append(np.concatenate([left, right], 1))
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        frames.extend([frames[-1]] * 20)
    path = HERE / "output" / "camera_grasp.mp4"
    with imageio.get_writer(path, fps=25, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "test", "video"])
    ap.add_argument("--episodes", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--policy", default="cam1")
    args = ap.parse_args()
    if args.cmd == "collect":
        collect(args.episodes, args.policy)
    elif args.cmd == "train":
        train(args.epochs)
    elif args.cmd == "video":
        video(args.policy)
    else:
        test(args.policy, args.episodes if args.episodes != 640 else 200)
