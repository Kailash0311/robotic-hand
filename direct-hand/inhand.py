"""Turning a ball inside the hand (in-hand manipulation), learned by trial and error.

The hand is turned palm up with a ball resting in it. The goal: spin the
ball about the vertical axis, continuously, without dropping it. Only the
fingers and thumb may move; the hand itself stays still. This is the kind
of skill the project set out to tackle, and the kind of thing learned
hand controllers are trained for.

Every 40 ms the policy sees the joints (angles, speeds, targets), where the
ball is relative to the palm, its orientation and spin and velocity, and
which digits touch it. It answers with a change to each of the 16 joint
targets. Every episode is a new ball (size, weight, friction) and a slightly
different starting place.

Reward: spin about the vertical axis (capped, so it can't win by flicking
the ball once), a small hint for touching the ball with the digits
(hints=True), minus small costs for the ball drifting from the middle of
the palm and for jerky motion. Dropping the ball ends the episode.

Usage:
    ../finger-sim/.venv/bin/python inhand.py train --steps 30000000 --name spin1
    ../finger-sim/.venv/bin/python inhand.py test --name spin1
    ../finger-sim/.venv/bin/python inhand.py video --name spin1
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import build_hand as bh
from env import DIGITS

HERE = Path(__file__).parent
CONTROL_DT = 0.04
NOMINAL_R, NOMINAL_M = 0.025, 0.05
PALM = np.array([-0.034, 0.0, 0.0115])  # middle of the palm surface (world)
MAX_SPIN = 3.0  # rad/s counted towards the reward


class SpinEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CONTROL_DT)}

    def __init__(self, episode_s=8.0, size=(0.8, 1.2), mass=(0.4, 2.0), friction=(0.6, 1.4), render_mode=None,
                 abd=True, hints=True, steady=False, hold_start=False, shapes=("sphere",), upright=0.0):
        self.abd = abd
        self.upright = upright
        self.hold_start = hold_start
        self.steady = steady
        self.hints = hints
        # One compiled model per shape; reset picks one at random.
        self.shapes = tuple(shapes)
        self.models = {sh: mujoco.MjModel.from_xml_string(
            bh.build(ball_radius=NOMINAL_R * size[1], palm_up=True, finger_abd=abd, offscreen=(640, 360), shape=sh))
            for sh in self.shapes}
        self.shape = self.shapes[0]
        self.m = self.models[self.shape]
        self.d = mujoco.MjData(self.m)
        self.datas = {sh: mujoco.MjData(mm) for sh, mm in self.models.items()}
        self.d = self.datas[self.shape]
        self.ranges = dict(size=size, mass=mass, friction=friction)
        self.n_sub = int(round(CONTROL_DT / self.m.opt.timestep))
        self.max_steps = int(round(episode_s / CONTROL_DT))
        self.render_mode = render_mode
        self._renderer = None
        m = self.m
        self.joints = bh.joint_names(abd)
        self.nj = len(self.joints)
        self.jq = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self.jv = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints])
        self.jlo = np.array([m.jnt_range[m.joint(j).id][0] for j in self.joints])
        self.jhi = np.array([m.jnt_range[m.joint(j).id][1] for j in self.joints])
        self.ja = np.array([m.actuator(j).id for j in self.joints])
        self.ball_geom = m.geom("ball").id
        self.ball_body = m.body("ball").id
        self.ball_q = m.jnt_qposadr[m.joint("ball").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball").id]
        self.digit_of_body = {}
        for f in DIGITS[1:-1]:
            for s in ("proximal", "middle", "distal"):
                self.digit_of_body[m.body(f"{f}_{s}").id] = DIGITS.index(f)
        for n in ("thumb_base", "thumb_proximal", "thumb_distal"):
            self.digit_of_body[m.body(n).id] = 0
        self.digit_of_body[m.body("hand").id] = len(DIGITS) - 1
        n_obs = self.nj * 3 + 3 + 4 + 3 + 3 + len(DIGITS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (self.nj,), np.float32)

    def _touch(self):
        t = np.zeros(len(DIGITS))
        f = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.ball_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.ball_geom else c.geom1
            k = self.digit_of_body.get(self.m.geom_bodyid[other])
            if k is not None:
                mujoco.mj_contactForce(self.m, self.d, i, f)
                t[k] += f[0]
        return t

    def _obs(self):
        d = self.d
        q = (d.qpos[self.jq] - self.jlo) / (self.jhi - self.jlo) * 2 - 1
        qd = np.clip(d.qvel[self.jv] / 10, -3, 3)
        tgt = (d.ctrl[self.ja] - self.jlo) / (self.jhi - self.jlo) * 2 - 1
        rel = (d.xpos[self.ball_body] - PALM) / 0.03
        quat = d.qpos[self.ball_q + 3: self.ball_q + 7]
        vel = np.clip(d.qvel[self.ball_v: self.ball_v + 3] / 0.3, -3, 3)
        spin = np.clip(d.qvel[self.ball_v + 3: self.ball_v + 6] / 5, -3, 3)
        touch = np.clip(self._touch(), 0, 3) / 3
        return np.concatenate([q, qd, tgt, rel, quat, vel, spin, touch]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if len(self.shapes) > 1:
            self.shape = self.shapes[rng.integers(len(self.shapes))]
            self.m, self.d = self.models[self.shape], self.datas[self.shape]
            self._renderer = None
        m, d, R = self.m, self.d, self.ranges
        r = NOMINAL_R * rng.uniform(*R["size"])
        mass = NOMINAL_M * np.exp(rng.uniform(np.log(R["mass"][0]), np.log(R["mass"][1])))
        m.body_mass[self.ball_body] = mass
        if self.shape == "sphere":
            m.geom_size[self.ball_geom][0] = r
            m.body_inertia[self.ball_body] = 0.4 * mass * r**2
            half_h = r
        elif self.shape == "box":
            a = 0.8 * r
            m.geom_size[self.ball_geom][:3] = a
            m.body_inertia[self.ball_body] = 2 / 3 * mass * a**2
            half_h = a
        else:  # cylinder
            R_, h = 0.9 * r, 0.8 * r
            m.geom_size[self.ball_geom][:2] = [R_, h]
            ixx = mass * (3 * R_**2 + (2 * h) ** 2) / 12
            m.body_inertia[self.ball_body] = [ixx, ixx, 0.5 * mass * R_**2]
            half_h = h
        m.geom_friction[self.ball_geom][0] = rng.uniform(*R["friction"])
        mujoco.mj_resetData(m, d)
        start = np.radians(rng.uniform(10, 35, self.nj))  # fingers a little cupped
        if self.abd:
            start[0:16:4] = np.radians(rng.uniform(-3, 3, 4))  # sideways joints near straight
        start[-4:] = np.radians([0, -30, 0, 0] + rng.uniform(-5, 5, 4))  # thumb swung back, out of the way
        d.qpos[self.jq] = np.clip(start, self.jlo, self.jhi)
        d.ctrl[self.ja] = d.qpos[self.jq]
        d.qpos[self.ball_q: self.ball_q + 3] = PALM + [rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006), half_h + 0.002]
        a = rng.uniform(0, 2 * np.pi)
        d.qpos[self.ball_q + 3: self.ball_q + 7] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
        placed = d.qpos[self.ball_q: self.ball_q + 7].copy()
        for _ in range(100):
            mujoco.mj_step(m, d)
            if self.hold_start:
                # Hold the ball where it was placed while the fingers settle, so it
                # can't roll off before the hand is given control.
                d.qpos[self.ball_q: self.ball_q + 7] = placed
                d.qvel[self.ball_v: self.ball_v + 6] = 0
        if self.hold_start:
            mujoco.mj_forward(m, d)
        self.prev_action = np.zeros(self.nj)
        self.t = 0
        self.turned = 0.0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        d = self.d
        d.ctrl[self.ja] = np.clip(d.ctrl[self.ja] + 0.08 * action, self.jlo, self.jhi)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, d)
        self.t += 1
        ball = d.xpos[self.ball_body]
        wz = d.qvel[self.ball_v + 5]
        self.turned += wz * CONTROL_DT
        off = np.linalg.norm(ball[:2] - PALM[:2])
        lin = np.linalg.norm(d.qvel[self.ball_v: self.ball_v + 3])
        reward = np.clip(wz, -MAX_SPIN, MAX_SPIN) / MAX_SPIN
        if self.upright and self.shape != "sphere":
            # Upright option: turning a cube or cylinder earns less while it is tipped
            # off a flat face (a cylinder, off its base), so wedging it on an edge
            # doesn't pay. A scaled reward, not a cost, so dropping it never pays.
            R = d.xmat[self.ball_body].reshape(3, 3)
            up = np.abs(R[2]).max() if self.shape == "box" else abs(R[2, 2])
            if reward > 0:
                reward *= max(0.0, 1.0 - self.upright * (1.0 - up) / 0.3)
        if self.hints:
            # Hint: touching the ball with the digits is the first step to turning it.
            hint = min(0.1 * (self._touch()[:5] > 0.02).sum(), 0.3)
            if self.steady and self.t * CONTROL_DT > 1.0 and wz < 0.5:
                # Steady option: after the first second the touch hint is paid only
                # while the ball is turning, so clamping it after one twist stops paying.
                # (A cost instead would teach it to drop the ball to end the episode.)
                hint = 0.0
            reward += hint
        reward -= 1.0 * max(off - 0.015, 0) / 0.03 + 0.3 * lin
        reward -= 0.02 * np.square(action - self.prev_action).sum() / self.nj
        self.prev_action = action
        dropped = ball[2] < PALM[2] - 0.01 or off > 0.07
        if dropped:
            reward -= 10.0
        trunc = self.t >= self.max_steps
        info = {"turned_deg": float(np.degrees(self.turned)), "dropped": bool(dropped)}
        return self._obs(), float(reward), bool(dropped), trunc, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, 360, 640)
        self._renderer.update_scene(self.d, "inhand")
        return self._renderer.render()


def train(steps, name, envs=8, abd=True, init=None, steady=False, hold_start=False, shapes=("sphere",), upright=0.0):
    import time, csv, torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    torch.set_num_threads(2)
    out = HERE / "output" / "rl" / name
    out.mkdir(parents=True, exist_ok=True)

    class Log(BaseCallback):
        def _on_training_start(self):
            self.t0, self.ep = time.time(), []
            with open(out / "progress.csv", "w") as f:
                csv.writer(f).writerow(["steps", "minutes", "episodes", "mean_turn_deg", "drop_rate"])

        def _on_step(self):
            for i, done in enumerate(self.locals["dones"]):
                if done:
                    info = self.locals["infos"][i]
                    self.ep.append((info["turned_deg"], info["dropped"]))
            return True

        def _on_rollout_end(self):
            if not self.ep:
                return
            row = [self.num_timesteps, round((time.time() - self.t0) / 60, 1), len(self.ep),
                   round(float(np.mean([e[0] for e in self.ep])), 1), round(float(np.mean([e[1] for e in self.ep])), 3)]
            with open(out / "progress.csv", "a") as f:
                csv.writer(f).writerow(row)
            print(*row, flush=True)
            self.ep = []
            if self.num_timesteps // 2_000_000 != (self.num_timesteps - self.model.n_steps * envs) // 2_000_000:
                self.model.save(out / "model")
                self.training_env.save(str(out / "vecnorm.pkl"))

    def make(i):
        def f():
            e = SpinEnv(abd=abd, steady=steady, hold_start=hold_start, shapes=shapes, upright=upright)
            e.reset(seed=1000 * i)
            return e
        return f
    if init:
        src = HERE / "models" / init
        venv = VecNormalize.load(str(src / "vecnorm.pkl"), SubprocVecEnv([make(i) for i in range(envs)]))
        model = PPO.load(src / "model", env=venv, device="cpu")
        model.learn(steps, callback=Log())
        model.save(out / "model")
        venv.save(str(out / "vecnorm.pkl"))
        print("done", flush=True)
        return
    venv = VecNormalize(SubprocVecEnv([make(i) for i in range(envs)]), clip_obs=10, gamma=0.99)
    model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=4096, n_epochs=5, learning_rate=3e-4,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, target_kl=0.02, max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128]), log_std_init=-0.5),
                device="cpu", seed=0)
    model.learn(steps, callback=Log())
    model.save(out / "model")
    venv.save(str(out / "vecnorm.pkl"))
    print("done", flush=True)


def load(name, abd=True):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    d = HERE / "output" / "rl" / name
    d = d if d.exists() else HERE / "models" / name
    vn = VecNormalize.load(str(d / "vecnorm.pkl"), DummyVecEnv([lambda: SpinEnv(abd=abd)]))
    vn.training = False
    return PPO.load(d / "model", device="cpu"), vn


def test(name, episodes=100, abd=True, hold_start=False, shapes=("sphere",), **ranges):
    model, vn = load(name, abd)
    env = SpinEnv(abd=abd, hold_start=hold_start, shapes=shapes, **ranges)
    turns, drops = [], 0
    for k in range(episodes):
        obs, _ = env.reset(seed=70_000_000 + k)
        done = False
        while not done:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        turns.append(info["turned_deg"])
        drops += info["dropped"]
    res = dict(episodes=episodes, mean_turn_deg_in_8s=round(float(np.mean(turns)), 1),
               median_turn_deg=round(float(np.median(turns)), 1), dropped=drops)
    print(res)
    return res


def video(name, seeds=(70_000_001, 70_000_002), abd=True, hold_start=False, shapes=("sphere",)):
    import imageio.v2 as imageio
    from compare_video import label
    model, vn = load(name, abd)
    env = SpinEnv(abd=abd, hold_start=hold_start, shapes=shapes)
    frames = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            frames.append(label(env.render(), f"turned {env.turned * 180 / np.pi:.0f}°"))
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
    path = HERE / "output" / f"{name}.mp4"
    with imageio.get_writer(path, fps=25, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test", "video"])
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--name", default="spin1")
    ap.add_argument("--from", dest="init", help="continue training from models/<name>")
    ap.add_argument("--no-abd", action="store_true", help="the 16-joint hand without sideways finger joints")
    ap.add_argument("--steady", action="store_true", help="after the first second, pay the touch hint only while the ball turns")
    ap.add_argument("--hold-start", action="store_true", help="hold the ball still while the fingers settle at the start")
    ap.add_argument("--shapes", default="sphere", help="comma-separated: sphere,box,cylinder")
    ap.add_argument("--upright", type=float, default=0.0, help="how strongly tipping a cube or cylinder cuts the turning reward")
    args = ap.parse_args()
    shapes = tuple(args.shapes.split(","))
    if args.cmd == "train":
        train(args.steps, args.name, abd=not args.no_abd, init=args.init, steady=args.steady, hold_start=args.hold_start, shapes=shapes,
              upright=args.upright)
    elif args.cmd == "test":
        test(args.name, abd=not args.no_abd, hold_start=args.hold_start, shapes=shapes)
    else:
        video(args.name, abd=not args.no_abd, hold_start=args.hold_start, shapes=shapes)
