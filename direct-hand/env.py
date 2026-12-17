"""A learning environment: the hand must pick the ball up by trial and error.

This is the Atlas recipe in miniature: a hand modelled simply and exactly,
lots of randomized practice in simulation, and a neural network policy
instead of a hand-written script.

Every 40 ms the policy sees:
    16 joint angles, 16 joint speeds and the 16 current joint targets
    where the hand is (3) and where the ball is relative to the palm (3)
    the ball's velocity (3)
    which digits touch the ball (6: thumb, 4 fingers, palm)
and answers with:
    16 joint target changes (each motor is a position servo with a torque limit)
    3 small hand movements (x, y, up/down)

Each episode the ball is different (size, weight, friction, where it sits)
and the hand starts somewhere different, so the policy cannot memorise one
case. The policy is given the ball's position (from the simulator). A real
robot would estimate it with a camera; that is a later step.

Reward, in plain words:
    + get the palm over the ball
    + touch it with the thumb and fingers (thumb counts double: no thumb, no grip)
    + lift it (most of the reward), with a bonus for holding it up
    - knocking it off the stand ends the episode
    - small cost for jerky motion
"""

import gymnasium as gym
import mujoco
import numpy as np

import build_hand as bh

DIGITS = ["thumb"] + [f[0] for f in bh.FINGERS] + ["palm"]
NOMINAL_R, NOMINAL_M = 0.025, 0.05
CONTROL_DT = 0.04
LIFT_GOAL = 0.06


class GraspEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CONTROL_DT)}

    def __init__(self, randomize=True, episode_s=4.0, render_mode=None, seed=None,
                 size=(0.8, 1.25), mass=(0.4, 3.0), friction=(0.4, 1.4), offset=0.4, staged=False, natural=False, camera_noise=0.0):
        # Compile with the largest ball, so the collision bounding volumes fit
        # every ball we later shrink it to.
        self.m = mujoco.MjModel.from_xml_string(bh.build(ball_radius=NOMINAL_R * size[1], offscreen=(640, 360)))
        self.d = mujoco.MjData(self.m)
        self.randomize = randomize
        # Staged practice: start with the palm right above the ball, and raise
        # the starting height as the policy gets better (see train.py).
        self.staged = staged
        # "Natural" scoring: lift to the goal height (not higher), wrap all four
        # fingers alike instead of leaving some sticking out, move smoothly.
        self.natural = natural
        # Stand-in for a camera: the ball position the policy sees is off by
        # random noise (standard deviation camera_noise, in metres), and when
        # the hand covers the ball (more than one digit touching) the camera
        # loses it half the time and the last estimate is repeated.
        self.camera_noise = camera_noise
        self._seen = None
        # Optional: a function env -> estimated ball position (e.g. from images),
        # used instead of the simulator's exact position.
        self.estimator = None
        self.start_height = 0.0
        self.offset_min = 0.0
        self.ranges = dict(size=size, mass=mass, friction=friction, offset=offset)
        self.n_sub = int(round(CONTROL_DT / self.m.opt.timestep))
        self.max_steps = int(round(episode_s / CONTROL_DT))
        self.render_mode = render_mode
        self._renderer = None
        m = self.m
        self.joints = bh.joint_names()
        self.jq = np.array([m.jnt_qposadr[m.joint(j).id] for j in self.joints])
        self.jv = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints])
        self.jlo = np.array([m.jnt_range[m.joint(j).id][0] for j in self.joints])
        self.jhi = np.array([m.jnt_range[m.joint(j).id][1] for j in self.joints])
        self.ja = np.array([m.actuator(j).id for j in self.joints])
        self.slides = ["hand_x", "hand_y", "lift"]
        self.sq = np.array([m.jnt_qposadr[m.joint(s).id] for s in self.slides])
        self.sa = np.array([m.actuator(s).id for s in self.slides])
        self.slo = np.array([m.jnt_range[m.joint(s).id][0] for s in self.slides])
        self.shi = np.array([m.jnt_range[m.joint(s).id][1] for s in self.slides])
        self.ball_geom = m.geom("ball").id
        self.ball_body = m.body("ball").id
        self.ball_q = m.jnt_qposadr[m.joint("ball").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball").id]
        self.ball_mass0 = m.body_mass[self.ball_body]
        self.palm_body = m.body("hand").id
        self.digit_of_body = {}
        for f in DIGITS[1:-1]:
            for s in ("proximal", "middle", "distal"):
                self.digit_of_body[m.body(f"{f}_{s}").id] = DIGITS.index(f)
        for n in ("thumb_base", "thumb_proximal", "thumb_distal"):
            self.digit_of_body[m.body(n).id] = 0
        self.digit_of_body[self.palm_body] = len(DIGITS) - 1
        n_obs = 16 + 16 + 16 + 3 + 3 + 3 + len(DIGITS) + 1
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (19,), np.float32)

    # ------------------------------------------------------------------ helpers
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

    def _palm_point(self):
        """A point just under the palm, between the fingers' roots and the thumb."""
        return self.d.xpos[self.palm_body] + np.array([-0.03, 0.0, -0.02])

    def _obs(self):
        d = self.d
        q = (d.qpos[self.jq] - self.jlo) / (self.jhi - self.jlo) * 2 - 1
        qd = np.clip(d.qvel[self.jv] / 10, -3, 3)
        hand = (d.qpos[self.sq] - self.slo) / (self.shi - self.slo) * 2 - 1
        ball = d.xpos[self.ball_body]
        if self.estimator is not None:
            ball = self.estimator(self)
        elif self.camera_noise > 0:
            covered = (self._touch() > 0.02).sum() > 1
            if self._seen is None or not (covered and self.np_random.random() < 0.5):
                self._seen = ball + self.np_random.normal(0, self.camera_noise, 3)
            ball = self._seen
        rel = (ball - self._palm_point()) / 0.05
        bv = np.clip(d.qvel[self.ball_v: self.ball_v + 3] / 0.5, -3, 3)
        if self.camera_noise > 0 or self.estimator is not None:
            bv = bv * 0  # a single camera frame gives no reliable velocity
        touch = np.clip(self._touch(), 0, 5) / 5
        prog = [self.t / self.max_steps]
        tgt = (d.ctrl[self.ja] - self.jlo) / (self.jhi - self.jlo) * 2 - 1
        return np.concatenate([q, qd, tgt, hand, rel, bv, touch, prog]).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        m, d = self.m, self.d
        R = self.ranges
        if self.randomize:
            size = rng.uniform(*R["size"])
            mass = np.exp(rng.uniform(np.log(R["mass"][0]), np.log(R["mass"][1])))
            fric = rng.uniform(*R["friction"])
            ang, off = rng.uniform(0, 2 * np.pi), rng.uniform(self.offset_min, R["offset"])
        else:
            size, mass, fric, ang, off = 1.0, 1.0, 1.0, 0.0, 0.0
        r = NOMINAL_R * size
        m.geom_size[self.ball_geom][0] = r
        m.body_mass[self.ball_body] = NOMINAL_M * mass
        m.body_inertia[self.ball_body] = 0.4 * NOMINAL_M * mass * r**2
        m.geom_friction[self.ball_geom][0] = fric
        mujoco.mj_resetData(m, d)
        bx = bh.BALL_X + off * r * np.cos(ang)
        by = off * r * np.sin(ang)
        d.qpos[self.ball_q: self.ball_q + 3] = [bx, by, bh.ball_rest_z(r) + 0.002]
        # Hand starts open, somewhere above the ball.
        open_pose = np.zeros(16)
        open_pose[-3] = np.radians(-30)  # thumb swung back (t_cmc)
        d.qpos[self.jq] = open_pose
        d.ctrl[self.ja] = open_pose
        if self.staged:
            grip = bh.ball_rest_z(r) + r + 0.0145
            z = grip + rng.uniform(0.0, max(self.start_height, 0.002))
            start = np.array([rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), min(z, 0.0)])
        else:
            start = np.array([rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), rng.uniform(-0.04, 0.0)])
        d.qpos[self.sq] = start
        d.ctrl[self.sa] = start
        for _ in range(100):  # let the ball settle on the stand
            mujoco.mj_step(m, d)
        self.ball_z0 = d.xpos[self.ball_body][2]
        self.ball_xy0 = d.xpos[self.ball_body][:2].copy()
        self.prev_action = np.zeros(19)
        self.t = 0
        self._seen = None
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        m, d = self.m, self.d
        # Each joint target moves by at most 0.08 rad per step (2 rad/s), so a
        # policy that outputs zeros simply holds still.
        d.ctrl[self.ja] = np.clip(d.ctrl[self.ja] + 0.08 * action[:16], self.jlo, self.jhi)
        move = action[16:] * np.array([0.002, 0.002, 0.003])
        d.ctrl[self.sa] = np.clip(d.ctrl[self.sa] + move, self.slo, self.shi)
        for _ in range(self.n_sub):
            mujoco.mj_step(m, d)
        self.t += 1
        return self._score(action)

    def _score(self, action):
        d = self.d
        ball = d.xpos[self.ball_body]
        lift = ball[2] - self.ball_z0
        touch = self._touch() > 0.02
        dist = np.linalg.norm(ball - self._palm_point())
        reach = 1 - np.tanh(dist / 0.03)
        grip = 0.5 * touch[0] * 2 + 0.25 * touch[1:5].sum() + 0.25 * touch[5]
        grip = min(grip, 2.0)
        lifted = np.clip(lift / LIFT_GOAL, 0, 1)
        holding = touch[0] and touch[1:5].sum() >= 1
        reward = 0.3 * reach + 0.3 * grip + 3.0 * lifted * holding + 2.0 * (lift > 0.8 * LIFT_GOAL) * holding
        if self.staged:
            # Extra hints: curl the fingers when the palm is over the ball, and
            # some credit for any lift, even before the grip counts as "holding".
            curl = np.clip((d.qpos[self.jq] - self.jlo) / (self.jhi - self.jlo), 0, 1).mean()
            reward += 0.5 * curl * reach + 1.0 * lifted
        if self.natural:
            over = max(lift - LIFT_GOAL, 0.0)
            reward -= 4.0 * min(over / LIFT_GOAL, 1.0)
            q = np.clip((d.qpos[self.jq] - self.jlo) / (self.jhi - self.jlo), 0, 1)
            per_finger = q[:12].reshape(4, 3).mean(1)
            reward -= 2.0 * per_finger.std()
            reward -= 0.05 * np.square(action - self.prev_action).sum() / 19
        reward -= 0.02 * np.square(action - self.prev_action).sum() / 19
        self.prev_action = action

        knocked = lift < -0.015 or np.linalg.norm(ball[:2] - self.ball_xy0) > 0.05 and lift < 0.01
        terminated = bool(knocked)
        if knocked:
            reward -= 5.0
        truncated = self.t >= self.max_steps
        info = {"lift": float(lift), "success": bool(lift > 0.8 * LIFT_GOAL and holding)}
        return self._obs(), float(reward), terminated, truncated, info

    def set_start_height(self, h):
        self.start_height = h

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, 360, 640)
        self._renderer.update_scene(self.d, "three_quarter")
        return self._renderer.render()


class ResidualGraspEnv(GraspEnv):
    """Learn corrections on top of the scripted pick-up ("residual" learning).

    The script (lower, close, lift, hold) runs on its own clock. The policy
    adds a correction to every joint target (up to ±0.35 rad) and to the
    hand's position (up to ±15 mm sideways, ±10 mm up/down). With zero
    corrections it is exactly the script, so learning starts from something
    that already works most of the time and only has to fix the failures.
    """

    PHASES = (25, 50, 80)  # steps: end of lowering, closing, lifting

    def __init__(self, **kw):
        super().__init__(**kw)
        import grasp
        self.open_t = np.radians([grasp.OPEN[j] for j in self.joints])
        self.closed_t = np.radians([grasp.CLOSED[j] for j in self.joints])

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.start_hand = self.d.qpos[self.sq].copy()
        r = self.m.geom_size[self.ball_geom][0]
        self.grip_z = self.ball_z0 + r + 0.0145
        return obs, info

    def _script(self):
        def s(a, b):
            x = np.clip((self.t - a) / (b - a), 0, 1)
            return x * x * (3 - 2 * x)
        t1, t2, t3 = self.PHASES
        joints = self.open_t + (self.closed_t - self.open_t) * s(t1, t2)
        xy = self.start_hand[:2] * (1 - s(0, t1))
        z = self.start_hand[2] + (self.grip_z - self.start_hand[2]) * s(0, t1) + LIFT_GOAL * 1.1 * s(t2, t3)
        return joints, np.array([*xy, z])

    def step(self, action):
        action = np.clip(action, -1, 1)
        joints, hand = self._script()
        self.d.ctrl[self.ja] = np.clip(joints + 0.35 * action[:16], self.jlo, self.jhi)
        self.d.ctrl[self.sa] = np.clip(hand + action[16:] * np.array([0.015, 0.015, 0.01]), self.slo, self.shi)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)
        self.t += 1
        return self._score(action)
