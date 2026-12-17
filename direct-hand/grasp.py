"""Scripted pick-up with the motor-per-joint hand.

No tendons, no force controller: every joint is a position servo with a
torque limit. To grasp, the hand simply asks each joint for a pose that
is curled *further* than the ball allows. The fingers stop on the ball and
press with (at most) their torque limit. That is the whole controller.

Sequence: open -> lower over the ball -> close all five digits -> lift ->
hold -> put it back -> open -> raise.

Usage:
    ../finger-sim/.venv/bin/python grasp.py            # video + plot + numbers
    ../finger-sim/.venv/bin/python grasp.py --no-video
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

import build_hand as bh

HERE = Path(__file__).parent
OUT = HERE / "output"
FPS = 30

FINGER_NAMES = [f[0] for f in bh.FINGERS]
JOINTS = bh.joint_names()

OPEN = {**{f"{f}_{j}": a for f in FINGER_NAMES for j, a in (("mcp", -5), ("pip", 5), ("dip", 5))},
        "t_abd": 0, "t_cmc": -35, "t_mcp": 0, "t_ip": 0}
# Curled further than the ball allows: the ball stops the fingers, the motors press.
CLOSED = {**{f"{f}_{j}": a for f in FINGER_NAMES for j, a in (("mcp", 80), ("pip", 100), ("dip", 75))},
          "t_abd": 12, "t_cmc": 55, "t_mcp": 55, "t_ip": 60}
LIFT = 0.06


def smooth(a, b, s):
    s = np.clip(s, 0, 1)
    s = s * s * (3 - 2 * s)
    return a + (b - a) * s


class Scene:
    def __init__(self, **ball):
        self.params = ball
        self.m = mujoco.MjModel.from_xml_path(str(HERE / "hand.xml")) if not ball else \
            mujoco.MjModel.from_xml_string(bh.build(**ball))
        self.d = mujoco.MjData(self.m)
        self.act = {n: self.m.actuator(n).id for n in JOINTS + ["hand_x", "hand_y", "lift"]}
        self.ball_geom = self.m.geom("ball").id
        self.digit_bodies = {}
        for f in FINGER_NAMES:
            self.digit_bodies[f] = {self.m.body(f"{f}_{s}").id for s in ("proximal", "middle", "distal")}
        self.digit_bodies["thumb"] = {self.m.body(n).id for n in ("thumb_base", "thumb_proximal", "thumb_distal")}
        self.digit_bodies["palm"] = {self.m.body("hand").id}
        r = self.m.geom_size[self.ball_geom][0]
        self.ball_r = r
        self.ball_start = self.d.body("ball").xpos.copy()
        for _ in range(100):  # let the ball settle on its stand
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0
        self.ball_start = self.d.body("ball").xpos.copy()
        # Lower until the palm skin sits just above the ball.
        self.grip_z = self.ball_start[2] + r + 0.0115 + 0.003

    def set_pose(self, pose):
        for n, a in pose.items():
            self.d.ctrl[self.act[n]] = np.radians(a)

    def forces(self):
        out = {k: 0.0 for k in self.digit_bodies}
        f = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.ball_geom not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == self.ball_geom else c.geom1
            b = self.m.geom_bodyid[other]
            for k, bodies in self.digit_bodies.items():
                if b in bodies:
                    mujoco.mj_contactForce(self.m, self.d, i, f)
                    out[k] += f[0]
        return out


def run(scene, video=False, hand_xy=(0.0, 0.0), cam="three_quarter", size=(720, 1280)):
    m, d = scene.m, scene.d
    dt = m.opt.timestep
    frames, log = [], []
    renderer = mujoco.Renderer(m, *size) if video else None
    opt = mujoco.MjvOption()
    next_frame = 0.0
    hx, hy = hand_xy

    def interp(p0, p1, s):
        return {k: smooth(p0[k], p1[k], s) for k in p0}

    phases = [  # name, duration, function(s) -> (pose, lift)
        ("open", 0.5, lambda s: (OPEN, 0.0)),
        ("lower", 1.2, lambda s: (OPEN, smooth(0.0, scene.grip_z, s))),
        ("close", 1.0, lambda s: (interp(OPEN, CLOSED, s), scene.grip_z)),
        ("lift", 1.5, lambda s: (CLOSED, smooth(scene.grip_z, scene.grip_z + LIFT, s))),
        ("hold", 1.5, lambda s: (CLOSED, scene.grip_z + LIFT)),
        ("put back", 1.5, lambda s: (CLOSED, smooth(scene.grip_z + LIFT, down["z"], s))),
        ("open", 1.0, lambda s: (interp(held, OPEN, s), down["z"])),
        ("raise", 1.0, lambda s: (OPEN, smooth(down["z"], 0.0, s))),
    ]
    t = 0.0
    hand_z0 = d.body("hand").xpos[2]
    held = dict(CLOSED)
    down = {"z": scene.grip_z}
    for name, dur, fn in phases:
        if name == "put back":
            # The ball may have settled a few mm higher in the hand than it
            # started; lower by that much more so it lands back on its stand.
            hand_up = d.qpos[m.joint("lift").qposadr[0]] - scene.grip_z
            ball_up = d.body("ball").xpos[2] - scene.ball_start[2]
            down["z"] = scene.grip_z - (ball_up - hand_up) + 0.0005
        if name == "open" and t > 1.0:
            # Let go from where the fingers actually are, not from the
            # over-curled target, so they relax at once instead of flicking.
            held.update({j: np.degrees(d.qpos[m.joint(j).qposadr[0]]) for j in JOINTS})
        n = int(round(dur / dt))
        for k in range(n):
            pose, lift = fn(k / n)
            scene.set_pose(pose)
            d.ctrl[scene.act["lift"]] = lift
            d.ctrl[scene.act["hand_x"]] = hx
            d.ctrl[scene.act["hand_y"]] = hy
            mujoco.mj_step(m, d)
            t += dt
            if k % 10 == 0:
                fr = scene.forces()
                log.append(dict(t=t, phase=name, ball_z=d.body("ball").xpos[2] - scene.ball_start[2],
                                hand_z=d.qpos[m.joint("lift").qposadr[0]],
                                **{f"f_{k2}": v for k2, v in fr.items()}))
            if video and t >= next_frame:
                renderer.update_scene(d, cam)
                frames.append((renderer.render(), name))
                next_frame += 1 / FPS
    return log, frames


def summarize(scene, log):
    hold = [r for r in log if r["phase"] == "hold"]
    ball_rise = np.mean([r["ball_z"] for r in hold])
    hand_rise = np.mean([r["hand_z"] for r in hold]) - scene.grip_z
    end = scene.d.body("ball").xpos - scene.ball_start
    digits = ["thumb"] + FINGER_NAMES + ["palm"]
    touching = [k for k in digits if np.mean([r[f"f_{k}"] for r in hold]) > 0.05]
    return dict(
        lifted=ball_rise > 0.8 * LIFT,
        ball_rise_mm=1000 * ball_rise,
        slip_mm=1000 * (hand_rise - ball_rise),
        back_on_stand=bool(abs(end[2]) < 0.003 and np.linalg.norm(end[:2]) < 0.010),
        end_offset_mm=1000 * np.linalg.norm(end),
        touching=touching,
        force_N={k: round(float(np.mean([r[f"f_{k}"] for r in hold])), 2) for k in digits},
    )


def write_video(frames, path, title=None):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    except OSError:
        font = ImageFont.load_default()
    path.parent.mkdir(exist_ok=True)
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=1) as w:
        for img, phase in frames:
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            text = f"{title}  ·  {phase}" if title else phase
            box = dr.textbbox((0, 0), text, font=font)
            dr.rounded_rectangle((24, 24, 24 + box[2] + 28, 24 + box[3] + 20), 10, fill=(0, 0, 0, 160))
            dr.text((38, 32), text, font=font, fill=(255, 255, 255))
            w.append_data(np.asarray(im))


def plot(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["t"] for r in log]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    grip = min(r["hand_z"] for r in log)
    a1.plot(t, [1000 * (r["hand_z"] - grip) for r in log], "k--", label="hand (0 = where it grips)")
    a1.plot(t, [1000 * r["ball_z"] for r in log], color="tab:orange", lw=2, label="ball")
    a1.set_ylabel("height change (mm)")
    a1.legend(loc="upper left")
    for k in ["thumb"] + FINGER_NAMES + ["palm"]:
        a2.plot(t, [r[f"f_{k}"] for r in log], label=k)
    a2.set_ylabel("contact force on ball (N)")
    a2.set_xlabel("time (s)")
    a2.legend(ncol=6, fontsize=8, loc="upper left")
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    (HERE / "hand.xml").write_text(bh.build())
    sc = Scene()
    log, frames = run(sc, video=not args.no_video)
    OUT.mkdir(exist_ok=True)
    plot(log, OUT / "grasp.png")  # noqa
    print(summarize(sc, log))
    if frames:
        write_video(frames, OUT / "grasp.mp4", "Motor-per-joint hand")
        print("wrote", OUT / "grasp.mp4")
