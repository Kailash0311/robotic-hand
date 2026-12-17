"""Milestone 2: finger + opposable thumb pick up a ball with a controlled pinch.

Sequence:
  1. Open hand, thumb out to the side.
  2. Thumb swings into opposition (under the palm, facing the finger).
  3. Finger and thumb close gently until each one touches the ball.
  4. The finger squeezes to a chosen force against the thumb (force control);
     the thumb holds its position like a firm anvil.
  5. The hand lifts the ball off its stand, holds it, and puts it back.
  6. Release: squeeze to zero, open, back away, thumb back out.

Usage:
  ../finger-sim/.venv/bin/python run_demo.py            # video + plot
  ../finger-sim/.venv/bin/python run_demo.py --no-video # plot only
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from controller import CurlController, ForceController

HERE = Path(__file__).parent
OUT = HERE / "output"
FPS = 30
PINCH_FORCE = 0.6   # N per digit while lifting (the ball weighs about 0.1 N)
LIFT_HEIGHT = 0.05  # m


class Hand:
    def __init__(self, model, data):
        self.m, self.d = model, data
        jq = lambda n: model.joint(n).qposadr[0]
        jv = lambda n: model.joint(n).dofadr[0]
        self.finger_q = [jq(n) for n in ("mcp", "pip", "dip")]
        self.finger_v = [jv(n) for n in ("mcp", "pip", "dip")]
        self.thumb_q = [jq(n) for n in ("t_mcp", "t_ip")]
        self.thumb_v = [jv(n) for n in ("t_mcp", "t_ip")]
        self.cmc_q, self.lift_q = jq("cmc"), jq("lift")
        self.ball_geom = model.geom("ball").id
        body = lambda n: model.body(n).id
        self.finger_bodies = {body(n) for n in ("proximal", "middle", "distal")}
        self.thumb_bodies = {body(n) for n in ("thumb_base", "t_proximal", "t_distal")}
        self.ball_body = body("ball")
        rng = lambda n: model.jnt_range[model.joint(n).id]
        self.finger_curl = CurlController(full_curl=sum(rng(n)[1] for n in ("mcp", "pip", "dip")))
        self.thumb_curl = CurlController(full_curl=sum(rng(n)[1] for n in ("t_mcp", "t_ip")))
        self.finger_force = ForceController()
        self.thumb_force = ForceController()
        self.cmc_target = np.radians(-75)
        self.lift_target = 0.0
        # Switches for the fixes, so failures.py can show what happens without them.
        self.wait_on_touch = True   # a digit that touches first holds still
        self.thumb_anvil = True     # thumb holds position while the finger squeezes
        self.pinch_force = PINCH_FORCE
        self.grip_height = 0.0      # m: lower the hand before closing (negative = lower)

    def contact_force(self, bodies) -> float:
        """Total normal force between the ball and the given bodies (N)."""
        total, f = 0.0, np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.ball_geom not in pair:
                continue
            other = (pair - {self.ball_geom}).pop()
            if self.m.geom_bodyid[other] in bodies:
                mujoco.mj_contactForce(self.m, self.d, i, f)
                total += f[0]
        return total

    def finger_contact(self):
        return self.contact_force(self.finger_bodies)

    def thumb_contact(self):
        return self.contact_force(self.thumb_bodies)

    def curl(self, finger_target, thumb_target, dt):
        d = self.d
        f = self.finger_curl(d.qpos[self.finger_q], d.qvel[self.finger_v], finger_target, dt)
        t = self.thumb_curl(d.qpos[self.thumb_q], d.qvel[self.thumb_v], thumb_target, dt)
        return f, t

    def squeeze(self, force_target, thumb_hold, dt):
        """The finger regulates the squeeze force; the thumb holds its
        position like a firm anvil, so the ball stays where it was picked up."""
        d = self.d
        f = self.finger_force(self.finger_contact(), force_target, dt)
        if self.thumb_anvil:
            t = self.thumb_curl(d.qpos[self.thumb_q], d.qvel[self.thumb_v], thumb_hold, dt)
        else:  # both digits regulate force
            t = self.thumb_force(self.thumb_contact(), force_target, dt)
        return f, t

    def apply(self, finger, thumb):
        self.d.ctrl[:] = [*finger, *thumb, self.cmc_target, self.lift_target]


class Recorder:
    def __init__(self, hand, renderer):
        self.hand, self.renderer = hand, renderer
        self.frames, self.last = [], -1.0
        self.log = {k: [] for k in ("t", "phase", "target", "finger_f", "thumb_f",
                                    "ball_z", "finger_flex", "thumb_flex")}

    def __call__(self, t, phase, target, finger, thumb, caption):
        h = self.hand
        for k, v in zip(self.log, (t, phase, target, h.finger_contact(), h.thumb_contact(),
                                   h.d.xpos[h.ball_body][2], finger[0], thumb[0])):
            self.log[k].append(v)
        if self.renderer is not None and t - self.last >= 1.0 / FPS - 1e-9:
            self.last = t
            self.renderer.update_scene(h.d, camera="three_quarter")
            self.frames.append((self.renderer.render().copy(), caption))


def run(model, data, rec):
    h, d, dt = rec.hand, data, model.opt.timestep
    mujoco.mj_resetData(model, d)
    d.qpos[h.cmc_q] = h.cmc_target
    mujoco.mj_forward(model, d)
    t = 0.0

    def step(finger, thumb, phase, target, caption):
        nonlocal t
        h.apply(finger, thumb)
        mujoco.mj_step(model, d)
        t += dt
        rec(t, phase, target, finger, thumb, caption)

    def hold_open(seconds, caption, phase="open"):
        for _ in range(int(seconds / dt)):
            f, th = h.curl(0.0, 0.0, dt)
            step(f, th, phase, np.nan, caption)

    # 1. Open hand.
    hold_open(0.8, "1. Open hand, thumb out to the side")

    # 2. Thumb swings into opposition.
    start = h.cmc_target
    for i in range(int(1.2 / dt)):
        s = min(1.0, (i * dt) / 1.0)
        h.cmc_target = start * (1 - (3 * s**2 - 2 * s**3))
        f, th = h.curl(0.0, 0.0, dt)
        step(f, th, "oppose", np.nan, "2. Thumb swings into opposition")

    # 2b. Optionally lower the hand so the fingertips reach below the ball's centre.
    if h.grip_height:
        for i in range(int(0.7 / dt)):
            s = min(1.0, i * dt / 0.6)
            h.lift_target = h.grip_height * (3 * s**2 - 2 * s**3)
            f, th = h.curl(0.0, 0.0, dt)
            step(f, th, "oppose", np.nan, "2. Lowering the hand around the ball")

    # 3. Close gently until each digit touches the ball. A digit that arrives
    #    first holds its position (it doesn't push) until the other arrives,
    #    so the ball isn't knocked off its stand.
    fr = tr = 0.0
    finger_on = thumb_on = False
    t0 = t
    while not (finger_on and thumb_on) and t - t0 < 4.0:
        if not h.wait_on_touch:  # each digit keeps closing until both touch
            finger_on = finger_on or h.finger_contact() > 0.02
            thumb_on = thumb_on or h.thumb_contact() > 0.02
            fr, tr = min(0.6, fr + 0.2 * dt), min(0.8, tr + 0.3 * dt)
            f, th = h.curl(fr, tr, dt)
            step(f, th, "close", np.nan, "3. Closing until both touch the ball")
            continue
        if not finger_on and h.finger_contact() > 0.02:
            # Freeze the target where the finger actually is, so it stops pushing.
            finger_on, fr = True, float(np.sum(d.qpos[h.finger_q])) / h.finger_curl.full_curl
            h.finger_curl.reset()
        if not thumb_on and h.thumb_contact() > 0.02:
            thumb_on, tr = True, float(np.sum(d.qpos[h.thumb_q])) / h.thumb_curl.full_curl
            h.thumb_curl.reset()
        if not finger_on:
            fr = min(0.6, fr + 0.2 * dt)
        if not thumb_on:
            tr = min(0.8, tr + 0.3 * dt)
        f, th = h.curl(fr, tr, dt)
        step(f, th, "close", np.nan, "3. Closing until both touch the ball")
    h.finger_force.reset(); h.thumb_force.reset()

    # 4. Squeeze: ramp each digit to the pinch force.
    for i in range(int(1.0 / dt)):
        target = 0.3 + (h.pinch_force - 0.3) * min(1.0, i * dt / 0.6)
        f, th = h.squeeze(target, tr, dt)
        step(f, th, "squeeze", target, f"4. Squeezing: {h.pinch_force:.1f} N between finger and thumb")

    # 5. Lift, hold, lower.
    g = h.grip_height
    for label, start_z, end_z, secs in (("5. Lifting the ball", g, g + LIFT_HEIGHT, 1.5),
                                        ("5. Holding it in the air", g + LIFT_HEIGHT, g + LIFT_HEIGHT, 1.5),
                                        ("5. Putting it back", g + LIFT_HEIGHT, g, 1.5)):
        for i in range(int(secs / dt)):
            s = min(1.0, i * dt / secs)
            h.lift_target = start_z + (end_z - start_z) * (3 * s**2 - 2 * s**3)
            f, th = h.squeeze(h.pinch_force, tr, dt)
            step(f, th, "lift", h.pinch_force, label)

    # 6. Release and open.
    for i in range(int(0.5 / dt)):
        target = h.pinch_force * (1 - min(1.0, i * dt / 0.4))
        f, th = h.squeeze(target, tr, dt)
        step(f, th, "release", target, "6. Releasing")
    h.finger_curl.reset(); h.thumb_curl.reset()
    hold_open(0.6, "6. Opening the hand", phase="release")
    # Back away upward before the thumb swings out, so it can't drag the ball.
    for i in range(int(0.8 / dt)):
        s = min(1.0, i * dt / 0.7)
        h.lift_target = g + (0.03 - g) * (3 * s**2 - 2 * s**3)
        f, th = h.curl(0.0, 0.0, dt)
        step(f, th, "release", np.nan, "6. Backing away")
    for i in range(int(1.0 / dt)):
        s = min(1.0, i * dt / 0.8)
        h.cmc_target = np.radians(-75) * (3 * s**2 - 2 * s**3)
        f, th = h.curl(0.0, 0.0, dt)
        step(f, th, "release", np.nan, "6. Thumb back out")
    return {k: np.array(v) if k != "phase" else np.array(v, dtype=object) for k, v in rec.log.items()}


def plot(log, path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    t = log["t"]
    ax = axes[0]
    ax.plot(t, log["target"], "k--", lw=1.2, label="target squeeze")
    ax.plot(t, log["finger_f"], lw=1.6, color="#2e5fa8", label="finger contact force")
    ax.plot(t, log["thumb_f"], lw=1.6, color="#e8590c", label="thumb contact force")
    ax.set_ylabel("newtons")
    ax.set_ylim(-0.1, 1.5)
    ax.set_title("Pinch: the finger holds a set squeeze force against the thumb")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(t, (log["ball_z"] - log["ball_z"][0]) * 1000, lw=2, color="#2f9e44", label="ball height (mm)")
    ax.set_ylabel("ball height (mm)")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    phases = log["phase"]
    for name, color in (("squeeze", "#fff3bf"), ("lift", "#d3f9d8")):
        idx = np.where(phases == name)[0]
        if len(idx):
            for a in axes:
                a.axvspan(t[idx[0]], t[idx[-1]], color=color, alpha=0.6, lw=0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_video(frames, path):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    except OSError:
        font = ImageFont.load_default()
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8) as writer:
        for img, caption in frames:
            im = Image.fromarray(img)
            draw = ImageDraw.Draw(im, "RGBA")
            draw.rounded_rectangle([24, 22, 40 + draw.textlength(caption, font=font), 70], 10, fill=(0, 0, 0, 150))
            draw.text((32, 32), caption, fill=(245, 245, 245), font=font)
            writer.append_data(np.asarray(im))


def summarize(log):
    lines = []
    lift = log["phase"] == "lift"
    z = (log["ball_z"] - log["ball_z"][0]) * 1000
    lines.append(f"  max ball height: {z.max():.1f} mm (asked for {LIFT_HEIGHT*1000:.0f} mm)")
    for name in ("finger_f", "thumb_f"):
        v = log[name][lift]
        lines.append(f"  {name} while lifting: mean {v.mean():.2f} N, std {v.std():.2f} N")
    lines.append(f"  ball dropped: {'yes' if z[lift].min() < -5 else 'no'}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(HERE / "hand.xml"))
    data = mujoco.MjData(model)
    renderer = None if args.no_video else mujoco.Renderer(model, height=720, width=1280)
    rec = Recorder(Hand(model, data), renderer)
    log = run(model, data, rec)
    plot(log, OUT / "pinch.png")
    if renderer is not None:
        write_video(rec.frames, OUT / "pinch_demo.mp4")
    print(summarize(log))
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
