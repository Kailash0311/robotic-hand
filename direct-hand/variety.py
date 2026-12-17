"""Videos for the robustness comparison.

variety.mp4   - the motor-per-joint hand on four quite different balls
big_ball.mp4  - both hands, same script as always, on a ball 20 % bigger
"""

import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import grasp
import robustness as R

HERE = Path(__file__).parent
OUT = HERE / "output"
FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
SIZE = (360, 640)


def label(img, text):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    box = dr.textbbox((0, 0), text, font=FONT)
    dr.rounded_rectangle((14, 14, 14 + box[2] + 20, 14 + box[3] + 14), 8, fill=(0, 0, 0))
    dr.text((24, 20), text, font=FONT, fill=(255, 255, 255))
    return np.asarray(im)


def direct_frames(case, text):
    r = 0.025 * case["size"]
    sc = grasp.Scene(ball_radius=r, ball_mass=0.05 * case["mass"], ball_friction=case["friction"],
                     ball_xy=(grasp.bh.BALL_X + case["off"][0] * r, case["off"][1] * r))
    _, frames = grasp.run(sc, video=True, size=SIZE)
    return [label(f, text) for f, _ in frames]


def tendon_frames(case, text):
    sys.path.insert(0, str(R.PINCH))
    import run_demo as rd
    m = mujoco.MjModel.from_xml_path(str(R.PINCH / "hand.xml"))
    g, b = m.geom("ball").id, m.body("ball").id
    r0 = m.geom_size[g][0]
    r = r0 * case["size"]
    m.geom_size[g][0] = r
    m.geom_rbound[g] = r
    m.body_mass[b] *= case["mass"]
    q = m.jnt_qposadr[m.joint("ball").id]
    m.qpos0[q + 2] += r - r0
    d = mujoco.MjData(m)
    h = rd.Hand(m, d)
    rec = rd.Recorder(h, mujoco.Renderer(m, *SIZE))
    rd.run(m, d, rec)
    return [label(f, text) for f, _ in rec.frames]


def pad(lists):
    n = max(len(x) for x in lists)
    return [x + [x[-1]] * (n - len(x)) for x in lists]


def write(path, frames):
    with imageio.get_writer(path, fps=30, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cases = [
        (dict(size=1.25, mass=0.4, friction=1.0, off=(0, 0)), "big and light (62 mm, 20 g)"),
        (dict(size=0.8, mass=3.0, friction=1.0, off=(0, 0)), "small and heavy (40 mm, 150 g)"),
        (dict(size=1.0, mass=1.0, friction=0.4, off=(0, 0)), "slippery (friction 0.4)"),
        (dict(size=1.0, mass=1.0, friction=1.0, off=(0.0, 0.4)), "10 mm off-centre"),
    ]
    tiles = pad([direct_frames(c, t) for c, t in cases])
    write(OUT / "variety.mp4", [np.concatenate([np.concatenate([a, b], 1), np.concatenate([c, d], 1)], 0)
                                for a, b, c, d in zip(*tiles)])
    big = dict(size=1.2, mass=1.0, friction=1.0, off=(0, 0))
    pair = pad([tendon_frames(big, "tendon finger + thumb"), direct_frames(big, "motor on every joint")])
    write(OUT / "big_ball.mp4", [np.concatenate([a, b], 1) for a, b in zip(*pair)])
    print("wrote variety.mp4 and big_ball.mp4")
