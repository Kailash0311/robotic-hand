"""Replay the attempts that failed on the way to a working pinch, one fix at a time.

Each attempt switches off one or more of the fixes in hand.xml / run_demo.py and
runs the same pick-up sequence, so you can see exactly what goes wrong.

Usage:
  ../finger-sim/.venv/bin/python failures.py            # writes output/attempts.mp4
  ../finger-sim/.venv/bin/python failures.py --no-video # outcomes only
"""

import argparse

import mujoco
import numpy as np

import run_demo as rd

ATTEMPTS = [
    dict(name="Attempt 1: floppy finger joints",
         why="The outer joints bend freely, so the finger wraps round the ball",
         floppy=True, wait=True, anvil=False, force=1.5),
    dict(name="Attempt 2: no waiting on touch",
         why="Whichever digit touches first keeps pushing the ball",
         floppy=False, wait=False, anvil=False, force=0.6),
    dict(name="Attempt 3: both digits push",
         why="Finger and thumb both control force, so the ball can drift between them",
         floppy=False, wait=True, anvil=False, force=0.6),
    dict(name="Final: all three fixes",
         why="Stiff fingertip, wait on touch, thumb holds still as an anvil",
         floppy=False, wait=True, anvil=True, force=0.6),
]


def make_floppy(model):
    """Undo fix 1: soft outer joints and the original, larger pulleys."""
    for joint, k in (("pip", 0.01), ("dip", 0.01), ("t_ip", 0.03)):
        model.jnt_stiffness[model.joint(joint).id] = k
    for geom, r in (("pip_pulley", 0.0095), ("dip_pulley", 0.008), ("t_ip_pulley", 0.0085)):
        model.geom_size[model.geom(geom).id][0] = r


def outcome(log, data, hand):
    z = (log["ball_z"] - log["ball_z"][0]) * 1000
    lift = log["phase"] == "lift"
    ball = data.xpos[hand.ball_body] * 1000
    start = np.array([-8.5, 0, -85])
    back_on_stand = np.linalg.norm(ball - start) < 3
    rose_in_grip = z[log["phase"] == "squeeze"].max() if np.any(log["phase"] == "squeeze") else 0
    return (f"rose {rose_in_grip:.0f} mm while being squeezed, max height {z.max():.0f} mm, "
            f"dropped while lifting: {'yes' if lift.any() and z[lift].min() < -5 else 'no'}, "
            f"back on its stand at the end: {'yes' if back_on_stand else 'no'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    rd.OUT.mkdir(exist_ok=True)
    all_frames = []
    for a in ATTEMPTS:
        model = mujoco.MjModel.from_xml_path(str(rd.HERE / "hand.xml"))
        if a["floppy"]:
            make_floppy(model)
        data = mujoco.MjData(model)
        renderer = None if args.no_video else mujoco.Renderer(model, height=720, width=1280)
        hand = rd.Hand(model, data)
        hand.wait_on_touch, hand.thumb_anvil, hand.pinch_force = a["wait"], a["anvil"], a["force"]
        rec = rd.Recorder(hand, renderer)
        log = rd.run(model, data, rec)
        print(f"{a['name']}\n  {outcome(log, data, hand)}")
        if renderer is not None:
            slug = a["name"].split(":")[0].lower().replace(" ", "_")  # attempt_1, ..., final
            rd.write_video(rec.frames, rd.OUT / f"{slug}.mp4")
            title = [(rec.frames[0][0], f"{a['name']}  |  {a['why']}")] * 75  # 2.5 s title card
            all_frames += title + [(img, f"{a['name']}  |  {cap}") for img, cap in rec.frames]
    if all_frames:
        rd.write_video(all_frames, rd.OUT / "attempts.mp4")
        print(f"\nSaved {rd.OUT / 'attempts.mp4'}")


if __name__ == "__main__":
    main()
