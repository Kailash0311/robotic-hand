"""A more natural grasp: all three finger joints free to curl (no stiff fingertip).

The hand comes down 8 mm lower, so the fingertip reaches below the ball's
centre and the finger wraps round it, while the thumb holds still as an
anvil. The ball shifts in the grip, as it would in a real hand, but it is held
securely and put back on its stand.

Usage:
  ../finger-sim/.venv/bin/python natural_grasp.py   # writes output/natural_grasp.mp4
"""

import mujoco
import numpy as np

import run_demo as rd
from failures import make_floppy


def main():
    model = mujoco.MjModel.from_xml_path(str(rd.HERE / "hand.xml"))
    make_floppy(model)
    data = mujoco.MjData(model)
    hand = rd.Hand(model, data)
    hand.grip_height, hand.thumb_anvil, hand.pinch_force = -0.008, True, 0.6
    rec = rd.Recorder(hand, mujoco.Renderer(model, height=720, width=1280))
    log = rd.run(model, data, rec)
    rd.write_video([(img, f"Natural grasp  |  {cap}") for img, cap in rec.frames],
                   rd.OUT / "natural_grasp.mp4")
    print(rd.summarize(log))
    print("ball ends at", np.round(data.xpos[hand.ball_body] * 1000, 1), "mm (started at -8.5, 0, -85)")
    q = {n: round(float(np.degrees(data.qpos[model.joint(n).qposadr[0]])), 0) for n in ("mcp", "pip", "dip")}
    print("saved", rd.OUT / "natural_grasp.mp4")


if __name__ == "__main__":
    main()
