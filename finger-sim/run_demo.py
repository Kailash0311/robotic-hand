"""Run the finger through two experiments and save a video and plots.

  1. Free motion: track a sequence of curl targets (straight -> half -> full -> ...).
  2. Grasp: close onto a ball, then hold a chosen fingertip squeeze force.

Usage:
  .venv/bin/python run_demo.py            # writes output/finger_demo.mp4 and output/*.png
  .venv/bin/python run_demo.py --no-video # plots only (faster)

Interactive viewer (drag joints, pull tendons with the sliders):
  .venv/bin/mjpython -m mujoco.viewer --mjcf=finger.xml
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


def set_object_enabled(model, enabled: bool) -> None:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "object")
    model.geom_contype[gid] = 1 if enabled else 0
    model.geom_conaffinity[gid] = 1 if enabled else 0
    model.geom_rgba[gid, 3] = 1.0 if enabled else 0.0


def sensor(model, data, name):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr, dim = model.sensor_adr[sid], model.sensor_dim[sid]
    return data.sensordata[adr:adr + dim]


def run_free_motion(model, data, renderer, frames):
    """Track a staircase of curl targets."""
    set_object_enabled(model, False)
    mujoco.mj_resetData(model, data)
    ctrl = CurlController()
    schedule = [(0.0, 1.5), (0.5, 1.5), (1.0, 1.5), (0.25, 1.5), (0.0, 1.5)]
    dt = model.opt.timestep
    log = {k: [] for k in ("t", "target", "curl", "mcp", "pip", "dip", "flexor", "extensor")}
    t = 0.0
    for target, duration in schedule:
        for _ in range(int(duration / dt)):
            flex, ext = ctrl(data.qpos, data.qvel, target, dt)
            data.ctrl[:] = [flex, ext]
            mujoco.mj_step(model, data)
            t += dt
            deg = np.degrees(data.qpos)
            for k, v in zip(log, (t, target * 270, deg.sum(), *deg, flex, ext)):
                log[k].append(v)
            capture(renderer, data, frames, t, f"Free motion: curl target {target:.0%}")
    return {k: np.array(v) for k, v in log.items()}


def run_grasp(model, data, renderer, frames):
    """Close onto the ball with position control, then switch to force control."""
    set_object_enabled(model, True)
    mujoco.mj_resetData(model, data)
    curl, force = CurlController(), ForceController()
    dt = model.opt.timestep
    force_schedule = [(1.0, 2.0), (3.0, 2.0), (0.5, 2.0)]  # (N, seconds)
    log = {k: [] for k in ("t", "phase", "force_target", "touch", "flexor", "extensor")}
    t = 0.0

    # Phase A: hold the finger straight briefly, then close gently (a slow ramp
    # in the curl target) until the fingertip touches the ball.
    while t < 3.0 and (t < 0.5 or sensor(model, data, "tip_touch")[0] < 0.05):
        ramp = 0.0 if t < 0.5 else min(0.6, 0.3 * (t - 0.5))
        flex, ext = curl(data.qpos, data.qvel, ramp, dt)
        data.ctrl[:] = [flex, ext]
        mujoco.mj_step(model, data)
        t += dt
        record(log, t, "close", 0.0, sensor(model, data, "tip_touch")[0], flex, ext)
        capture(renderer, data, frames, t, "Grasp: closing onto the ball")

    # Phase B: regulate the fingertip squeeze force.
    for target, duration in force_schedule:
        for _ in range(int(duration / dt)):
            touch = sensor(model, data, "tip_touch")[0]
            flex, ext = force(touch, target, dt)
            data.ctrl[:] = [flex, ext]
            mujoco.mj_step(model, data)
            t += dt
            record(log, t, "force", target, sensor(model, data, "tip_touch")[0], flex, ext)
            capture(renderer, data, frames, t, f"Grasp: holding {target:.1f} N at the fingertip")
    return {k: np.array(v) for k, v in log.items()}


def record(log, *values):
    for k, v in zip(log, values):
        log[k].append(v)


_last_frame_t = [-1.0]


def capture(renderer, data, frames, t, caption):
    if renderer is None or t - _last_frame_t[0] < 1.0 / FPS - 1e-9:
        return
    _last_frame_t[0] = t
    renderer.update_scene(data, camera="side")
    frames.append((renderer.render().copy(), caption))


def plot_free(log, path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax = axes[0]
    ax.plot(log["t"], log["target"], "k--", lw=1.2, label="target total curl")
    ax.plot(log["t"], log["curl"], lw=2, label="measured total curl")
    for name in ("mcp", "pip", "dip"):
        ax.plot(log["t"], log[name], lw=1, alpha=0.8, label=f"{name.upper()} angle")
    ax.set_ylabel("degrees")
    ax.set_title("Free motion: PID control of total curl")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(log["t"], log["flexor"], color="#c0392b", label="flexor tension")
    ax.plot(log["t"], log["extensor"], color="#2e5fa8", label="extensor tension")
    ax.set_ylabel("newtons")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_grasp(log, path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax = axes[0]
    force_phase = log["phase"] == "force"
    ax.plot(log["t"][force_phase], log["force_target"][force_phase], "k--", lw=1.2, label="target force")
    ax.plot(log["t"], log["touch"], lw=2, label="fingertip touch sensor")
    ax.set_ylabel("newtons")
    ax.set_title("Grasp: close onto the ball, then PI control of squeeze force")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(log["t"], log["flexor"], color="#c0392b", label="flexor tension")
    ax.plot(log["t"], log["extensor"], color="#2e5fa8", label="extensor tension")
    ax.set_ylabel("newtons")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_video(frames, path):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8) as writer:
        for img, caption in frames:
            im = Image.fromarray(img)
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, im.width, 34], fill=(20, 20, 24))
            draw.text((12, 10), caption, fill=(240, 240, 240))
            writer.append_data(np.asarray(im))


def summarize(free, grasp):
    lines = []
    # Steady-state error at the end of each free-motion step.
    step_ends = np.where(np.diff(free["target"]) != 0)[0].tolist() + [len(free["t"]) - 1]
    for i in step_ends:
        lines.append(f"  curl target {free['target'][i]:5.1f} deg -> measured {free['curl'][i]:6.1f} deg")
    lines.append("")
    force_phase = grasp["phase"] == "force"
    t, ft, touch = grasp["t"][force_phase], grasp["force_target"][force_phase], grasp["touch"][force_phase]
    ends = np.where(np.diff(ft) != 0)[0].tolist() + [len(t) - 1]
    for i in ends:
        window = slice(max(i - 300, 0), i + 1)  # last 0.3 s of each step
        lines.append(f"  force target {ft[i]:.1f} N -> held {touch[window].mean():.2f} N (+/- {touch[window].std():.2f})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(HERE / "finger.xml"))
    data = mujoco.MjData(model)
    renderer = None if args.no_video else mujoco.Renderer(model, height=528, width=704)
    frames = []

    free = run_free_motion(model, data, renderer, frames)
    _last_frame_t[0] = -1.0
    grasp = run_grasp(model, data, renderer, frames)

    plot_free(free, OUT / "free_motion.png")
    plot_grasp(grasp, OUT / "grasp_force.png")
    if renderer is not None:
        write_video(frames, OUT / "finger_demo.mp4")
    print(summarize(free, grasp))
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
