"""How robust is each hand? Same scripted pick-up, many different balls.

For each trial we draw a random ball and place it slightly off-centre, then
run the hand's normal pick-up script without telling it anything changed:

    size      x0.8 .. x1.25 of the nominal radius
    weight    x0.4 .. x3    of the nominal mass
    friction  0.4 .. 1.4    (1.0 = grippy rubber, 0.4 = slippery plastic)
    position  up to 40 % of the radius off-centre, any direction

A trial succeeds if the ball rises with the hand (at least 80 % of the lift)
and is not dropped while held.

Runs both hands:
    tendon  - pinch-sim: one tendon-driven finger + thumb, force-controlled pinch
    direct  - this folder: five digits, a position servo with a torque limit per joint

Usage:
    ../finger-sim/.venv/bin/python robustness.py [--trials 200]
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PINCH = HERE.parent / "pinch-sim"
OUT = HERE / "output"


def draw(rng):
    ang = rng.uniform(0, 2 * np.pi)
    off = rng.uniform(0, 0.4)
    return dict(size=rng.uniform(0.8, 1.25), mass=np.exp(rng.uniform(np.log(0.4), np.log(3))),
                friction=rng.uniform(0.4, 1.4), off=(off * np.cos(ang), off * np.sin(ang)))


def trial_direct(case, torque=0.06):
    import grasp
    r = 0.025 * case["size"]
    sc = grasp.Scene(ball_radius=r, ball_mass=0.05 * case["mass"], ball_friction=case["friction"],
                     ball_xy=(grasp.bh.BALL_X + case["off"][0] * r, case["off"][1] * r), torque=torque)
    log, _ = grasp.run(sc)
    s = grasp.summarize(sc, log)
    hold = [row["ball_z"] for row in log if row["phase"] in ("lift", "hold")]
    dropped = min(hold[-len(hold) // 2:]) < 0.5 * grasp.LIFT
    return bool(s["lifted"] and not dropped)


def trial_tendon(case):
    sys.path.insert(0, str(PINCH))
    import mujoco
    import run_demo as rd
    m = mujoco.MjModel.from_xml_path(str(PINCH / "hand.xml"))
    g, b = m.geom("ball").id, m.body("ball").id
    r0 = m.geom_size[g][0]
    r = r0 * case["size"]
    m.geom_size[g][0] = r
    m.body_mass[b] *= case["mass"]
    m.body_inertia[b] = 0.4 * m.body_mass[b] * r**2
    m.geom_friction[g][0] = case["friction"]
    q = m.jnt_qposadr[m.joint("ball").id]
    m.qpos0[q] += case["off"][0] * r
    m.qpos0[q + 1] += case["off"][1] * r
    m.qpos0[q + 2] += r - r0  # a bigger ball sits higher on the tee
    d = mujoco.MjData(m)
    h = rd.Hand(m, d)
    rec = rd.Recorder(h, None)
    log = rd.run(m, d, rec)
    z = log["ball_z"] - log["ball_z"][0]
    lift = log["phase"] == "lift"
    if not lift.any():
        return False
    zl = z[lift]
    # The tendon script's lift phase is: up 1.5 s, hold 1.5 s, down 1.5 s.
    held = zl[len(zl) // 3: 2 * len(zl) // 3]
    return bool(zl.max() > 0.8 * rd.LIFT_HEIGHT and held.min() > 0.5 * rd.LIFT_HEIGHT)


def run_one(args):
    which, case = args
    try:
        return trial_direct(case) if which == "direct" else trial_tendon(case)
    except Exception as e:  # a crash counts as a failure, but say so
        print(which, "error:", e, file=sys.stderr)
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = [draw(rng) for _ in range(args.trials)]
    results = {}
    with Pool(8) as pool:
        for which in ("tendon", "direct"):
            ok = pool.map(run_one, [(which, c) for c in cases])
            results[which] = ok
            print(f"{which}: {sum(ok)}/{len(ok)} succeeded")
    OUT.mkdir(exist_ok=True)
    rows = [dict(**{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()},
                 tendon=results["tendon"][i], direct=results["direct"][i]) for i, c in enumerate(cases)]
    (OUT / "robustness.json").write_text(json.dumps(rows, indent=1))
