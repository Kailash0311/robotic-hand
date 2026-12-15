# Finger simulation: milestone 1

A three-joint, tendon-driven finger in MuJoCo, controlled with classical control.

| File | What it is |
|---|---|
| `finger.xml` | The finger model: palm, 3 phalanges (45 / 25 / 20 mm), MCP/PIP/DIP joints, flexor and extensor tendons wrapped over joint pulleys, two pull-only motors, joint and touch sensors, and a ball to grasp |
| `controller.py` | `CurlController` (PID on total curl) and `ForceController` (PI on fingertip force), both split into antagonistic tendon tensions |
| `run_demo.py` | Runs the free-motion and grasp experiments; writes `output/finger_demo.mp4`, `output/free_motion.png` and `output/grasp_force.png` |

## Run it

```bash
.venv/bin/python run_demo.py
```

Interactive viewer (drag the finger, pull the tendons with the control sliders):

```bash
.venv/bin/mjpython -m mujoco.viewer --mjcf=finger.xml
```

## Results (MuJoCo 4.1, 1 ms timestep, runs on a laptop CPU)

- **Position control:** total curl tracks targets of 0°, 135°, 270° and 67.5° to within 2°, settling in about 0.2 s.
- **Force control:** fingertip squeeze force holds 1.0, 3.0 and 0.5 N targets to within 0.01 N.

## What this model teaches

- **Under-actuation.** Two tendons drive three joints, so you can choose how much the finger curls overall, but not each joint separately. Gravity, pulley sizes and contact decide how the curl is shared: in free motion the MCP joint curls first, while PIP and DIP follow.
- **Antagonistic control.** Tendons can only pull, so every command is split between flexor and extensor, with a small co-contraction tension to keep both taut.
- **Contact is the hard part.** While the finger closes on the ball, the touch reading briefly chatters as the fingertip slips and rolls before settling. That contact-switching behaviour is the core difficulty of dexterous manipulation.

## Modelling notes

- Tendons wrap over cylinder "pulleys" at each joint (MCP 11 mm, PIP 9.5 mm, DIP 8 mm). Straight point-to-point routing stopped each joint at about 57°, because the routing sites met.
- The palm–proximal collision is excluded; the knuckle is a rolling joint surface.
- The fingertip touch sensor covers the whole distal phalanx.

## Next

- Give each joint its own actuator, or add a third tendon, and compare it with the under-actuated version.
- Add the thumb and a second finger, then try a pinch grasp.
- Swap in a research hand from MuJoCo Menagerie (LEAP, Allegro, Shadow) and start on learned control.
