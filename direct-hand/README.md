# A motor on every joint

The second hand in this project, modelled on how Boston Dynamics describe
the hand on their new electric Atlas: every joint has its own motor
("directly actuated"), and the hand is built to be simulated accurately so
that skills can be trained in simulation and carried over to the robot.

![The motor-per-joint hand picking up a ball](output/grasp.png)

## The model (`build_hand.py` → `hand.xml`)

- Palm-down hand, four fingers and an opposable thumb: **16 joints**.
  - each finger: knuckle (mcp), middle joint (pip), tip joint (dip)
  - thumb: sideways swing (abduction), base flexion (cmc), knuckle (mcp), tip (ip)
- Every joint is driven by a **position servo with a torque limit**
  (0.06 N·m by default). Asking a joint to bend further than an object allows
  makes it press with at most that torque. That is the whole grasp
  "controller": no tendons, no force sensing.
- Three slides move the whole hand (x, y, up/down), standing in for an arm.
- The hand never collides with itself (contact bitmasks), only with the ball,
  stand and table. Skin look matches `pinch-sim`.

## Scripted grasp (`grasp.py`)

Open → lower over the ball → close all digits to an over-curled pose →
lift 60 mm → hold → put back (lowering a few extra mm if the ball settled
higher in the hand) → open from where the fingers actually are → raise.

Nominal 50 mm, 50 g ball: lifted, held by thumb, middle and ring fingers
against the palm (about 2.3 N thumb, 1.4–1.5 N fingers, 4.3 N palm), put
back on its stand.

## Robustness (`robustness.py`)

200 random balls, the same for both hands, each hand running its usual
script unchanged. Each ball is ×0.8–1.25 the nominal size, ×0.4–3 the
weight, has friction 0.4–1.4, and sits up to 40 % of its radius off-centre.

| hand | succeeded | where it fails |
|---|---|---|
| tendon finger + thumb (`pinch-sim`) | 138 / 200 (69 %) | 100 % up to about ×1.14 size, 7 % above: the ball slides in the pinch |
| motor on every joint (this folder) | 183 / 200 (92 %) | mostly balls pushed back toward the thumb, which the thumb bumps while the hand lowers |

Not a perfectly fair fight: the tendon hand pinches with one finger at a
gentle 0.6 N, the new hand wraps four digits and the palm round the ball.
That is the point, though: more digits that each have their own motor
tolerate much more variety without any change to the script.

`variety.py` renders `output/variety.mp4` (four different balls) and
`output/big_ball.mp4` (both hands on a ball 20 % bigger).

## Learning to grasp (`env.py`, `train.py`)

A Gymnasium environment where the hand learns the pick-up by trial and
error with PPO (Stable-Baselines3, CPU only):

- observation (66 numbers): joint angles, speeds and targets, hand position,
  ball position relative to the palm and its velocity, which digits touch the
  ball, time left
- action (19 numbers): change in each joint's target (at most 2 rad/s) and
  small hand movements
- every episode a new random ball (same ranges as above) and a random start
- reward: get over the ball, touch it with thumb and fingers, lift it, hold it;
  knocking it off the stand ends the episode

The ball position comes from the simulator. A real robot would have to
estimate it with a camera.

### Results

**From scratch (`GraspEnv`)**: stopped after 7.6M steps (about 15 min,
8 environments) with 0 % success; the policy learned to hover near the ball.
Learning a dexterous grasp from nothing needs far more samples, staged
practice, or both.

**Residual (`ResidualGraspEnv`, `train.py --residual`)**: the script runs on
its own clock and the policy adds corrections (±0.35 rad per joint target,
±15 mm sideways and ±10 mm vertically for the hand). Success while practising rose from
about 50 % to 97 % within 2M steps. Trained 20M steps (41 min); the model is
in `models/res1/`.

![Learning curve](output/learning_curve.png)

`evaluate.py`, 300 unseen balls per set, same balls for both:

| test balls | script | script + learned |
|---|---|---|
| familiar (training ranges) | 284 | **297** |
| more slippery (friction 0.25–0.4) | 284 | **297** |
| heavier (×3–5, 150–250 g) | 263 | **287** |
| bigger (×1.25–1.4) | 245 | 241 |

The clearest learned correction: shifting the hand towards an off-centre
ball (correlation 0.9 sideways, 0.5 front-to-back). Bigger balls than it ever
saw don't improve. Balls more than about 11 mm off-centre roll off the stand
by themselves, so there is no further-off-centre test.
`compare_video.py` renders `output/learned_vs_script.mp4`.

**From scratch with hints and staged practice (`GraspEnv(staged=True)`,
`train.py --staged`)**: two extra reward terms (finger curl while the palm is
over the ball; credit for any lift) and a start height that rises 1 cm each
time the success rate passes 60 %, up to 6 cm. Zero success for 5.5M steps,
then 0 → 97 % within about 0.5M steps; stopped at 16M (32 min). Model in
`models/stage1/`. Evaluated from the highest start (`evaluate.py --scratch
--name stage1`): familiar 297, more slippery 297, heavier 285, bigger 256
(of 300). It grasps with thumb, middle and ring, often with other fingers
sticking out, and lifts far above 6 cm because nothing rewards stopping.
Ablation, `train.py --staged --hints-only` (hints, but always the full 6 cm
start; model in `models/hints1/`): first success at 8.4M steps instead of
5.5M; eval familiar 298, slippery 298, heavier 160, bigger 256. So the hints
are what make it learnable; staged practice speeds it up. The heavier-ball
gap (160 vs 285) is from single runs per setting, so it may be seed noise.
`scratch_video.py` renders `output/learned_from_scratch.mp4`.

![Learning curves](output/learning_curves.png)

**Natural-looking grasp (`--natural`, fine-tuned from stage1, `models/nat1/`)**:
adds costs for lifting above 6 cm, for uneven curl across the four fingers,
and for jerky motion. 12M more steps (24 min). Lift while practising ~57–66 mm
(was ~160). Eval: familiar 298, slippery 298, heavier 294, bigger 257.
`scratch_video.py --name nat1` renders `output/learned_nat1.mp4`.

**Camera-like errors (`--camera-noise`, `models/cam1/`)**: the ball position
the policy sees gets Gaussian noise each step; when more than one digit touches
the ball, half the time the last estimate is repeated; ball velocity is hidden.
`evaluate.py --camera-noise <m>`, 200 balls per set (familiar / heavier):

| camera error | nat1 (trained exact) | cam1 (fine-tuned at 2 cm) |
|---|---|---|
| 0 | 99 % / 98 % | 99 % / 82 % |
| 1 cm | 97 % / 81 % | 99 % / 84 % |
| 2 cm | 76 % / 38 % | 99 % / 76 % |
| 5 cm | 44 % / 8 % | 85 % / 43 % |

![Success against camera error](output/camera_noise.png)

**A real (simulated) camera (`vision.py`, `models/ballnet.pt`)**: a fixed
camera `eye` in front of the work area renders 64×64 RGB every step. A small
CNN (4 conv layers) regresses the ball's position. Data: 640 episodes of cam1
with random action jitter, 62k frames (`vision.py collect`, ~1 min); training
15 epochs, ~2 min on CPU; held-out frames: median error 1.4 mm, 90th
percentile 3.6 mm. Closed loop on 200 unseen balls per set (`vision.py test`),
exact position vs camera estimate:

| | cam1 exact | cam1 + camera | nat1 exact | nat1 + camera |
|---|---|---|---|---|
| familiar | 198 | 198 (1.4 mm) | 198 | 198 (4.7 mm) |
| more slippery | 198 | 198 (1.3 mm) | 198 | 198 (4.7 mm) |
| bigger | 171 | 170 (2.7 mm) | 172 | 171 (5.6 mm) |
| heavier | 163 | 176 (2.0 mm) | 194 | 152 (4.1 mm) |

(median camera error in brackets). The camera net was trained on cam1's
trajectories; under nat1 it sees unfamiliar views, errors triple and heavy
balls suffer: distribution shift. `vision.py video` renders
`output/camera_grasp.mp4`.

## Turning the ball in the hand (`inhand.py`)

Palm up (`build(palm_up=True)`), ball resting in the hand; PPO rewards spin
about the vertical axis (clipped at 3 rad/s), penalises the ball drifting
off-centre and ends the episode with -10 on a drop. 8 s episodes, control
every 40 ms, random size 0.8–1.2×, mass 0.4–2×, friction 0.6–1.4. Tested on
100 unseen balls (seeds 70,000,000+):

| Model | Hand | Steps | Mean turn in 8 s | Dropped |
|---|---|---|---|---|
| spin1 | 16 joints, curl only | 30M | 10° | 22 |
| spin_noabd | 16 joints + contact hint | 30M | 91° | 20 |
| spin2 | 20 joints (finger abduction ±20°) + contact hint | 30M | 100° | 26 |
| spin3 | spin2 trained on | +40M | 151° (median 145°) | 25 |
| spin4_control | spin3 trained on, same reward | +30M | 158° (median 143°) | 24 |
| spin4 | spin3 trained on, `--steady` | +30M | 190° (median 202°) | 26 |
| spin5 | spin4 trained on, `--steady` | +40M | 316° (median 368°) | 26 |
| spin5, `--hold-start` test | same model | | 292° (median 321°) | 16 |
| spin6 | spin5, `--steady --hold-start` | +30M | **379°** (median 425°) | 15 |

`--steady` pays the touch hint only while the ball turns (after the first
second), so clamping stops paying. spin3/control turn ~145° in 4 s then go
flat; spin4 keeps turning at ~10°/s; spin5 keeps ~30°/s to the end. Digit
re-contacts per second (after 1 s, balls kept): spin3 1.4, spin4 2.9, spin5 4.9.
Drops stayed at ~25%: all in the first second, because the ball rolled off
during the 100-step settle before control (dropped balls started 19 mm
off-centre at 142 mm/s). `--hold-start` pins the ball during the settle; a
motionless hand then drops 28/100. spin6's remaining drops are all but one in
the first 0.65 s (bigger, heavier balls placed off to one side). No
finger gaiting yet. The ablation (spin_noabd, `--no-abd`) shows the contact
hint did most of the work; abduction added ~10° at 30M (one seed each).

### Other shapes (`--shapes sphere,box,cylinder`)

`build(shape=...)`: box = cube of half-side 0.8 r; cylinder = radius 0.9 r,
half-height 0.8 r, upright. Mean turn in 8 s (drops of 100), `--hold-start`:

| Model | Sphere | Cylinder | Box |
|---|---|---|---|
| spin6 (spheres only) | 379° (15) | 34° (7) | 24° (1) |
| shapes1 (3 shapes, +40M from spin6) | 277° (19) | 103° (1) | 64° (3) |
| shapes2 (+60M from shapes1) | 285° (9) | 126° (0) | 76° (1) |

| cube1 (box only, +40M from shapes2) | 28° (27) | 49° (2) | 33° (3) |
| shapes3 (`--upright 1.0`, +40M from shapes2) | 268° (15) | 129° (0) | 75° (1) |
| shapes3_control (no upright, +40M from shapes2) | 229° (10) | 102° (0) | 58° (0) |

The cube tends to tip onto an edge and wedge between the fingers. Cube-only
training forgot the sphere and didn't help the cube. `--upright` scales the
positive turn reward down while a box/cylinder is tipped. It beat its control,
but the control itself fell 20–30% below its start: one seed each is not
enough to call it.

## Run it

```bash
../finger-sim/.venv/bin/python grasp.py          # video + plot
../finger-sim/.venv/bin/python robustness.py     # 200 random balls, both hands
../finger-sim/.venv/bin/python variety.py        # comparison videos
../finger-sim/.venv/bin/python train.py --residual --steps 20000000 --name res1
cp output/rl/res1/{model.zip,vecnorm.pkl} models/res1/   # or use the saved one
../finger-sim/.venv/bin/python evaluate.py --name res1     # uses models/res1 if there is no local run
../finger-sim/.venv/bin/python train.py --staged --steps 16000000 --name stage1
../finger-sim/.venv/bin/python evaluate.py --scratch --name stage1
../finger-sim/.venv/bin/python train.py --staged --hints-only --natural --from stage1 --steps 12000000 --name nat1
../finger-sim/.venv/bin/python train.py --staged --hints-only --natural --camera-noise 0.02 --from nat1 --steps 12000000 --name cam1
../finger-sim/.venv/bin/python evaluate.py --scratch --name cam1 --camera-noise 0.02
../finger-sim/.venv/bin/python vision.py collect && ../finger-sim/.venv/bin/python vision.py train
../finger-sim/.venv/bin/python vision.py test --policy cam1
../finger-sim/.venv/bin/python inhand.py train --steps 30000000 --name spin2
../finger-sim/.venv/bin/python inhand.py train --from spin2 --steps 40000000 --name spin3
../finger-sim/.venv/bin/python inhand.py test --name spin3 && ../finger-sim/.venv/bin/python inhand.py video --name spin3
../finger-sim/.venv/bin/python inhand.py train --steady --from spin3 --steps 30000000 --name spin4
../finger-sim/.venv/bin/python inhand.py train --steady --from spin4 --steps 40000000 --name spin5
../finger-sim/.venv/bin/python inhand.py train --steady --hold-start --from spin5 --steps 30000000 --name spin6
../finger-sim/.venv/bin/python inhand.py test --hold-start --name spin6
../finger-sim/.venv/bin/python inhand.py train --steady --hold-start --shapes sphere,box,cylinder --from spin6 --steps 40000000 --name shapes1
../finger-sim/.venv/bin/python inhand.py test --hold-start --shapes box --name shapes2
```

Needs `mujoco`, `numpy`, `matplotlib`, `imageio[ffmpeg]`, `pillow`, and for
learning `torch`, `gymnasium`, `stable-baselines3`.
