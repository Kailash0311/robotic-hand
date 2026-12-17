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

## Run it

```bash
../finger-sim/.venv/bin/python grasp.py          # video + plot
../finger-sim/.venv/bin/python robustness.py     # 200 random balls, both hands
../finger-sim/.venv/bin/python variety.py        # comparison videos
../finger-sim/.venv/bin/python train.py --steps 40000000 --name run1
```

Needs `mujoco`, `numpy`, `matplotlib`, `imageio[ffmpeg]`, `pillow`, and for
learning `torch`, `gymnasium`, `stable-baselines3`.
