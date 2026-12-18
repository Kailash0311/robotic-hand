# Robotic Hand

Control software for a robotic hand that can handle objects with its fingers: gripping, turning and adjusting them, the way you'd spin a pen or twist a lid open. The software comes first, in simulation. Hardware comes later.

Build log: [kailashbhalaki.netlify.app/docs/robotics/software-first-robotic-hand](https://kailashbhalaki.netlify.app/docs/robotics/software-first-robotic-hand/)

## Goal

Teach a simulated multi-fingered hand to **rotate and reposition objects within its grasp**, reliably and on objects it hasn't seen before. Then move that software onto a real hand.

## Approach

1. **Start with one finger.** Model it from scratch and control it with classical control, to understand joints, tendons and contact properly.
2. **Build up to a full hand** in simulation: more fingers, a thumb, then grasping.
3. **Learn the hard skills.** Use reinforcement learning in simulation for in-hand manipulation, where hand-written controllers struggle.
4. **Move to hardware** once the software works, using the techniques published research uses to carry simulated skills onto real robots.

## Research this builds on

The plan is to reproduce key published results first, then extend them:

- **Learning Dexterous In-Hand Manipulation** (OpenAI, 2018): [arXiv 1808.00177](https://arxiv.org/abs/1808.00177)
- **Solving Rubik's Cube with a Robot Hand** (OpenAI, 2019): [arXiv 1910.07113](https://arxiv.org/abs/1910.07113)
- **In-Hand Object Rotation via Rapid Motor Adaptation** (Qi et al., 2022): [arXiv 2210.04887](https://arxiv.org/abs/2210.04887)
- **Visual Dexterity** (Chen et al., MIT, 2023): [arXiv 2211.11744](https://arxiv.org/abs/2211.11744)
- **LEAP Hand** (CMU, 2023): [CMU](https://www.cs.cmu.edu/news/2023/leap-hand)
- **MuJoCo Playground** (Google DeepMind, 2025): [arXiv 2502.08844](https://arxiv.org/abs/2502.08844), [GitHub](https://github.com/google-deepmind/mujoco_playground)

## Progress

### Milestone 1: one tendon-driven finger ([`finger-sim/`](finger-sim/))

A three-joint finger in [MuJoCo](https://mujoco.org/), driven by a flexor and an extensor tendon over joint pulleys, with two classical controllers:

- **Position control** (PID on total curl): tracks targets to within 2°.
- **Force control** (PI on fingertip force): holds 0.5–3 N to within 0.01 N.

![Force control on the fingertip](finger-sim/output/grasp_force.png)

See [`finger-sim/README.md`](finger-sim/README.md) for how to run it and what it shows.

### Adding a thumb: picking up a ball ([`pinch-sim/`](pinch-sim/))

The finger gets an opposable thumb and a realistic look. Together they pick a 10 g ball up off a stand, lift it 5 cm, hold it and put it back, either with a firm fingertip pinch or with a natural grasp where the finger wraps round the ball. `failures.py` replays the three attempts that failed on the way, one fix at a time.

See [`pinch-sim/README.md`](pinch-sim/README.md) for details.

### A motor on every joint ([`direct-hand/`](direct-hand/))

Following the approach Boston Dynamics describe for the new Atlas hand: a five-digit, 16-joint hand where every joint has its own torque-limited position servo, built for accurate simulation. One unchanged script picks up 183 of 200 random balls (size ×0.8–1.25, weight ×0.4–3, friction 0.4–1.4, off-centre), against 138 of 200 for the tendon pinch. Learning corrections on top of that script by trial and error (residual PPO, on a laptop CPU) lifts success on 300 unseen balls from 95 % to 99 %, and from 88 % to 96 % on balls heavier than any seen in training. With reward hints and staged practice it also learns the whole pick-up from nothing (99 % on unseen balls), and does just as well when it finds the ball through a simulated camera instead of being told where it is.

See [`direct-hand/README.md`](direct-hand/README.md) for details.

## Roadmap

- [x] Research the field: fundamentals, key papers and existing hands
- [x] Milestone 1: one simulated tendon-driven finger with classical position and force control
- [x] Add a thumb and pick up a ball with a pinch and with a natural wrapping grasp
- [x] Build a full five-digit hand with a motor on every joint, and compare it with the tendon hand
- [x] Learn the grasp by trial and error (reinforcement learning), with random balls
- [x] Learn the whole grasp from nothing, with hints and staged practice
- [x] Find out which kind of help mattered (the hints)
- [x] Make the learned grasp look more natural (all fingers wrap, lift only as high as asked)
- [x] Cope with camera-like errors in the ball's position
- [x] Find the ball with a camera and a small vision network instead of the simulator
- [ ] Train vision and control together, from images, on wider variety
- [x] Choose the focus problem: in-hand manipulation (rotating objects within the hand)
- [x] First learned in-hand turning: about 150° in 8 s (a contact reward was the key)
- [x] Keep turning after the first twist: 190° in 8 s (contact paid only while turning)
- [x] Past a full turn: 316° average in 8 s, fingers re-gripping
- [x] Drops traced to a test-setup flaw and fixed: 379° average, 15/100 dropped
- [x] Other shapes: cylinder 126°, cube 76° in 8 s (ball 285°)
- [ ] Many shapes, smoother turning
- [ ] Set up the learning stack and GPU training
- [ ] Milestone 2: simulate an existing research hand and reproduce a published learned in-hand manipulation result
- [ ] Go beyond reproduction with an original contribution
- [ ] Decide the hardware path and plan the move from simulation to a real hand

## Getting started

Requires Python 3.10+.

```bash
cd finger-sim
python3 -m venv .venv
.venv/bin/pip install mujoco numpy matplotlib "imageio[ffmpeg]"
.venv/bin/python run_demo.py
```

## License

MIT
