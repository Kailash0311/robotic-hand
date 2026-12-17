# Adding a thumb: picking up a ball

The Milestone 1 finger gets an opposable thumb and a cleaner-looking scene.
Together they pick a 10 g ball up off its stand with a controlled pinch, lift
it 5 cm, hold it, and put it back.

## What's in the model (`hand.xml`)

- **Finger:** the same three-joint, two-tendon design as Milestone 1, with
  stiffer outer joints so the fingertip stays firm in a pinch.
- **Thumb:** hangs below the palm. A position-controlled `cmc` joint swings it
  from out to the side into opposition, and a flexor/extensor tendon pair
  curls its two joints (`t_mcp`, `t_ip`).
- **Lift:** the whole hand sits on a vertical slide so it can raise the ball.
- **Look:** skin-coloured, smooth tapered fingers with nails, the other three
  fingers curled into the palm, and the tendons hidden inside. These shapes are
  visual only; the physics uses the simple capsules underneath.
- **Scene:** studio lighting with shadows, a ball on a wooden stand with a ring
  of studs that cradles it.

## The controller (`run_demo.py`)

1. Open hand, thumb out to the side.
2. The thumb swings into opposition.
3. Finger and thumb close gently. Each one freezes where it first touches the
   ball, so neither knocks it off the stand while waiting for the other.
4. The finger squeezes to 0.6 N (force control) against the thumb, which holds
   its position like an anvil.
5. Lift, hold, put back.
6. Release, open, back away, thumb out.

## Results

- Squeeze held at 0.60 N (±0.02) while lifting; the ball weighs about 0.1 N.
- Ball lifted 48.9 mm for a 50 mm hand lift (about 1 mm of slip), no drop.
- The ball ends back on its stand where it started.

## Other scripts

- `failures.py` replays the three attempts that failed, one fix at a time:
  floppy finger joints (the finger wraps round the ball and drags it into the
  hand), no waiting on touch (the ball is knocked off its stand), and both
  digits pushing (the ball drifts and misses the stand on the way down).
- `natural_grasp.py` keeps all finger joints free and lowers the hand 8 mm, so
  the finger wraps under the ball and cradles it: a more natural grasp that
  still puts the ball back on its stand.

## Run it

```bash
../finger-sim/.venv/bin/python run_demo.py            # writes output/pinch_demo.mp4 and output/pinch.png
../finger-sim/.venv/bin/mjpython -m mujoco.viewer --mjcf=hand.xml   # interactive viewer
```

## Lessons

- An under-actuated finger (two tendons, three joints) wraps around the object
  when squeezed, and the ball gets pulled up into the palm. A fingertip pinch
  needs stiff outer joints, or separate control of them.
- Contact first by one digit pushes a loose object around. Holding still on
  touch until the other digit arrives fixes it.
- Two digits that both regulate force leave the object free to drift between
  them. Letting one hold position keeps it in place.
