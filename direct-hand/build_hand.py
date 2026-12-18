"""Build the motor-per-joint hand (MJCF) from a few numbers.

Design idea, taken from how Boston Dynamics describe the new Atlas hand:
every joint has its own motor ("directly actuated"), and the model is kept
simple and exact so that what is learned in simulation can carry over to a
real hand.

The hand is palm-down, fingers pointing along +x, thumb at the back of the
palm on the index side (-y). It reaches down over a ball on a short stand.

    4 fingers x 3 joints (mcp, pip, dip)        = 12
    thumb: abduction, cmc flexion, mcp, ip       =  4
                                                  ---
    hand joints, each with its own motor          16
    plus three slides that move the whole hand (x, y, lift)

Each joint motor is a position servo with a torque limit. Asking a finger
to curl further than the ball allows makes it press with at most that
torque, which is how a grasp stays gentle without a force sensor.

Usage:
    python build_hand.py            # writes hand.xml
    build(ball_radius=..., ...)     # used by the other scripts
"""

import math
from pathlib import Path

HERE = Path(__file__).parent

# name, y offset, (proximal, middle, distal) lengths, radius
FINGERS = [
    ("index", -0.0285, (0.044, 0.026, 0.021), 0.0089),
    ("middle", -0.0095, (0.048, 0.029, 0.022), 0.0091),
    ("ring", 0.0095, (0.045, 0.027, 0.021), 0.0087),
    ("little", 0.0285, (0.036, 0.021, 0.019), 0.0080),
]
FINGER_RANGES = {"abd": (-20, 20), "mcp": (-10, 90), "pip": (0, 105), "dip": (0, 85)}
THUMB = dict(pos=(-0.066, -0.020, -0.008), lengths=(0.030, 0.030, 0.025), radii=(0.0115, 0.0102, 0.0094))
THUMB_RANGES = {"t_abd": (-35, 35), "t_cmc": (-40, 70), "t_mcp": (-10, 80), "t_ip": (-10, 90)}

TABLE_Z = -0.16
STAND_H = 0.03   # stand height above the table
STAND_R = 0.011
BALL_X = -0.030  # ball rests under the front half of the palm


def ball_rest_z(r):
    """Height of the ball's centre when resting on the stand's top rim."""
    top = TABLE_Z + STAND_H
    return top + (r**2 - STAND_R**2) ** 0.5


def _finger(name, y, lengths, radius, abd=False):
    lp, lm, ld = lengths
    r_m, r_d = radius * 0.92, radius * 0.84
    j = FINGER_RANGES
    return f"""
      <body name="{name}_proximal" pos="0 {y} 0">{f'''
        <joint name="{name}_abd" axis="0 0 1" range="{j['abd'][0]} {j['abd'][1]}"/>''' if abd else ""}
        <joint name="{name}_mcp" range="{j['mcp'][0]} {j['mcp'][1]}"/>
        <geom name="{name}_proximal" fromto="0 0 0 {lp} 0 0" size="{radius}"/>
        <body name="{name}_middle" pos="{lp} 0 0">
          <joint name="{name}_pip" range="{j['pip'][0]} {j['pip'][1]}"/>
          <geom name="{name}_middle" fromto="0 0 0 {lm} 0 0" size="{r_m:.4f}"/>
          <body name="{name}_distal" pos="{lm} 0 0">
            <joint name="{name}_dip" range="{j['dip'][0]} {j['dip'][1]}"/>
            <geom name="{name}_distal" fromto="0 0 0 {ld - r_d:.4f} 0 0" size="{r_d:.4f}"/>
            <geom class="nail" size="{r_d * 0.85:.4f} {r_d * 0.72:.4f} 0.0012" pos="{ld - r_d * 1.4:.4f} 0 {r_d * 0.78:.4f}"/>
            <site name="{name}_tip" pos="{ld - r_d:.4f} 0 0"/>
          </body>
        </body>
      </body>"""


def _thumb():
    (x, y, z), (l0, l1, l2), (r0, r1, r2) = THUMB["pos"], THUMB["lengths"], THUMB["radii"]
    j = THUMB_RANGES
    # Thumb frame: local x points down (world -z), local z faces the fingers (world +x).
    return f"""
      <body name="thumb_base" pos="{x} {y} {z}" euler="0 90 0">
        <joint name="t_abd" axis="0 0 1" range="{j['t_abd'][0]} {j['t_abd'][1]}"/>
        <joint name="t_cmc" axis="0 -1 0" range="{j['t_cmc'][0]} {j['t_cmc'][1]}"/>
        <geom name="thumb_metacarpal" fromto="0 0 0 {l0} 0 0" size="{r0}"/>
        <body name="thumb_proximal" pos="{l0} 0 0">
          <joint name="t_mcp" axis="0 -1 0" range="{j['t_mcp'][0]} {j['t_mcp'][1]}"/>
          <geom name="thumb_proximal" fromto="0 0 0 {l1} 0 0" size="{r1}"/>
          <body name="thumb_distal" pos="{l1} 0 0">
            <joint name="t_ip" axis="0 -1 0" range="{j['t_ip'][0]} {j['t_ip'][1]}"/>
            <geom name="thumb_distal" fromto="0 0 0 {l2 - r2:.4f} 0 0" size="{r2}"/>
            <geom class="nail" size="{r2 * 0.85:.4f} {r2 * 0.72:.4f} 0.0013" pos="{l2 - r2 * 1.4:.4f} 0 {-r2 * 0.78:.4f}"/>
            <site name="thumb_tip" pos="{l2 - r2:.4f} 0 0"/>
          </body>
        </body>
      </body>"""


def finger_joints(abd=False):
    return (("abd",) if abd else ()) + ("mcp", "pip", "dip")


def joint_names(abd=False):
    """abd=True adds a sideways (abduction) joint at each finger's knuckle."""
    names = [f"{f[0]}_{j}" for f in FINGERS for j in finger_joints(abd)]
    return names + ["t_abd", "t_cmc", "t_mcp", "t_ip"]


def _object(shape, r, density, friction):
    """The object's collision geom (always named 'ball') and its markings.

    sphere: radius r. box: a cube of half-side 0.8 r. cylinder: radius 0.9 r,
    half-height 0.8 r, standing upright.
    """
    common = f'density="{density:.1f}" material="ball" friction="{friction} 0.01 0.001" condim="4" contype="1" conaffinity="3"'
    if shape == "sphere":
        return f'''      <geom name="ball" type="sphere" size="{r}" {common}/>
      <!-- markings so you can see it turn (looks only) -->
      <geom class="look" type="ellipsoid" size="{r * 1.004:.5f} {r * 0.3:.5f} {r * 1.004:.5f}" rgba="0.97 0.95 0.9 1"/>
      <geom class="look" type="sphere" size="{r * 0.28:.5f}" pos="{r * 0.82:.5f} 0 0" rgba="0.15 0.2 0.35 1"/>'''
    if shape == "box":
        a = 0.8 * r
        return f'''      <geom name="ball" type="box" size="{a:.5f} {a:.5f} {a:.5f}" {common}/>
      <geom class="look" type="box" size="{a * 1.01:.5f} {a * 0.25:.5f} {a * 1.01:.5f}" rgba="0.97 0.95 0.9 1"/>'''
    if shape == "cylinder":
        return f'''      <geom name="ball" type="cylinder" size="{0.9 * r:.5f} {0.8 * r:.5f}" {common}/>
      <geom class="look" type="box" size="{0.9 * r:.5f} {0.2 * r:.5f} {0.81 * r:.5f}" rgba="0.97 0.95 0.9 1"/>'''
    raise ValueError(shape)


def build(ball_radius=0.025, ball_mass=0.05, ball_friction=1.0, ball_xy=(BALL_X, 0.0),
          kp=0.6, torque=0.06, offscreen=(1280, 720), palm_up=False, finger_abd=False,
          shape="sphere"):
    """Return the MJCF text for the hand, the stand and a ball.

    finger_abd: add a sideways joint at each finger's knuckle (20 joints in all).
    palm_up: turn the hand over (palm facing up) with the ball resting in the
    palm, for in-hand manipulation.
    """
    r = ball_radius
    vol = 4 / 3 * 3.14159265 * r**3
    density = ball_mass / vol
    bx, by = ball_xy
    bz = ball_rest_z(r)
    if palm_up:
        bx, by, bz = -0.034, 0.0, 0.0115 + r + 0.001
    fingers = "".join(_finger(*f, abd=finger_abd) for f in FINGERS)
    motors = "\n".join(
        f'    <position name="{n}" joint="{n}" kp="{kp}" kv="{kp * 0.03:.4f}" '
        f'forcerange="-{torque} {torque}" ctrlrange="{math.radians(lo):.4f} {math.radians(hi):.4f}"/>'
        for n, (lo, hi) in [(f"{f[0]}_{j}", FINGER_RANGES[j]) for f in FINGERS for j in finger_joints(finger_abd)]
        + list(THUMB_RANGES.items())
    )
    ow, oh = offscreen
    return f"""<!-- Generated by build_hand.py: a hand with a motor on every joint. -->
<mujoco model="direct_hand">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10" noslip_iterations="0"/>

  <visual>
    <global offwidth="{ow}" offheight="{oh}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.25 0.25 0.27" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <map znear="0.01"/>
  </visual>

  <default>
    <joint type="hinge" axis="0 1 0" damping="0.01" armature="0.0002"/>
    <!-- Hand geoms: contype 2 / conaffinity 1, so the hand touches the ball and
         the table but never itself (keeps the fingers from jamming each other). -->
    <geom type="capsule" density="1100" friction="1.2 0.01 0.001" material="skin"
          contype="2" conaffinity="1" condim="4" solref="0.004 1"/>
    <site size="0.002" rgba="0 0 0 0"/>
    <default class="nail">
      <geom type="ellipsoid" contype="0" conaffinity="0" density="0" group="1" material="nail"/>
    </default>
    <default class="look">
      <geom contype="0" conaffinity="0" density="0" group="1"/>
    </default>
  </default>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.33 0.38" rgb2="0.06 0.07 0.09" width="512" height="512"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.20 0.21 0.24" rgb2="0.16 0.17 0.19" width="512" height="512"/>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.55 0.42 0.30" rgb2="0.45 0.33 0.22" mark="random" random="0.08" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="12 12" reflectance="0.15"/>
    <material name="table" texture="wood" texrepeat="3 3" rgba="0.80 0.68 0.55 1" specular="0.2"/>
    <material name="skin" rgba="0.87 0.67 0.55 1" specular="0.12" shininess="0.25"/>
    <material name="nail" rgba="0.96 0.84 0.80 1" specular="0.6" shininess="0.8"/>
    <material name="sleeve" rgba="0.16 0.20 0.28 1" specular="0.1" shininess="0.1"/>
    <material name="ball" rgba="0.96 0.45 0.12 1" specular="0.5" shininess="0.7"/>
    <material name="stand" texture="wood" rgba="0.62 0.50 0.38 1" specular="0.2"/>
  </asset>

  <worldbody>
    <light name="key" pos="0.3 -0.4 0.5" dir="-0.45 0.6 -0.65" diffuse="0.8 0.8 0.78" specular="0.3 0.3 0.3" castshadow="true"/>
    <light name="fill" pos="-0.3 -0.2 0.3" dir="0.6 0.4 -0.5" diffuse="0.32 0.34 0.40" castshadow="false"/>
    <geom name="floor" type="plane" size="1 1 0.01" pos="0 0 -0.45" material="floor" contype="1" conaffinity="3"/>
    <geom name="table" type="box" size="0.2 0.2 0.01" pos="-0.03 0 {TABLE_Z - 0.01}" material="table" contype="1" conaffinity="3"/>
    <geom name="stand" type="cylinder" size="{STAND_R} {STAND_H / 2}" pos="{bx} {by} {TABLE_Z + STAND_H / 2}" material="stand" contype="1" conaffinity="3"/>

    <body name="focus" pos="-0.03 0 -0.07"/>
    <camera name="three_quarter" mode="targetbody" target="focus" pos="0.20 -0.26 0.04" fovy="40"/>
    <body name="inhand_focus" pos="-0.02 0 0.03"/>
    <camera name="inhand" mode="targetbody" target="inhand_focus" pos="0.13 -0.20 0.15" fovy="40"/>
    <camera name="side" mode="targetbody" target="focus" pos="-0.03 -0.30 -0.06" fovy="40"/>
    <body name="eye_target" pos="-0.03 0 -0.11"/>
    <!-- The robot's own camera: fixed, in front of the work area, a little above the table -->
    <camera name="eye" mode="targetbody" target="eye_target" pos="0.06 -0.20 -0.07" fovy="60"/>

    {'<body name="flip" euler="180 0 0">' if palm_up else ''}
    <body name="hand_x">
      <joint name="hand_x" type="slide" axis="1 0 0" range="-0.04 0.04" damping="40"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body name="hand_y">
        <joint name="hand_y" type="slide" axis="0 1 0" range="-0.04 0.04" damping="40"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body name="hand">
          <joint name="lift" type="slide" axis="0 0 1" range="-0.08 0.10" damping="40"/>
          <!-- Palm: a rounded slab you can touch -->
          <geom name="palm" type="box" size="0.034 0.036 0.011" pos="-0.034 0 0.002" group="3"/>
          <geom class="look" type="ellipsoid" size="0.040 0.040 0.0135" pos="-0.034 0 0.002" material="skin"/>
          <geom name="thenar" type="ellipsoid" size="0.024 0.016 0.012" pos="-0.052 -0.026 -0.006"/>
          <geom class="look" type="capsule" fromto="0 -0.0285 0 0 0.0285 0" size="0.0105" material="skin"/>
          <geom class="look" type="capsule" fromto="-0.075 0 0.003 -0.095 0 0.003" size="0.024" material="skin"/>
          <geom class="look" type="capsule" fromto="-0.105 0 0.003 -0.19 0 0.003" size="0.029" material="sleeve"/>
{fingers}
{_thumb()}
        </body>
      </body>
    </body>
    {'</body>' if palm_up else ''}

    <body name="ball" pos="{bx} {by} {bz:.5f}">
      <freejoint name="ball"/>
{_object(shape, r, density, ball_friction)}
    </body>
  </worldbody>

  <actuator>
{motors}
    <position name="hand_x" joint="hand_x" kp="3000" ctrlrange="-0.04 0.04"/>
    <position name="hand_y" joint="hand_y" kp="3000" ctrlrange="-0.04 0.04"/>
    <position name="lift" joint="lift" kp="3000" ctrlrange="-0.08 0.10"/>
  </actuator>
</mujoco>
"""


if __name__ == "__main__":
    (HERE / "hand.xml").write_text(build())
    print("wrote", HERE / "hand.xml")
