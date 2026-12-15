"""Classical controllers for the tendon-driven finger.

Two motors can only pull, so every command is split between an antagonistic
pair: the flexor curls, the extensor straightens. A small baseline tension on
both ("co-contraction") keeps the tendons taut and stiffens the finger, just
as people tense both sides of a joint for precise movements.
"""

from dataclasses import dataclass, field

import numpy as np

MAX_TENSION = 20.0  # N, matches ctrlrange in finger.xml
JOINT_LIMITS_DEG = np.array([90.0, 100.0, 80.0])  # mcp, pip, dip
FULL_CURL = np.radians(JOINT_LIMITS_DEG.sum())  # 270 degrees in total


def split_antagonistic(u: float, cocontraction: float) -> tuple[float, float]:
    """Turn a signed command (N) into (flexor, extensor) pulling tensions."""
    flexor = cocontraction + max(u, 0.0)
    extensor = cocontraction + max(-u, 0.0)
    return (float(np.clip(flexor, 0, MAX_TENSION)),
            float(np.clip(extensor, 0, MAX_TENSION)))


@dataclass
class CurlController:
    """PID control of the finger's total curl (sum of the three joint angles).

    With two tendons and three joints the finger is under-actuated: we can
    choose how much it curls overall, but not each joint separately. The
    tendon routing (pulley sizes) and contact decide how the curl is shared.
    """

    kp: float = 6.0          # N per rad of curl error
    ki: float = 8.0          # N per rad*s
    kd: float = 0.25         # N per rad/s
    cocontraction: float = 0.3
    integral_limit: float = 1.5
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, qpos, qvel, curl_target: float, dt: float):
        """curl_target: 0 = straight, 1 = fully curled."""
        target = np.clip(curl_target, 0, 1) * FULL_CURL
        error = target - float(np.sum(qpos))
        self._integral = float(np.clip(self._integral + error * dt,
                                       -self.integral_limit, self.integral_limit))
        u = self.kp * error + self.ki * self._integral - self.kd * float(np.sum(qvel))
        return split_antagonistic(u, self.cocontraction)


@dataclass
class ForceController:
    """PI control of fingertip contact force, measured by the touch sensor.

    Used once the finger is touching an object: instead of asking for a
    position, we ask for a squeeze force, which is how a grasp is held
    without crushing or dropping the object.
    """

    kp: float = 1.0          # N of tension per N of force error
    ki: float = 12.0
    cocontraction: float = 0.3
    feedforward: float = 0.5  # N of flexor tension to close onto the object
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, touch_force: float, force_target: float, dt: float):
        error = force_target - touch_force
        self._integral = float(np.clip(self._integral + error * dt, -2.0, 6.0))
        u = self.feedforward + self.kp * error + self.ki * self._integral
        return split_antagonistic(u, self.cocontraction)
