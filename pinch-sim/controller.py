"""Classical controllers for tendon-driven digits (a finger or a thumb).

Each digit has two motors that can only pull: a flexor curls it, an extensor
straightens it. Every command is split between that antagonistic pair, with
a small baseline tension on both ("co-contraction") to keep the tendons taut.
These are the Milestone 1 controllers, generalised to any number of joints.
"""

from dataclasses import dataclass, field

import numpy as np

MAX_TENSION = 20.0  # N, matches ctrlrange in hand.xml


def split_antagonistic(u: float, cocontraction: float) -> tuple[float, float]:
    """Turn a signed command (N) into (flexor, extensor) pulling tensions."""
    flexor = cocontraction + max(u, 0.0)
    extensor = cocontraction + max(-u, 0.0)
    return (float(np.clip(flexor, 0, MAX_TENSION)),
            float(np.clip(extensor, 0, MAX_TENSION)))


@dataclass
class CurlController:
    """PID control of a digit's total curl (sum of its joint angles)."""

    full_curl: float           # rad: sum of the digit's joint limits
    kp: float = 6.0
    ki: float = 8.0
    kd: float = 0.25
    cocontraction: float = 0.3
    integral_limit: float = 1.5
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, qpos, qvel, curl_target: float, dt: float):
        """curl_target: 0 = straight, 1 = fully curled."""
        error = np.clip(curl_target, 0, 1) * self.full_curl - float(np.sum(qpos))
        self._integral = float(np.clip(self._integral + error * dt,
                                       -self.integral_limit, self.integral_limit))
        u = self.kp * error + self.ki * self._integral - self.kd * float(np.sum(qvel))
        return split_antagonistic(u, self.cocontraction)


@dataclass
class ForceController:
    """PI control of the contact force a digit presses on an object with."""

    kp: float = 1.0
    ki: float = 12.0
    cocontraction: float = 0.3
    feedforward: float = 0.5
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, contact_force: float, force_target: float, dt: float):
        error = force_target - contact_force
        self._integral = float(np.clip(self._integral + error * dt, -2.0, 8.0))
        u = self.feedforward + self.kp * error + self.ki * self._integral
        return split_antagonistic(u, self.cocontraction)
