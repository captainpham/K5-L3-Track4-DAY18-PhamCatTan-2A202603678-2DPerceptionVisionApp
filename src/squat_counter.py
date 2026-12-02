"""Squat repetition counting from COCO-17 keypoints (pure logic, no model / IO).

A rep is one full cycle UP -> DOWN -> UP of the knee angle (hip-knee-ankle):

* the angle is taken from the side whose hip/knee/ankle keypoints are confident
  (mean of both sides if both are), then median-smoothed over a short window;
* hysteresis: DOWN only below ``down_deg``, UP only above ``up_deg`` - angles in
  between never change state, so noise around one threshold cannot count;
* debounce: a state change needs ``confirm_frames`` consecutive frames on the
  new side, so a single bad frame (missed or flipped keypoint) cannot count.

A rep is counted on the DOWN -> UP transition.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# COCO-17 indices
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16


def joint_angle(a, b, c) -> float:
    """Angle ABC in degrees (at vertex b)."""
    v1 = np.asarray(a, float) - np.asarray(b, float)
    v2 = np.asarray(c, float) - np.asarray(b, float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def knee_angle(kpts: np.ndarray, kpt_conf: float = 0.5) -> tuple[float | None, str]:
    """Knee angle from a (17, 3) [x, y, conf] array. Returns (angle or None, side used)."""
    sides = []
    for name, (h, k, a) in (("L", (L_HIP, L_KNEE, L_ANKLE)), ("R", (R_HIP, R_KNEE, R_ANKLE))):
        if min(kpts[h, 2], kpts[k, 2], kpts[a, 2]) >= kpt_conf:
            ang = joint_angle(kpts[h, :2], kpts[k, :2], kpts[a, :2])
            if not math.isnan(ang):
                sides.append((name, ang))
    if not sides:
        return None, "-"
    if len(sides) == 2:
        return (sides[0][1] + sides[1][1]) / 2, "LR"
    return sides[0][1], sides[0][0]


@dataclass
class Rep:
    start_frame: int
    bottom_frame: int
    end_frame: int
    min_angle: float


@dataclass
class SquatCounter:
    down_deg: float = 100.0
    up_deg: float = 160.0
    confirm_frames: int = 3
    smooth: int = 5
    state: str = "UP"
    count: int = 0
    reps: list[Rep] = field(default_factory=list)
    _buf: deque = field(default_factory=deque)
    _pending: int = 0
    _rep_start: int = 0
    _min_angle: float = 999.0
    _bottom: int = 0

    def update(self, frame_idx: int, angle: float | None) -> float | None:
        """Feed one frame's raw knee angle (None = person/keypoints missing). Returns smoothed angle."""
        if angle is None:
            self._pending = 0  # a missing frame breaks a confirmation streak, but keeps state
            return None
        self._buf.append(angle)
        while len(self._buf) > self.smooth:
            self._buf.popleft()
        a = float(np.median(self._buf))

        if self.state == "DOWN" and a < self._min_angle:
            self._min_angle, self._bottom = a, frame_idx
        target = "DOWN" if (self.state == "UP" and a < self.down_deg) else \
                 "UP" if (self.state == "DOWN" and a > self.up_deg) else None
        if target is None:
            self._pending = 0
            return a
        self._pending += 1
        if self._pending >= self.confirm_frames:
            self._pending = 0
            if target == "DOWN":
                self.state = "DOWN"
                self._rep_start = frame_idx - self.confirm_frames + 1
                self._min_angle, self._bottom = a, frame_idx
            else:
                self.state = "UP"
                self.count += 1
                self.reps.append(Rep(self._rep_start, self._bottom, frame_idx, round(self._min_angle, 1)))
        return a
