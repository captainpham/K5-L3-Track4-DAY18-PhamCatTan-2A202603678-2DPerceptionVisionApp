import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from squat_counter import SquatCounter, joint_angle, knee_angle  # noqa: E402


def squat_wave(reps, frames_per_rep=40, top=170.0, bottom=80.0):
    """Knee angle for `reps` clean squats: top -> bottom -> top (cosine)."""
    t = np.linspace(0, 2 * np.pi, frames_per_rep, endpoint=False)
    one = bottom + (top - bottom) * (np.cos(t) + 1) / 2
    return list(np.tile(one, reps)) + [top] * 10


def run(angles, **kw):
    c = SquatCounter(**kw)
    for i, a in enumerate(angles):
        c.update(i, a)
    return c


class AngleTests(unittest.TestCase):
    def test_straight_and_right_angles(self):
        self.assertAlmostEqual(joint_angle((0, 0), (0, 1), (0, 2)), 180.0, places=4)
        self.assertAlmostEqual(joint_angle((0, 0), (0, 1), (1, 1)), 90.0, places=4)

    def test_knee_angle_uses_confident_side_only(self):
        k = np.zeros((17, 3))
        k[11], k[13], k[15] = (0, 0, 0.9), (0, 1, 0.9), (1, 1, 0.9)   # left: 90 deg, confident
        k[12], k[14], k[16] = (5, 0, 0.9), (5, 1, 0.1), (5, 2, 0.9)   # right: knee not confident
        ang, side = knee_angle(k)
        self.assertEqual(side, "L")
        self.assertAlmostEqual(ang, 90.0, places=4)

    def test_no_confident_leg_gives_none(self):
        self.assertEqual(knee_angle(np.zeros((17, 3)))[0], None)


class CounterTests(unittest.TestCase):
    def test_counts_clean_reps(self):
        c = run(squat_wave(5))
        self.assertEqual(c.count, 5)
        self.assertTrue(all(r.min_angle < 100 for r in c.reps))

    def test_shallow_squats_are_not_counted(self):
        self.assertEqual(run(squat_wave(4, bottom=115.0)).count, 0)

    def test_noise_and_single_frame_spikes_do_not_add_reps(self):
        rng = np.random.default_rng(0)
        a = np.array(squat_wave(6)) + rng.normal(0, 4, len(squat_wave(6)))
        a[[15, 95, 170]] = 60.0  # isolated bad frames while standing / moving
        self.assertEqual(run(list(a)).count, 6)

    def test_missing_frames_keep_state(self):
        a = squat_wave(3)
        a = [None if i % 7 == 0 else v for i, v in enumerate(a)]
        self.assertEqual(run(a).count, 3)

    def test_hovering_between_thresholds_never_counts(self):
        self.assertEqual(run([130.0 + 20 * np.sin(i / 3) for i in range(300)]).count, 0)


if __name__ == "__main__":
    unittest.main()
