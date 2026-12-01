import struct
import unittest

from metalrobo.replay import _reward_rounding_count


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


class PandaRewardRoundingTest(unittest.TestCase):
    def test_rounding_observed_in_cross_gpu_replay(self):
        channels = ["reward", "grasp_reward", "placement_reward", "physics_error"]
        m6 = words(0x3D96D332, 0x3C9009E2, 0x007022D2, 0)
        m4 = words(0x3D96D333, 0x3C9009E4, 0, 0)
        self.assertEqual(_reward_rounding_count(m6, m4, channels), 3)
        self.assertEqual(_reward_rounding_count(m4, m6, channels), 3)
        self.assertEqual(_reward_rounding_count(m6, m6, channels), 0)

    def test_rejects_larger_error_and_nonfinite_or_malformed_values(self):
        channel = ["reward"]
        for original, actual in (
            (0x3D96D332, 0x3D96D335),  # three ULPs
            (0x00800000, 0),           # smallest normal is not a subnormal
            (0x00000001, 0x80000001),  # changed sign without a flush
            (0x7F800000, 0x7F800001),  # infinity and NaN
        ):
            with self.subTest(original=original, actual=actual):
                self.assertIsNone(_reward_rounding_count(words(original), words(actual), channel))
        self.assertIsNone(_reward_rounding_count(words(1), b"\0", channel))

    def test_requires_exact_event_flags(self):
        channels = ["done", "timeout", "physics_error"]
        for index in range(len(channels)):
            changed = [0] * len(channels)
            changed[index] = 1
            self.assertIsNone(_reward_rounding_count(words(0, 0, 0), words(*changed), channels))


if __name__ == "__main__":
    unittest.main()
