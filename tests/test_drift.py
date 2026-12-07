import unittest

import numpy as np

from evaluator.drift import drift

PLAIN = {"drift": {"alpha": 0.01, "min_change": 0.01, "window": {"day": 91}}}
SEASONAL = {"drift": {"against_last_year": True, "alpha": 0.01, "min_change": 0.01, "window": {"day": 91}}}


def noisy(n, seed=1):
    return 100 * np.exp(np.random.default_rng(seed).normal(0, 0.02, n))


class Drift(unittest.TestCase):
    def test_a_steady_slide_the_wrong_way_is_flagged(self):
        values = noisy(200)
        values[110:] *= 0.995 ** np.arange(1, 91)
        flags = drift(values, "up", "day", PLAIN)
        self.assertIsNotNone(flags[-1])
        self.assertLess(flags[-1], -0.2)

    def test_a_slide_the_right_way_is_not_flagged(self):
        values = noisy(200)
        values[110:] *= 0.995 ** np.arange(1, 91)
        self.assertIsNone(drift(values, "down", "day", PLAIN)[-1])

    def test_quiet_noise_and_tiny_drifts_are_not_flagged(self):
        quiet = noisy(200)
        tiny = noisy(200, seed=2) * (1 - 0.00005 * np.arange(200))
        self.assertTrue(all(f is None for f in drift(quiet, "up", "day", PLAIN)))
        self.assertIsNone(drift(tiny, "up", "day", PLAIN)[-1])

    def test_no_direction_means_no_drift(self):
        values = noisy(200) * 0.99 ** np.arange(200)
        self.assertTrue(all(f is None for f in drift(values, "none", "day", PLAIN)))

    def test_a_yearly_season_is_not_drift_when_compared_with_last_year(self):
        days = np.arange(900)
        values = noisy(900) * (1 + 0.1 * np.cos(2 * np.pi * days / 364))
        plain, seasonal = drift(values, "up", "day", PLAIN), drift(values, "up", "day", SEASONAL)
        self.assertGreater(sum(f is not None for f in plain[400:]), 50)
        self.assertEqual(sum(f is not None for f in seasonal[400:]), 0)

    def test_a_slide_still_shows_against_last_year(self):
        days = np.arange(900)
        values = noisy(900) * (1 + 0.1 * np.cos(2 * np.pi * days / 364))
        values[800:] *= 0.995 ** np.arange(1, 101)
        self.assertIsNotNone(drift(values, "up", "day", SEASONAL)[-1])


if __name__ == "__main__":
    unittest.main()
