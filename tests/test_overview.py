import unittest

from evaluator.overview import allowance, build, state


class Overview(unittest.TestCase):
    def test_chance_allowance_grows_with_the_number_of_cards(self):
        self.assertEqual([allowance(n) for n in (0, 10, 40, 200)], [0, 1, 3, 8])

    def test_states(self):
        self.assertEqual(state({}, 0), "No data")
        self.assertEqual(state({"Steady": 5}, 0), "Healthy")
        self.assertEqual(state({"No data": 5}, 0), "No data")
        self.assertEqual(state({"On track": 40}, 40), "Healthy")
        self.assertEqual(state({"On track": 36, "Approaching suboptimal": 3, "Needs attention": 0}, 39), "Healthy")
        self.assertEqual(state({"On track": 38, "Needs attention": 1}, 39), "Healthy")
        self.assertEqual(state({"On track": 35, "Approaching suboptimal": 4}, 39), "Suboptimal")
        self.assertEqual(state({"On track": 33, "Approaching suboptimal": 3, "Needs attention": 3}, 39), "Needs attention")
        self.assertEqual(state({"On track": 35, "Approaching optimal": 4}, 39), "Optimal")
        self.assertEqual(state({"On track": 33, "Approaching optimal": 3, "Exceeding": 3}, 39), "Exceeding")
        self.assertEqual(state({"On track": 31, "Approaching optimal": 4, "Needs attention": 4}, 39), "Mixed")

    def test_build_counts_each_period(self):
        statuses = ["No data", "Steady", "Changed", "On track", "Needs attention", "Approaching suboptimal", "Approaching optimal", "Exceeding"]
        statuses += ["High"]
        good = ["up"] * 6 + ["none"]
        tree = ["revenue"] * 6 + ["instrument"]
        got = build([[3, 3, 3, 3, 3, 3, 8], [4, 4, 5, 5, 3, 3, 2]], statuses, good, tree)
        self.assertEqual(got["counts"][0][3], 6)
        self.assertEqual(got["counts"][0][8], 1)
        self.assertEqual(got["state"], [3, 1])
        self.assertEqual(got["instrument_off"], [0, 1])


if __name__ == "__main__":
    unittest.main()
