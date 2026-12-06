import importlib
import unittest
from pathlib import Path

import numpy as np

NAMES = sorted(p.name for p in (Path(__file__).parent.parent / "datasets").iterdir() if (p / "__init__.py").exists())
LOADED = {}


def setUpModule():
    for name in NAMES:
        LOADED[name] = importlib.import_module(f"datasets.{name}").load()


class EveryDataset(unittest.TestCase):
    def test_the_tree_adds_up(self):
        for name, data in LOADED.items():
            self.assertEqual(data["identity_errors"], [], name)

    def test_every_metric_belongs_to_a_listed_group(self):
        for name, data in LOADED.items():
            groups = {g["id"] for g in data["groups"]}
            self.assertEqual({m["tree"] for m in data["metrics"]} - groups, set(), name)

    def test_the_funnel_and_dimensions_point_at_real_things(self):
        for name, data in LOADED.items():
            ids = {m["id"] for m in data["metrics"]}
            self.assertEqual({step[0] for step in data["settings"].get("funnel", [])} - ids, set(), name)
            prefixes = {s.split(":")[0] for s in data["segments"] if ":" in s}
            self.assertEqual(set(data["settings"].get("dimensions", {})) - prefixes, set(), name)

    def test_the_answer_key_names_real_metrics(self):
        for name, data in LOADED.items():
            ids = {m["id"] for m in data["metrics"]}
            named = set(data["labels"]["metric"]) - {"*"}
            self.assertEqual(named - ids, set(), name)

    def test_the_missing_day_has_no_daily_row(self):
        for name, data in LOADED.items():
            gone = {str(np.datetime64(data["dates"][i], "D")) for i in data["missing"]}
            self.assertFalse(gone & set(data["tables"]["day"]["period"]), name)


class App(unittest.TestCase):
    def test_the_price_increase_moves_revenue_per_subscriber(self):
        month = LOADED["app"]["tables"]["month"]
        arpu = month[(month["metric_id"] == "arpu") & (month["segment"] == "all")].set_index("period")["value"]
        self.assertAlmostEqual(arpu["2025-10-01"] / arpu["2025-07-01"], 1.15, delta=0.02)

    def test_net_new_can_go_negative(self):
        day = LOADED["app"]["tables"]["day"]
        self.assertLess(day.loc[day["metric_id"] == "net_new_subscribers", "value"].min(), 0)


if __name__ == "__main__":
    unittest.main()
