import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import datasets.store as store
from datasets.store.generate import Config
from evaluator import metrics
from evaluator.score import score, settings_from

DATA = None
FUNNEL = ["visitors", "viewers", "carters", "checkouts", "shippers", "payers", "buyers"]
RATE_IDS = ["product_view_rate", "add_to_cart_rate", "checkout_start_rate", "shipping_rate", "payment_rate", "purchase_rate"]


def setUpModule():
    global DATA
    DATA = store.load()


def wide(grain, segment="all", column="value"):
    table = DATA["tables"][grain]
    return table[table["segment"] == segment].pivot(index="period", columns="metric_id", values=column)


def digest(tables):
    blob = "".join(pd.util.hash_pandas_object(tables[g], index=False).values.tobytes().hex() for g in ("day", "week", "month"))
    return hashlib.sha256(blob.encode()).hexdigest()


class Complete(unittest.TestCase):
    def test_every_day_is_present_except_the_planted_gap(self):
        have = set(DATA["tables"]["day"]["period"])
        want = {str(d)[:10] for i, d in enumerate(DATA["dates"]) if i not in DATA["missing"]}
        self.assertEqual(have, want)

    def test_every_metric_has_a_row_every_day(self):
        counts = wide("day").notna().sum()
        days = len(DATA["dates"]) - len(DATA["missing"])
        late = {"refund_rate"}
        self.assertEqual({m for m in counts.index if counts[m] < days} - late, set())
        self.assertGreaterEqual(counts["refund_rate"], days - 31)

    def test_a_small_gap_is_filled_and_marked(self):
        for grain, period in (("week", "2026-02-16"), ("month", "2026-02-01")):
            table = DATA["tables"][grain]
            rows = table[table["period"] == period]
            self.assertTrue(rows["complete"].all(), grain)
            self.assertTrue((rows["filled"] == 1).all(), grain)
            self.assertEqual(table.loc[table["period"] != period, "filled"].max(), 0, grain)

    def test_filling_scales_totals_and_leaves_rates_alone(self):
        month = wide("month")
        days, present = 28, 27
        rate = wide("month", column="numerator").loc["2026-02-01", "conversion_rate"] / wide("month", column="denominator").loc["2026-02-01", "conversion_rate"]
        self.assertAlmostEqual(month.loc["2026-02-01", "conversion_rate"], rate)
        f = {"x": np.array([[2.0]]), "y": np.array([[1.0]])}
        filled, gap = metrics.fill(f, pd.DataFrame(dict(days=[days], present=[present])), 3)
        self.assertEqual(list(gap), [1])
        self.assertAlmostEqual(filled["x"][0, 0], 2.0 * days / present)
        self.assertAlmostEqual(filled["x"][0, 0] / filled["y"][0, 0], 2.0)

    def test_a_gap_past_the_limit_stays_incomplete(self):
        f = {"x": np.array([[2.0], [2.0]])}
        filled, gap = metrics.fill(f, pd.DataFrame(dict(days=[31, 31], present=[27, 31])), 3)
        self.assertEqual(list(gap), [0, 0])
        self.assertEqual(filled["x"][0, 0], 2.0)


class Unique(unittest.TestCase):
    def test_ids_never_repeat(self):
        raw = DATA["raw"]
        for table, key in (("orders", "order_id"), ("events_last_days", "event_id"), ("refunds", "refund_id"),
                           ("sessions_last_days", "session_id"), ("products", "product_id")):
            self.assertTrue(raw[table][key].is_unique, table)

    def test_one_row_per_metric_period_segment(self):
        for table in DATA["tables"].values():
            self.assertFalse(table.duplicated(["period", "metric_id", "segment"]).any())


class Valid(unittest.TestCase):
    def test_rates_sit_between_zero_and_one(self):
        rates = [m["id"] for m in DATA["metrics"] if m["unit"] == "rate"]
        for table in DATA["tables"].values():
            values = table.loc[table["metric_id"].isin(rates), "value"].dropna()
            self.assertTrue(((values >= 0) & (values <= 1)).all())

    def test_money_and_counts_are_never_negative(self):
        ids = [m["id"] for m in DATA["metrics"] if m["unit"] in ("money", "count") and m["id"] not in ("net_revenue", "orders_minus_purchase_events")]
        for table in DATA["tables"].values():
            self.assertTrue((table.loc[table["metric_id"].isin(ids), "value"].dropna() >= 0).all())
        orders = DATA["raw"]["orders"]
        self.assertTrue((orders[["gross", "discount", "net"]] >= 0).all().all())
        self.assertTrue((orders["discount"] <= orders["gross"]).all())


class Consistent(unittest.TestCase):
    def test_tree_identities_hold(self):
        self.assertEqual(DATA["identity_errors"], [])

    def test_each_funnel_step_is_no_bigger_than_the_one_before(self):
        for grain in DATA["tables"]:
            for rate in RATE_IDS:
                table = DATA["tables"][grain]
                rows = table[table["metric_id"] == rate]
                self.assertTrue((rows["numerator"] <= rows["denominator"]).all(), (grain, rate))

    def test_orders_table_agrees_with_purchase_events(self):
        self.assertTrue((wide("day")["orders_minus_purchase_events"] == 0).all())
        events, orders = DATA["raw"]["events_last_days"], DATA["raw"]["orders"]
        cutoff = pd.Timestamp(DATA["dates"][-1]) - pd.Timedelta(days=13)
        recent = orders[orders["order_ts"] >= cutoff]
        bought = events[events["event_name"] == "purchase"]
        self.assertEqual(sorted(bought["order_id"]), sorted(recent["order_id"]))
        both = bought.merge(recent, on="order_id")
        self.assertTrue((both["event_ts"] == both["order_ts"]).all())
        self.assertTrue((both["visitor_id_x"] == both["visitor_id_y"]).all())

    def test_order_items_add_up_to_their_orders(self):
        items, orders = DATA["raw"]["order_items"], DATA["raw"]["orders"].set_index("order_id")
        sums = (items["qty"] * items["unit_price"]).groupby(items["order_id"]).sum()
        self.assertTrue(np.allclose(sums, orders["gross"].loc[sums.index]))
        self.assertTrue((items["qty"].groupby(items["order_id"]).sum() == orders["units"].loc[sums.index]).all())

    def test_refunds_point_at_real_orders_and_come_later(self):
        refunds = DATA["raw"]["refunds"].merge(DATA["raw"]["orders"], on="order_id", how="left")
        self.assertFalse(refunds["order_ts"].isna().any())
        self.assertTrue((refunds["refund_date"] > refunds["order_ts"].dt.normalize()).all())


class Timely(unittest.TestCase):
    def test_the_latest_day_is_whole(self):
        table = DATA["tables"]["day"]
        last = str(DATA["dates"][-1])[:10]
        self.assertEqual(table["period"].max(), last)
        visitors = wide("day")["visitors"]
        self.assertGreater(visitors.iloc[-1], 0.7 * visitors.iloc[-29:-1].median())
        hours = DATA["raw"]["events_last_days"]
        self.assertEqual(hours.loc[hours["event_ts"].dt.strftime("%Y-%m-%d") == last, "event_ts"].dt.hour.nunique(), 24)


class Accurate(unittest.TestCase):
    def test_tables_match_the_generators_own_totals(self):
        day = wide("day").reindex([str(d)[:10] for d in DATA["dates"]]).fillna(0)
        truth = DATA["truth"]
        self.assertTrue((day["visitors"].values == truth["visitors"]).all())
        self.assertTrue((day["orders"].values == truth["orders"]).all())
        self.assertTrue(np.allclose(day["gross_revenue"].values, truth["gross"]))

    def test_weeks_and_months_count_each_visitor_once(self):
        day, week, month = wide("day")["visitors"], wide("week")["visitors"], wide("month")["visitors"]
        first = week.index[10]
        days = pd.date_range(first, periods=7).strftime("%Y-%m-%d")
        self.assertLess(week[first], day[days].sum())
        self.assertGreater(week[first], day[days].max())
        self.assertLess(month.iloc[5], day[day.index.str.startswith(month.index[5][:7])].sum())


class Planted(unittest.TestCase):
    def test_each_planted_change_moved_its_metric(self):
        day = wide("day")

        def around(metric, date, segment="all", width=28):
            series = wide("day", segment)[metric] if segment != "all" else day[metric]
            before = series[series.index < date].iloc[-width:]
            return series[date], before.median()

        value, usual = around("visitors", "2025-03-11")
        self.assertGreater(value, 2 * usual)
        value, usual = around("product_view_rate", "2025-08-19")
        self.assertLess(value, 0.8 * usual)
        value, usual = around("orders_per_buyer", "2026-01-21")
        self.assertGreater(value, 1.3 * usual)
        self.assertGreater(day.loc["2026-01-21", "purchases_missing_a_step"], 0)
        value, usual = around("purchase_rate", "2026-03-11", "device:mobile")
        self.assertLess(value, 0.6 * usual)
        value, usual = around("visitors", "2026-04-22", "channel:paid_search")
        self.assertEqual(value, 0)
        value, usual = around("average_order_value", "2026-07-14")
        self.assertGreater(value, 1.2 * usual)
        self.assertLess(abs(day.loc["2026-07-14", "median_order_value"] / around("median_order_value", "2026-07-14")[1] - 1), 0.15)
        self.assertGreater(day.loc["2026-06-10":"2026-06-30", "refund_rate"].max(), 1.5 * day.loc["2026-03-01":"2026-04-30", "refund_rate"].median())
        self.assertLess(day.loc["2026-09-24":"2026-09-30", "add_to_cart_rate"].mean(), 0.92 * day.loc["2026-08-01":"2026-08-31", "add_to_cart_rate"].mean())
        self.assertGreater(day.loc["2025-09-02":"2025-09-30", "average_item_price"].mean(), 1.05 * day.loc["2025-08-01":"2025-08-31", "average_item_price"].mean())

    def test_labels_are_inside_the_data(self):
        labels = DATA["labels"]
        first, last = str(DATA["dates"][0])[:10], str(DATA["dates"][-1])[:10]
        self.assertTrue(((labels["start"] >= first) & (labels["end"] <= last) & (labels["start"] <= labels["end"])).all())


class Repeatable(unittest.TestCase):
    def test_same_seed_same_numbers(self):
        short = dict(start="2026-01-01", end="2026-04-30", burn_in=30)
        first = digest(store.load(Config(**short))["tables"])
        self.assertEqual(first, digest(store.load(Config(**short))["tables"]))
        self.assertNotEqual(first, digest(store.load(Config(seed=8, **short))["tables"]))


class Definitions(unittest.TestCase):
    def test_metric_definitions_point_at_real_metrics(self):
        defs = DATA["metrics"]
        ids = [m["id"] for m in defs]
        self.assertEqual(len(ids), len(set(ids)))
        for m in defs:
            self.assertIn(m["ideal_direction"], ("up", "down", "none"))
            for other in [m.get("parent")] + m.get("children", []):
                self.assertTrue(other is None or other in ids, (m["id"], other))

    def test_a_zero_count_with_an_undefined_average_still_adds_up(self):
        defs = [dict(id="gross", op="*", children=["orders", "aov"]), dict(id="orders"), dict(id="aov")]
        periods = pd.DataFrame(dict(present=[1, 1]))
        nan = np.nan
        fine = dict(gross=(None, None, np.array([[0.0], [10.0]])), orders=(None, None, np.array([[0.0], [2.0]])), aov=(None, None, np.array([[nan], [5.0]])))
        broken = dict(gross=(None, None, np.array([[3.0]])), orders=(None, None, np.array([[0.0]])), aov=(None, None, np.array([[nan]])))
        zeroed = dict(gross=(None, None, np.array([[0.0]])), orders=(None, None, np.array([[2.0]])), aov=(None, None, np.array([[nan]])))
        self.assertEqual(metrics.identity_errors(defs, fine, periods, ["all"]), [])
        self.assertEqual(metrics.identity_errors(defs, broken, periods.iloc[:1], ["all"]), [("gross", "missing")])
        self.assertEqual(metrics.identity_errors(defs, zeroed, periods.iloc[:1], ["all"]), [("gross", "missing")])

    def test_every_metric_belongs_to_a_listed_group(self):
        groups = [g["id"] for g in DATA["groups"]]
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual({m["tree"] for m in DATA["metrics"]} - set(groups), set())


class Scored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = settings_from(yaml.safe_load((Path(store.__file__).parent / "settings.yml").read_text()))
        scored = score(DATA["tables"]["day"], DATA["metrics"], "day", DATA["known_events"], settings)
        cls.cards = scored.set_index(["period", "metric_id", "segment"])
        cls.scored = scored

    def card(self, period, metric, segment="all"):
        return self.cards.loc[(period, metric, segment)]

    def test_abrupt_planted_changes_are_flagged_on_day_one(self):
        self.assertEqual(self.card("2025-03-11", "visitors").status, "Exceeding")
        self.assertEqual(self.card("2025-08-19", "product_view_rate").status, "Needs attention")
        self.assertEqual(self.card("2026-01-21", "add_to_cart_rate").status, "Needs attention")
        self.assertEqual(self.card("2026-01-21", "purchases_missing_a_step").status, "Changed")
        self.assertEqual(self.card("2026-03-10", "purchase_rate", "device:mobile").status, "Needs attention")
        self.assertEqual(self.card("2026-04-22", "visitors", "channel:paid_search").status, "Needs attention")
        self.assertEqual(self.card("2026-07-14", "average_order_value").status, "Exceeding")
        self.assertEqual(self.card("2026-07-14", "median_order_value").status, "On track")

    def test_the_missing_day_is_no_data(self):
        self.assertTrue((self.scored.loc[self.scored["period"] == "2026-02-17", "status"] == "No data").all())

    def test_known_events_are_named_on_the_card(self):
        self.assertEqual(self.card("2025-11-28", "orders").event, "Black Friday week")

    def test_every_card_has_a_status(self):
        self.assertFalse(self.scored["status"].isna().any())
        last = self.scored[self.scored["period"] == self.scored["period"].max()]
        self.assertEqual(len(last), len(self.cards.index.droplevel(0).unique()))


if __name__ == "__main__":
    unittest.main()
