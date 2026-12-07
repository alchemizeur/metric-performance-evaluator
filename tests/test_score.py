import unittest

import numpy as np
import pandas as pd

from evaluator.score import Settings, band_width, score, status

FREQ = dict(day="D", week="7D", month="MS")


def table(series, grain="day", start="2024-01-01"):
    length = len(next(iter(series.values())))
    periods = pd.date_range(start, periods=length, freq=FREQ[grain]).strftime("%Y-%m-%d")
    frames = [pd.DataFrame(dict(period=periods, metric_id=name, segment="all", value=values, complete=True))
              for name, values in series.items()]
    return pd.concat(frames, ignore_index=True)


def defs(*names, unit="rate", ideal_direction="up", kind=None):
    return [dict(id=name, unit=unit, ideal_direction=ideal_direction, kind=kind) for name in names]


def one(series, grain="day", unit="rate", ideal_direction="up", known=None, **settings):
    scored = score(table({"m": series}, grain), defs("m", unit=unit, ideal_direction=ideal_direction), grain, known, Settings(**settings))
    return scored.set_index("period")


def noise(n, seed=1, mean=0.5, sd=0.02):
    return np.random.default_rng(seed).normal(mean, sd, n)


class Statuses(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual([status(z) for z in (-3.01, -3, -2.01, -2, 0, 2, 2.01, 3, 3.01)], [
            "Needs attention", "Approaching suboptimal", "Approaching suboptimal", "On track", "On track", "On track",
            "Approaching optimal", "Approaching optimal", "Exceeding"])

    def test_lower_is_better_swaps_sides(self):
        self.assertEqual(status(3.5, "down"), "Needs attention")
        self.assertEqual(status(-3.5, "down"), "Exceeding")
        self.assertEqual(status(-2.5, "down"), "Approaching optimal")

    def test_no_direction_has_no_good_or_bad(self):
        self.assertEqual([status(z, "none") for z in (-4, -2.5, 0, 2.5, 4)],
                         ["Unusually low", "Low", "On track", "High", "Unusually high"])

    def test_small_baselines_get_wider_bands(self):
        widths = [round(float(band_width(3, n - 1) * np.sqrt(1 + 1 / n)), 1) for n in (26, 12, 6)]
        self.assertEqual(widths, [3.4, 4.0, 5.9])


class Cards(unittest.TestCase):
    def test_a_missing_period_is_no_data(self):
        values = noise(120)
        values[-1] = np.nan
        self.assertEqual(one(values).iloc[-1]["status"], "No data")

    def test_an_incomplete_period_is_no_data_and_stays_out_of_baselines(self):
        frame = table({"m": noise(120)})
        whole = score(frame, defs("m"), "day").set_index("period")
        frame.loc[frame.index[-8], "complete"] = False
        scored = score(frame, defs("m"), "day").set_index("period")
        self.assertEqual(scored.iloc[-8]["status"], "No data")
        self.assertEqual(scored.iloc[-1]["points"], whole.iloc[-1]["points"] - 1)

    def test_short_history(self):
        scored = one(noise(120))
        self.assertEqual(scored.iloc[30]["status"], "Not enough history")
        self.assertNotEqual(scored.iloc[70]["status"], "Not enough history")

    def test_a_flat_baseline_is_steady_then_changed(self):
        values = np.full(120, 3.0)
        values[-1] = 4.0
        scored = one(values, unit="ratio")
        self.assertEqual(scored.iloc[-2]["status"], "Steady")
        self.assertEqual(scored.iloc[-1]["status"], "Changed")
        self.assertTrue(np.isnan(scored.iloc[-1]["z"]))

    def test_direction_reaches_the_card(self):
        values = noise(120)
        values[-1] = 0.2
        self.assertEqual(one(values, ideal_direction="up").iloc[-1]["status"], "Needs attention")
        self.assertEqual(one(values, ideal_direction="down").iloc[-1]["status"], "Exceeding")
        self.assertEqual(one(values, ideal_direction="none").iloc[-1]["status"], "Unusually low")

    def test_counts_use_a_log_scale_and_zero_is_far_outside(self):
        values = np.random.default_rng(2).poisson(800, 120).astype(float)
        values[-1] = 0
        last = one(values, unit="count").iloc[-1]
        self.assertLess(last["z"], -5)
        self.assertGreater(last["lo3"], 0)

    def test_bands_bracket_the_expected_value(self):
        last = one(noise(200), unit="money").iloc[-1]
        self.assertTrue(last["lo3"] < last["lo2"] < last["expected"] < last["hi2"] < last["hi3"])


class Rates(unittest.TestCase):
    def test_a_rate_near_100_percent_keeps_its_bands_inside_0_and_100(self):
        rng = np.random.default_rng(4)
        den = rng.poisson(6, 300).astype(float) + 1
        num = rng.binomial(den.astype(int), 0.95).astype(float)
        frame = table({"m": num / den})
        frame["numerator"], frame["denominator"] = num, den
        scored = score(frame, defs("m", unit="rate"), "day")
        bands = scored[["expected", "lo3", "lo2", "hi2", "hi3"]].dropna().to_numpy()
        self.assertTrue(len(bands) and ((bands >= 0) & (bands <= 1)).all())

    def test_a_rate_of_exactly_zero_or_one_still_gets_a_finite_score(self):
        values = np.r_[np.full(150, 0.5), [0.0, 1.0]]
        values[:150] += np.random.default_rng(5).normal(0, 0.03, 150)
        self.assertTrue(np.isfinite(one(values)["z"].iloc[-2:]).all())


class Stocks(unittest.TestCase):
    def series(self):
        rng = np.random.default_rng(3)
        change = np.r_[np.full(300, 40.0), np.zeros(120)] + rng.normal(0, 4, 420)
        return 20000 + np.cumsum(change)

    def scored(self, kind):
        return score(table({"m": self.series()}), defs("m", unit="count", kind=kind), "day").set_index("period")

    def test_a_stalled_total_flags_for_months_when_scored_as_a_level(self):
        z = self.scored(None)["z"].values
        self.assertGreater((np.abs(z[330:]) > 3).mean(), 0.9)

    def test_a_stalled_total_flags_the_stall_then_settles_when_scored_as_a_stock(self):
        scored = self.scored("stock")
        z = scored["z"].values
        self.assertTrue((np.abs(z[300:310]) > 3).any())
        self.assertLess((np.abs(z[360:]) > 3).mean(), 0.05)
        self.assertLess(abs(scored["expected"].values[-1] / scored["value"].values[-1] - 1), 0.01)


class History(unittest.TestCase):
    def test_a_period_is_scored_only_from_what_came_before(self):
        values = noise(300)
        full, short = one(values), one(values[:200])
        self.assertTrue(np.allclose(full["z"].values[:200], short["z"].values, equal_nan=True))

    def test_week_and_month_views(self):
        self.assertEqual(one(noise(60), grain="week", spike_rule=False).iloc[-1]["points"], 26)
        months = one(noise(30), grain="month", spike_rule=False)
        self.assertEqual(months.iloc[-1]["points"], 12)
        self.assertEqual(months.iloc[5]["status"], "Not enough history")


class Streaks(unittest.TestCase):
    def test_counts_periods_in_a_row_on_one_side(self):
        values = noise(200)
        values[-5] = 0.3
        values[-4:] = 0.6
        scored = one(values, spike_rule=False)
        self.assertLess(scored["streak"].iloc[-5], 0)
        self.assertEqual(list(scored["streak"].iloc[-4:]), [1, 2, 3, 4])

    def test_a_missing_period_does_not_break_the_streak(self):
        values = noise(200)
        values[-5] = 0.3
        values[-4:] = 0.6
        values[-2] = np.nan
        scored = one(values, spike_rule=False)
        self.assertEqual(list(scored["streak"].iloc[-4:]), [1, 2, 0, 3])


class Spikes(unittest.TestCase):
    def test_a_spike_is_left_out_of_later_baselines(self):
        values = noise(260)
        values[150] = 0.9
        day = 150 + 7 * 4
        on = one(values, center="mean", detrend=False).iloc[day]
        off = one(values, center="mean", detrend=False, spike_rule=False).iloc[day]
        self.assertEqual(on["left_out"], 1)
        self.assertEqual(off["left_out"], 0)
        self.assertGreater(off["hi3"] - off["lo3"], 2 * (on["hi3"] - on["lo3"]))

    def test_a_lasting_shift_becomes_a_new_level(self):
        values = noise(330)
        values[250:] += 0.2
        scored = one(values)
        start = scored.index[250]
        self.assertEqual(scored.iloc[250]["status"], "Exceeding")
        self.assertIsNone(scored.iloc[255]["new_level_since"])
        self.assertEqual(scored.iloc[257]["new_level_since"], start)
        self.assertLess(scored["z"].iloc[258:].abs().max(), 3.5)
        self.assertLess(abs(scored.iloc[-1]["expected"] - 0.7), 0.02)
        self.assertGreater(one(values, spike_rule=False)["z"].iloc[258:280].min(), 3)

    def test_a_spike_that_returns_is_not_a_new_level(self):
        values = noise(260)
        values[150:153] += 0.3
        self.assertTrue(one(values)["new_level_since"].isna().all())


class Events(unittest.TestCase):
    def test_known_events_stay_out_of_baselines_and_never_set_a_new_level(self):
        values = noise(260)
        values[150:158] += 0.3
        dates = pd.date_range("2024-01-01", periods=260).strftime("%Y-%m-%d")
        known = [dict(name="Sale", start=dates[150], end=dates[157])]
        scored = one(values, known=known)
        self.assertEqual(scored.iloc[152]["event"], "Sale")
        self.assertEqual(scored.iloc[152]["status"], "Exceeding")
        self.assertTrue(scored["new_level_since"].isna().all())
        self.assertEqual(scored.iloc[164]["points"], one(noise(260)).iloc[164]["points"] - 2)
        self.assertLess(abs(scored.iloc[164]["z"]), 3.5)


class Calibration(unittest.TestCase):
    def scores(self, growth=0.0, **settings):
        rng = np.random.default_rng(5)
        days = np.arange(420)[:, None]
        values = 100 * (1 + growth) ** (days / 30) * np.exp(rng.normal(0, 0.05, (420, 300)))
        series = {f"m{k}": values[:, k] for k in range(300)}
        scored = score(table(series), defs(*series, unit="money"), "day", settings=Settings(spike_rule=False, **settings))
        return scored["z"].dropna()

    def test_quiet_scores_have_mean_zero_and_sd_one(self):
        for center in ("mean", "median"):
            for detrend in (False, True):
                for baseline in ("weekday", "all"):
                    z = self.scores(center=center, detrend=detrend, day_baseline=baseline)
                    self.assertLess(abs(z.mean()), 0.05, (center, detrend, baseline))
                    self.assertTrue(0.9 < z.std() < 1.1, (center, detrend, baseline, round(z.std(), 3)))

    def test_growth_biases_the_score_unless_the_trend_is_removed(self):
        self.assertGreater(self.scores(growth=0.015, center="mean", detrend=False).mean(), 0.4)
        self.assertLess(abs(self.scores(growth=0.015, center="mean", detrend=True).mean()), 0.05)
        self.assertLess(abs(self.scores(growth=0.015, center="median", detrend=True).mean()), 0.05)


if __name__ == "__main__":
    unittest.main()
