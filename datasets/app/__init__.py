from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from datasets.store.facts import periods as make_periods
from evaluator import metrics

HERE = Path(__file__).parent
DESCRIPTION = "Synthetic subscription app: about 3,000 site visitors a day, a 14-day free trial, then a monthly or annual plan. Simulated from a fixed seed, with labeled events for validation."
CHANNELS = ["organic_search", "paid_social", "referral", "app_store"]
PLANS = ["monthly", "annual"]
SEGMENTS = ["all"] + [f"channel:{c}" for c in CHANNELS] + [f"plan:{p}" for p in PLANS]
SHARE = np.array([0.40, 0.25, 0.10, 0.25])
SIGNUP = np.array([0.045, 0.030, 0.060, 0.050])
PRICE = np.array([12.0, 8.0])
HAZARD = np.array([0.0030, 0.0009])
WEEKDAY = np.array([1.00, 1.03, 1.02, 1.00, 0.95, 0.85, 0.90])
TRIAL = 14
CONVERT = 0.35
ANNUAL = 0.30
PLANTED = [
    dict(n=1, type="price_increase", kind="sustained", lag=0, start="2025-09-01", end="2026-10-31", metric="arpu", segment="all", size="+15% on every plan"),
    dict(n=2, type="churn_spike", kind="abrupt", lag=0, start="2025-12-09", end="2025-12-11", metric="churned_subscribers", segment="all", size="churn x4 for 3 days"),
    dict(n=3, type="app_outage", kind="abrupt", lag=0, start="2026-01-20", end="2026-01-21", metric="active_share", segment="all", size="active share -40%"),
    dict(n=4, type="signup_drop", kind="abrupt", lag=0, start="2026-03-03", end="2026-03-16", metric="signups", segment="channel:paid_social", size="paid social signups -60%"),
    dict(n=5, type="duplicate_payments", kind="abrupt", lag=0, start="2026-05-12", end="2026-05-13", metric="duplicate_payments", segment="all", size="2% of payments sent twice"),
    dict(n=6, type="missing_day", kind="gap", lag=0, start="2026-06-23", end="2026-06-23", metric="*", segment="all", size="no data"),
    dict(n=7, type="slow_slide", kind="sustained", lag=0, start="2026-08-01", end="2026-08-30", metric="trial_conversion_rate", segment="all", size="-0.7% a day, compounding"),
]


def _window(dates, label):
    return (dates >= pd.Timestamp(label["start"])) & (dates <= pd.Timestamp(label["end"]))


def simulate(seed=7, start="2023-11-01", end="2026-10-31", base=3000.0, growth=0.012):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    n, C, P = len(dates), len(CHANNELS), len(PLANS)
    known = yaml.safe_load((HERE / "known_events.yml").read_text())
    lift = np.ones(n)
    annual_lift = np.ones(n)
    for event in known:
        hit = _window(dates, event)
        lift[hit] *= 1.4 if event["kind"] == "new_year" else 1.15
        annual_lift[hit] *= 1.3 if event["kind"] == "black_friday" else 1.0
    planted = {p["type"]: _window(dates, p) for p in PLANTED}
    price_up = dates >= pd.Timestamp(PLANTED[0]["start"])
    slide = np.ones(n)
    s = planted["slow_slide"]
    slide[s] = 0.993 ** np.arange(1, s.sum() + 1)
    slide[np.flatnonzero(s)[-1] + 1:] = slide[s][-1]
    campaign = rng.random(n) < 0.05
    missing = [int(np.flatnonzero(planted["missing_day"])[0])]

    steady_new = base * SHARE * SIGNUP * CONVERT
    active = np.rint(steady_new[:, None] * np.array([1 - ANNUAL, ANNUAL])[None, :] / HAZARD[None, :]).astype(np.int64)
    shape = dict(c=(n, C), cp=(n, C, P), one=(n,))
    daily = {k: np.zeros(shape[s], float) for k, s in dict(
        visitors="c", signups="c", trials_end="c", new="cp", new_annual="cp", churned="cp", net_new="cp",
        subscriber_days="cp", mrr_days="cp", dau_days="cp", sessions="cp", events="cp", days="one",
        duplicates="one", acct_gap="one").items()}
    for t, day in enumerate(dates):
        season = 1 + 0.05 * np.cos(2 * np.pi * (day.dayofyear - 10) / 365)
        lam = base * SHARE * (1 + growth) ** (t / 30.44) * WEEKDAY[day.weekday()] * season * lift[t] * rng.lognormal(0, 0.05)
        lam[1] *= 1.6 if campaign[t] else 1.0
        visitors = rng.poisson(lam)
        rate = SIGNUP * rng.lognormal(0, 0.04, C)
        rate[1] *= 0.4 if planted["signup_drop"][t] else 1.0
        signups = rng.binomial(visitors, np.clip(rate, 0, 1))
        ending = daily["signups"][t - TRIAL].astype(np.int64) if t >= TRIAL else rng.poisson(base * SHARE * SIGNUP)
        new = rng.binomial(ending, np.clip(CONVERT * slide[t] * rng.lognormal(0, 0.04), 0, 1))
        annual = rng.binomial(new, np.clip(ANNUAL * annual_lift[t], 0, 1))
        joined = np.stack([new - annual, annual], 1)
        hazard = HAZARD * (4.0 if planted["churn_spike"][t] else 1.0) * rng.lognormal(0, 0.05)
        churned = rng.binomial(active, np.clip(hazard, 0, 1))
        active = active + joined - churned
        share = 0.45 * (0.6 if planted["app_outage"][t] else 1.0) * rng.lognormal(0, 0.03)
        dau = rng.binomial(active, np.clip(share, 0, 1))
        sessions = rng.poisson(dau * 1.8)
        payments = joined.sum() + rng.poisson(active[:, 0].sum() / 30 + active[:, 1].sum() / 365)
        daily["visitors"][t], daily["signups"][t], daily["trials_end"][t] = visitors, signups, ending
        daily["new"][t], daily["churned"][t], daily["net_new"][t] = joined, churned, joined - churned
        daily["new_annual"][t][:, 1] = annual
        daily["subscriber_days"][t], daily["mrr_days"][t] = active, active * PRICE * (1.15 if price_up[t] else 1.0)
        daily["dau_days"][t], daily["sessions"][t], daily["events"][t] = dau, sessions, rng.poisson(sessions * 12)
        daily["days"][t] = 1
        daily["duplicates"][t] = rng.binomial(payments, 0.02) if planted["duplicate_payments"][t] else 0
    labels = PLANTED + [dict(n=0, type="campaign", kind="abrupt", lag=0, start=str(d.date()), end=str(d.date()), metric="visitors",
                             segment="channel:paid_social", size="paid social x1.6") for d in dates[campaign]]
    return dict(dates=dates.values, daily=daily, missing=missing, known_events=known,
                labels=pd.DataFrame(labels).sort_values("start", kind="stable").reset_index(drop=True))


def _by_segment(values):
    out = np.full((len(values), len(SEGMENTS)), np.nan)
    if values.ndim == 1:
        out[:, 0] = values
    elif values.ndim == 2:
        out[:, 0], out[:, 1:1 + len(CHANNELS)] = values.sum(1), values
    else:
        out[:, 0], out[:, 1:1 + len(CHANNELS)], out[:, 1 + len(CHANNELS):] = values.sum((1, 2)), values.sum(2), values.sum(1)
    return out


def _facts(daily, per, count, missing):
    keep = per >= 0
    keep[missing] = False
    facts = {}
    for name, values in daily.items():
        wide = _by_segment(values)
        total = np.zeros((count, wide.shape[1]))
        np.add.at(total, per[keep], np.nan_to_num(wide[keep]))
        total[:, np.isnan(wide).all(0)] = np.nan
        facts[name] = total
    return facts


def load(cfg=None, seed=None):
    sim = simulate(seed=7 if seed is None else seed)
    defs = yaml.safe_load((HERE / "metrics.yml").read_text())
    settings = yaml.safe_load((HERE / "settings.yml").read_text())
    tables, errors = {}, []
    for grain in ("day", "week", "month"):
        per, periods = make_periods(sim["dates"], grain, sim["missing"])
        f, filled = metrics.fill(_facts(sim["daily"], per, len(periods), sim["missing"]), periods,
                                 settings.get("fill_missing_days", {}).get(grain, 0))
        computed = metrics.values(defs, f, {})
        errors += [(grain, *e) for e in metrics.identity_errors(defs, computed, periods, SEGMENTS)]
        tables[grain] = metrics.table(defs, computed, periods, SEGMENTS, filled)
    day = pd.DataFrame(dict(date=pd.DatetimeIndex(sim["dates"]).strftime("%Y-%m-%d")))
    for name in ("visitors", "signups", "trials_end"):
        day[name] = sim["daily"][name].sum(1).astype(int)
    for name in ("new", "churned", "subscriber_days"):
        day[name] = sim["daily"][name].sum((1, 2)).astype(int)
    day = day.drop(index=sim["missing"]).reset_index(drop=True)
    return dict(
        name="app", description=DESCRIPTION, has_answer_key=True, metrics=defs, segments=SEGMENTS, settings=settings,
        groups=yaml.safe_load((HERE / "groups.yml").read_text()), tables=tables, identity_errors=errors,
        labels=sim["labels"], known_events=pd.DataFrame(sim["known_events"]), dates=sim["dates"], missing=sim["missing"],
        truth={}, raw=dict(daily_totals=day), big={})
