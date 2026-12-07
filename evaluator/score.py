import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

WINDOW = dict(day=182, week=26, month=12)
RUN = dict(day=7, week=4, month=2)
FREQ = dict(day="D", week="7D", month="MS")
MIN_POINTS = 8
Z_CAP = 40.0
FORWARD = dict(money=np.log, count=np.log1p)
BACK = dict(money=np.exp, count=np.expm1, rate=lambda x: 1 / (1 + np.exp(-x)))
EDGE = 1e-4
NAMES = dict(
    up=("Needs attention", "Approaching suboptimal", "On track", "Approaching optimal", "Exceeding"),
    down=("Exceeding", "Approaching optimal", "On track", "Approaching suboptimal", "Needs attention"),
    none=("Unusually low", "Low", "On track", "High", "Unusually high"))


@dataclass(frozen=True)
class Settings:
    center: str = "median"
    detrend: bool = True
    day_baseline: str = "weekday"
    spike_rule: bool = True
    robust_dof: float = 0.39
    widen_flat: float = 2.2
    widen_trend: float = 10.0


def settings_from(values):
    return Settings(**{k: v for k, v in values.items() if k in Settings.__dataclass_fields__})


def band_of(z):
    return np.where(z < -3, 0, np.where(z < -2, 1, np.where(z <= 2, 2, np.where(z <= 3, 3, 4))))


def status(z, good="up"):
    return NAMES[good][int(band_of(z))]


def band_width(k, dof):
    return stats.t.isf(stats.norm.sf(k), dof)


def to_z(t, dof):
    z = np.sign(t) * stats.norm.isf(stats.t.sf(np.abs(t), dof))
    return np.clip(z, -Z_CAP, Z_CAP)


def matrix(table, grain, column="value"):
    periods = pd.date_range(table["period"].min(), table["period"].max(), freq=FREQ[grain])
    wide = table[table["complete"]].pivot(index="period", columns=["metric_id", "segment"], values=column)
    wide.index = pd.to_datetime(wide.index)
    return periods, wide.columns, wide.reindex(periods).to_numpy(float)


def log_odds(table, grain, raw):
    if {"numerator", "denominator"} <= set(table.columns):
        num, den = (matrix(table, grain, c)[2] for c in ("numerator", "denominator"))
        p = np.where(np.isfinite(den) & (den > 0), (num + 0.5) / (den + 1), raw)
    else:
        p = raw
    p = np.clip(p, EDGE, 1 - EDGE)
    return np.log(p / (1 - p))


def event_names(periods, grain, known):
    names = np.full(len(periods), None, object)
    if known is None or not len(known):
        return names
    days = {}
    for event in pd.DataFrame(known).to_dict("records"):
        for day in pd.date_range(event["start"], event["end"]):
            days[day] = event["name"]
    for i, start in enumerate(periods):
        length = dict(day=1, week=7).get(grain) or start.days_in_month
        hits = [days[d] for d in pd.date_range(start, periods=length) if d in days]
        if 2 * len(hits) >= length:
            names[i] = hits[0]
    return names


def _fit(Y, ok, x, settings):
    Yv = np.where(ok, Y, np.nan)
    n = ok.sum(0)
    robust = settings.center == "median"
    if not settings.detrend:
        dof, factor = n - 1, np.sqrt(1 + 1 / np.maximum(n, 1))
        if robust:
            expected = np.nanmedian(Yv, 0)
            spread = 1.4826 * np.nanmedian(np.abs(Yv - expected), 0)
            dof, factor = settings.robust_dof * n, np.sqrt(1 + settings.widen_flat / np.maximum(n, 1))
        else:
            expected, spread = np.nanmean(Yv, 0), np.nanstd(Yv, 0, ddof=1)
        return expected, spread, factor, dof, n
    X = np.where(ok, x, np.nan)
    xm = np.nanmean(X, 0)
    sxx = np.nansum((X - xm) ** 2, 0)
    dof = n - 2
    factor = np.sqrt(1 + 1 / np.maximum(n, 1) + xm ** 2 / sxx)
    if robust:
        half = len(x) // 2
        slope = np.nanmedian((Yv[half:] - Yv[:len(x) - half]) / (x[half:] - x[:len(x) - half]), 0)
        slope = np.where(np.isfinite(slope), slope, 0.0)
        expected = np.nanmedian(Yv - slope * x, 0)
        rest = Yv - (expected + slope * x)
        spread = 1.4826 * np.nanmedian(np.abs(rest - np.nanmedian(rest, 0)), 0)
        dof, factor = settings.robust_dof * n, np.sqrt(1 + settings.widen_trend / np.maximum(n, 1))
    else:
        ym = np.nanmean(Yv, 0)
        slope = np.nansum((X - xm) * (Yv - ym), 0) / sxx
        expected = ym - slope * xm
        rest = Yv - (expected + slope * x)
        spread = np.sqrt(np.nansum(rest ** 2, 0) / np.maximum(dof, 1))
    return expected, spread, factor, dof, n


def score(table, metrics, grain, known_events=None, settings=Settings()):
    periods, columns, raw = matrix(table, grain)
    T, S = raw.shape
    by_id = {m["id"]: m for m in metrics}
    unit = np.array([by_id[m]["unit"] for m, _ in columns])
    stock = np.array([by_id[m].get("kind") == "stock" for m, _ in columns])
    good = np.array([by_id[m]["ideal_direction"] for m, _ in columns])
    event = event_names(periods, grain, known_events)
    in_event = np.array([e is not None for e in event])
    step = 7 if grain == "day" and settings.day_baseline == "weekday" else 1
    count = WINDOW[grain] // step

    shape = (T, S)
    excluded = np.zeros(shape, bool)
    z, expected, scale, dof, n, left_out = (np.full(shape, np.nan) for _ in range(6))
    level_at = np.full(shape, -1)
    run_len, run_side, run_start, level = np.zeros(S, int), np.zeros(S), np.zeros(S, int), np.full(S, -1)

    def back(values):
        out = values.copy()
        for name, inverse in BACK.items():
            out[:, unit == name] = inverse(values[:, unit == name])
        return out

    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        y = raw.copy()
        for name, forward in FORWARD.items():
            y[:, unit == name] = forward(raw[:, unit == name])
        if (unit == "rate").any():
            y[:, unit == "rate"] = log_odds(table, grain, raw)[:, unit == "rate"]
        y[~np.isfinite(y)] = np.nan
        before = pd.DataFrame(y).ffill().shift(1).to_numpy()
        before[:, ~stock] = 0.0
        y[:, stock] = y[:, stock] - before[:, stock]
        for i in range(T):
            window = i - step * np.arange(count, 0, -1)
            window = window[window >= 0]
            n[i] = 0
            if len(window) >= 2:
                Y = y[window]
                ok = np.isfinite(Y) & ~excluded[window] & ~in_event[window][:, None]
                x = ((window - i) / step)[:, None]
                expected[i], spread, factor, dof[i], n[i] = _fit(Y, ok, x, settings)
                scale[i] = spread * factor
                left_out[i] = (excluded[window] & np.isfinite(Y)).sum(0)
                usable = (n[i] >= MIN_POINTS) & np.isfinite(y[i]) & (scale[i] > 0)
                z[i] = np.where(usable, to_z((y[i] - expected[i]) / scale[i], dof[i]), np.nan)
                if settings.spike_rule and not in_event[i]:
                    outside = usable & (np.abs(z[i]) > 3)
                    side = np.sign(z[i])
                    more = outside & (run_len > 0) & (side == run_side)
                    fresh = outside & ~more
                    run_len = np.where(more, run_len + 1, np.where(fresh, 1, np.where(usable, 0, run_len)))
                    run_start = np.where(fresh, i, run_start)
                    run_side = np.where(outside, side, run_side)
                    excluded[i] = outside
                    for s in np.flatnonzero(run_len >= RUN[grain]):
                        rows = np.arange(run_start[s], i + 1)
                        rows = rows[excluded[rows, s]]
                        y[:run_start[s], s] += np.nanmedian(y[rows, s] - expected[rows, s])
                        excluded[rows, s] = False
                        level[s], run_len[s] = run_start[s], 0
            level_at[i] = level

        streak = np.zeros(shape, int)
        run = np.zeros(S, int)
        for i in range(T):
            side = np.nan_to_num(np.sign(z[i])).astype(int)
            run = np.where((side != 0) & (np.sign(run) == side), run + side, np.where(side != 0, side, run))
            streak[i] = np.where(side != 0, run, 0)
        has_value = np.isfinite(y)
        enough = n >= MIN_POINTS
        flat = has_value & enough & (scale == 0)
        labels = np.full(shape, "No data", object)
        labels[has_value & ~enough] = "Not enough history"
        labels[flat & (y == expected)] = "Steady"
        labels[flat & (y != expected)] = "Changed"
        scored = np.isfinite(z)
        for direction, names in NAMES.items():
            cols = np.flatnonzero(good == direction)
            part = labels[:, cols]
            part[scored[:, cols]] = np.array(names, object)[band_of(z[:, cols])[scored[:, cols]]]
            labels[:, cols] = part
        k2, k3 = band_width(2, dof) * scale, band_width(3, dof) * scale
        bands = {name: back(before + expected + sign * k).ravel()
                 for name, sign, k in (("lo3", -1, k3), ("lo2", -1, k2), ("hi2", 1, k2), ("hi3", 1, k3))}
        centre = back(before + expected).ravel()

    dates = periods.strftime("%Y-%m-%d").values
    since = np.where(level_at >= 0, dates[np.maximum(level_at, 0)], None)
    return pd.DataFrame(dict(
        period=np.repeat(dates, S), metric_id=np.tile(columns.get_level_values(0), T),
        segment=np.tile(columns.get_level_values(1), T), value=raw.ravel(), expected=centre, z=z.ravel(),
        status=labels.ravel(), points=n.ravel(), left_out=left_out.ravel(), streak=streak.ravel(), event=np.repeat(event, S),
        new_level_since=since.ravel(), **bands))
