import numpy as np
from scipy import stats

WINDOW = dict(day=91, week=13, month=6)
YEAR = dict(day=364, week=52, month=12)


def _trend(y):
    ok = np.isfinite(y)
    y, x = y[ok], np.flatnonzero(ok)
    n = len(y)
    if n < 6:
        return np.nan, np.nan
    i, j = np.triu_indices(n, 1)
    s = np.sign(y[j] - y[i]).sum()
    z = (s - np.sign(s)) / np.sqrt(n * (n - 1) * (2 * n + 5) / 18)
    slope = np.median((y[j] - y[i]) / (x[j] - x[i]))
    return 2 * stats.norm.sf(abs(z)), slope


def drift(values, direction, grain, settings):
    rules = settings.get("drift", {})
    window = rules.get("window", {}).get(grain, WINDOW[grain])
    alpha, least = rules.get("alpha", 0.01), rules.get("min_change", 0.01)
    out = [None] * len(values)
    if direction == "none":
        return out
    values = np.asarray(values, float)
    if rules.get("against_last_year"):
        lag = YEAR[grain]
        before = np.r_[np.full(lag, np.nan), values[:-lag]]
        values = np.where((values > 0) & (before > 0), values / before, np.nan)
    for t in range(len(values)):
        part = np.asarray(values[max(0, t - window + 1):t + 1], float)
        if not np.isfinite(values[t]) or np.isfinite(part).sum() < window // 2:
            continue
        p, slope = _trend(part)
        level = np.nanmedian(part)
        if not np.isfinite(p) or p >= alpha or not level:
            continue
        change = slope * (len(part) - 1) / abs(level)
        if abs(change) >= least and (change < 0) == (direction == "up"):
            out[t] = round(float(change), 4)
    return out
