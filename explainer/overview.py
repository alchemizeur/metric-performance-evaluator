import numpy as np
from scipy import stats

STATES = ["No data", "Needs attention", "Suboptimal", "Healthy", "Optimal", "Exceeding", "Mixed"]
BAD = ("Approaching suboptimal", "Needs attention")
GOOD = ("Approaching optimal", "Exceeding")
ONE_SIDE = stats.norm.sf(2)


def allowance(directional):
    return int(stats.binom.ppf(0.95, directional, ONE_SIDE)) if directional else 0


def state(counts, directional):
    scored = sum(counts.get(name, 0) for name in ("On track", "Steady", *BAD, *GOOD, "High", "Low", "Unusually high", "Unusually low"))
    if not scored:
        return "No data"
    limit = allowance(directional)
    bad = sum(counts.get(name, 0) for name in BAD) > limit
    good = sum(counts.get(name, 0) for name in GOOD) > limit
    if bad and good:
        return "Mixed"
    if bad:
        return "Needs attention" if counts.get("Needs attention", 0) else "Suboptimal"
    if good:
        return "Exceeding" if counts.get("Exceeding", 0) else "Optimal"
    return "Healthy"


def build(status, statuses, good, tree):
    directional_names = {"On track", *BAD, *GOOD}
    has_direction = np.array([g in ("up", "down") for g in good])
    instrument = np.array([t == "instrument" for t in tree])
    out = dict(counts=[], state=[], limit=[], instrument_off=[])
    for row in status:
        names = [statuses[c] for c in row]
        counts = {name: names.count(name) for name in set(names)}
        directional = sum(1 for name, d in zip(names, has_direction) if d and name in directional_names)
        out["counts"].append([counts.get(name, 0) for name in statuses])
        out["state"].append(STATES.index(state(counts, directional)))
        out["limit"].append(allowance(directional))
        out["instrument_off"].append(int(sum(1 for name, i in zip(names, instrument) if i and name in ("Changed", "Unusually high", "Unusually low"))))
    return out
