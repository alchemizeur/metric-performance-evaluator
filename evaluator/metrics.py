import numpy as np
import pandas as pd


def values(metrics, facts, medians):
    out = {}
    for m in metrics:
        if m.get("median"):
            num, den, value = None, None, medians[m["median"]]
        else:
            num = facts[m["num"]]
            den = facts[m["den"]] if m.get("den") else None
            with np.errstate(divide="ignore", invalid="ignore"):
                value = num / den if den is not None else num.astype(float)
            if den is not None:
                value = np.where(den > 0, value, np.nan)
        if m.get("segments") is False:
            value = value.copy()
            value[:, 1:] = np.nan
        out[m["id"]] = (num, den, value)
    return out


def fill(facts, periods, allowance):
    gap = (periods["days"] - periods["present"]).values
    filled = np.where((gap > 0) & (gap <= allowance) & (periods["present"] > 0).values, gap, 0)
    scale = np.where(filled > 0, periods["days"].values / np.maximum(periods["present"].values, 1), 1.0)
    return {name: values * scale[:, None] for name, values in facts.items()}, filled


def table(metrics, computed, periods, segments, filled=None):
    n, k = len(periods), len(segments)
    filled = np.zeros(n, int) if filled is None else filled
    start = np.repeat(periods["start"].dt.strftime("%Y-%m-%d").values, k)
    complete = np.repeat(((periods["present"] == periods["days"]).values | (filled > 0)), k)
    present = np.repeat((periods["present"] > 0).values, k)
    frames = []
    for m in metrics:
        num, den, value = computed[m["id"]]
        blank = np.full(n * k, np.nan)
        frame = pd.DataFrame(dict(
            period=start, metric_id=m["id"], segment=np.tile(segments, n),
            numerator=num.ravel() if num is not None else blank,
            denominator=den.ravel() if den is not None else blank,
            value=value.ravel(), complete=complete, filled=np.repeat(filled, k)))
        seen = present & ~(frame["value"].isna() & frame["numerator"].isna()).values
        if m.get("segments") is False:
            seen &= np.tile(np.arange(k) == 0, n)
        frames.append(frame[seen])
    return pd.concat(frames, ignore_index=True)


def identity_errors(metrics, computed, periods, segments, rtol=1e-9):
    live = (periods["present"] > 0).values
    errors = []
    for m in metrics:
        parent = computed[m["id"]][2][live]
        if m.get("sum_of"):
            cols = [i for i, s in enumerate(segments) if s.startswith(m["sum_of"] + ":")]
            pairs = [(parent[:, 0], parent[:, cols].sum(1), False)]
        elif m.get("op"):
            kids = [computed[c][2][live] for c in m["children"]]
            if m["op"] == "*":
                rebuilt = np.prod(kids, axis=0)
            elif m["op"] == "+":
                rebuilt = np.sum(kids, axis=0)
            else:
                rebuilt = kids[0] - np.sum(kids[1:], axis=0)
            pairs = [(parent, rebuilt, np.any(np.array(kids) == 0, axis=0))]
        else:
            continue
        for left, right, zero_child in pairs:
            ok = np.isfinite(left) & np.isfinite(right)
            undefined = ~np.isfinite(right) & (~np.isfinite(left) | ((left == 0) & zero_child))
            fine = ok | undefined
            if not fine[..., 0].all() if left.ndim > 1 else not fine.all():
                errors.append((m["id"], "missing"))
            gap = np.abs(left[ok] - right[ok]) / np.maximum(np.abs(left[ok]), 1e-12)
            if gap.size and gap.max() > rtol:
                errors.append((m["id"], float(gap.max())))
    return errors
