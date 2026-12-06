import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .score import Settings, score

MONTHS = 18
LENGTH = dict(day=1, week=7)
WITHIN = (1, 3, 7)
CALIBRATION = ("robust_dof", "widen_flat", "widen_trend")
BANDS = ["below −3", "−3 to −2", "−2 to +2", "+2 to +3", "above +3"]
BAND_THEORY = [0.13, 2.14, 95.45, 2.14, 0.13]


def variants(grain, own):
    baselines = ("weekday", "all") if grain == "day" else ("weekday",)
    calibration = {k: own[k] for k in CALIBRATION if k in own}
    return [dict(center=c, detrend=d, day_baseline=b, spike_rule=s, **calibration)
            for c, d, b, s in itertools.product(("median", "mean"), (True, False), baselines, (True, False))]


def name_of(v, grain):
    parts = ["median + MAD" if v["center"] == "median" else "mean + SD", "trend removed" if v["detrend"] else "trend kept"]
    if grain == "day":
        parts.append("same weekday" if v["day_baseline"] == "weekday" else "all days")
    parts.append("spike rule on" if v["spike_rule"] else "spike rule off")
    return " · ".join(parts)


def _spans(periods, grain):
    start = pd.to_datetime(periods)
    days = np.array([LENGTH.get(grain) or s.days_in_month for s in start])
    return start, start + pd.to_timedelta(days - 1, unit="D")


def _overlap(start, end, a, b):
    return (start <= pd.Timestamp(b)) & (end >= pd.Timestamp(a))


def evaluate(scored, labels, known, grain):
    periods = scored["period"].unique()
    T = len(periods)
    S = len(scored) // T
    cols = list(zip(scored["metric_id"].values[:S], scored["segment"].values[:S]))
    z = scored["z"].values.reshape(T, S)
    changed = (scored["status"].values == "Changed").reshape(T, S)
    start, end = _spans(periods, grain)
    tested = start >= start[-1] - pd.DateOffset(months=MONTHS)

    busy = np.zeros(T, bool)
    for event in pd.DataFrame(known).to_dict("records"):
        busy |= _overlap(start, end, event["start"], event["end"])
    windows = []
    for label in labels.to_dict("records"):
        if label["type"] == "campaign" and grain != "day":
            continue
        last = pd.Timestamp(label["end"]) + pd.Timedelta(days=label["lag"])
        hit = _overlap(start, end, label["start"], last)
        busy |= _overlap(start, end, label["start"], pd.Timestamp(label["start"]) + pd.Timedelta(days=182)) if label["type"] == "price_increase" else hit
        windows.append((label, hit))
    quiet = tested & ~busy

    flagged = (np.abs(z) > 3) | changed
    rows = []
    for label, hit in windows:
        key = (label["metric"], label["segment"])
        if label["kind"] not in ("abrupt", "sustained") or key not in cols:
            continue
        k = cols.index(key)
        at = np.flatnonzero(hit & tested)
        if not len(at):
            continue
        found = np.flatnonzero(flagged[at, k])
        row = dict(type=label["type"], kind=label["kind"], metric=label["metric"], segment=label["segment"],
                   periods=int(len(at)), recognized=bool(len(found)), wait=int(found[0]) + 1 if len(found) else None)
        row.update({f"by_{n}": bool(len(found) and found[0] < n) for n in WITHIN})
        rows.append(row)

    cards = np.array([seg == "all" for _, seg in cols])
    zq = z[quiet][:, cards]
    zq = zq[np.isfinite(zq)]
    shares = np.bincount(np.digitize(zq, [-3, -2, 2, 3]), minlength=5) / max(zq.size, 1) * 100
    live = tested & ~np.array([e is not None for e in scored["event"].values.reshape(T, S)[:, 0]])
    f = flagged[:, cards] & live[:, None]
    begins = f[1:-1] & ~f[:-2]
    lone = begins & ~f[2:]
    gaps = labels[labels["kind"] == "gap"]
    status = scored.set_index("period")["status"]
    return dict(
        planted=rows, quiet_points=int(zq.size), mean=float(zq.mean()), sd=float(zq.std(ddof=1)), bands=shares.tolist(),
        flags=int(begins.sum()), one_period_flags=int(lone.sum()),
        gaps_shown_as_no_data=bool(all((status.loc[d] == "No data").all() for d in gaps["start"] if d in status.index)) if grain == "day" else None)


def _summarise(runs):
    planted = pd.DataFrame([dict(seed=r["seed"], **p) for r in runs for p in r["planted"]])
    named = planted[planted["type"] != "campaign"] if len(planted) else planted
    campaigns = planted[planted["type"] == "campaign"] if len(planted) else planted
    by_type = []
    for (kind, change), rows in (named.groupby(["kind", "type"], sort=False) if len(named) else []):
        waits = rows["wait"].dropna()
        by_type.append(dict(
            type=change, kind=kind, metric=rows["metric"].iloc[0], segment=rows["segment"].iloc[0], runs=int(len(rows)),
            lasts=int(rows["periods"].median()), recognized=int(rows["recognized"].sum()),
            wait=None if waits.empty else float(waits.median()), **{f"by_{n}": int(rows[f"by_{n}"].sum()) for n in WITHIN}))
    bands = np.mean([r["bands"] for r in runs], axis=0)
    flags = sum(r["flags"] for r in runs)
    summary = dict(
        quiet_points=int(sum(r["quiet_points"] for r in runs)), mean=float(np.mean([r["mean"] for r in runs])),
        sd=float(np.mean([r["sd"] for r in runs])), bands=bands.tolist(), outside3=float(bands[0] + bands[4]),
        planted=int(len(named)), recognized=int(named["recognized"].sum()) if len(named) else 0,
        **{f"by_{n}": int(named[f"by_{n}"].sum()) if len(named) else 0 for n in WITHIN},
        campaigns=int(len(campaigns)), campaigns_flagged=int(campaigns["recognized"].sum()) if len(campaigns) else 0,
        flags=int(flags), one_period_share=float(100 * sum(r["one_period_flags"] for r in runs) / flags) if flags else None,
        gaps_shown_as_no_data=all(r["gaps_shown_as_no_data"] is not False for r in runs), by_type=by_type)
    summary["bar"] = dict(quiet_outside_3_under_1_percent=summary["outside3"] < 1.0, quiet_sd_0p9_to_1p1=0.9 <= summary["sd"] <= 1.1)
    summary["meets_bar"] = all(summary["bar"].values())
    return summary


def run(load, seeds, out, log=print, label="development"):
    results, first = {}, None
    for seed in seeds:
        data = load(seed=seed)
        first = first or data
        if data["identity_errors"]:
            raise SystemExit(f"seed {seed}: tree identities broken")
        for grain, table in data["tables"].items():
            for v in variants(grain, data["settings"]):
                scored = score(table, data["metrics"], grain, data["known_events"], Settings(**v))
                got = evaluate(scored, data["labels"], data["known_events"], grain)
                results.setdefault(grain, {}).setdefault(name_of(v, grain), dict(settings=v, runs=[]))["runs"].append(dict(seed=seed, **got))
        log(f"seed {seed} scored")
    own = first["settings"]
    card = dict(dataset=first["name"], seeds=list(seeds), label=label, months=MONTHS, own_settings=own, grains={})
    for grain, by_name in results.items():
        card["grains"][grain] = [
            dict(name=name, settings=entry["settings"],
                 own=all(entry["settings"][k] == own[k] for k in entry["settings"] if grain == "day" or k != "day_baseline"),
                 **_summarise(entry["runs"])) for name, entry in by_name.items()]
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    stem = "scorecard" if label == "development" else f"scorecard-{label}"
    (folder / f"{stem}.json").write_text(json.dumps(card, indent=1))
    (folder / f"{stem}.md").write_text(report(card))
    return card


def report(card):
    lines = [f"# Scorecard: {card['dataset']} ({card['label']} seeds)", "",
             f"Backtest over the last {card['months']} months, seeds {', '.join(map(str, card['seeds']))}. Every period is scored "
             "using only the periods before it.", "",
             "This is a performance scorecard, not an alarm. One unusual period can be an ordinary odd day or the start of a "
             "problem, and only the following periods tell which. So the bar is about the statuses being honest on quiet "
             "periods: under 1% of quiet cards outside ±3 SD, and a quiet-score SD between 0.9 and 1.1. How soon a planted "
             "change is recognized is reported, not required.", ""]
    for grain, rows in card["grains"].items():
        unit = grain + "s"
        lines += [f"## {grain.title()} view", "",
                  f"| version | quiet outside ±3 SD | quiet inside ±2 SD | quiet mean | quiet SD | planted recognized within 1 / 3 / 7 {unit} / ever | flags lasting one {grain} | meets the bar |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (not r["own"], r["name"])):
            lone = "–" if r["one_period_share"] is None else f"{r['one_period_share']:.0f}% of {r['flags']:,}"
            lines.append(
                f"| {'**' + r['name'] + '** (this dataset)' if r['own'] else r['name']} | {r['outside3']:.2f}% | {r['bands'][2]:.1f}% | "
                f"{r['mean']:+.2f} | {r['sd']:.2f} | {r['by_1']} / {r['by_3']} / {r['by_7']} / {r['recognized']} of {r['planted']} | {lone} | "
                f"{'yes' if r['meets_bar'] else 'no'} |")
        own = next((r for r in rows if r["own"]), None)
        if own:
            lines += ["", f"With this dataset's own settings ({own['quiet_points']:,} quiet card-{unit}):", "",
                      "| status band | share of quiet cards | a perfectly calibrated score |", "|---|---|---|"]
            lines += [f"| {name} | {share:.2f}% | {theory:.2f}% |" for name, share, theory in zip(BANDS, own["bands"], BAND_THEORY)]
            lines += ["", "| planted change | where | lasts | recognized within 1 | within 3 | within 7 | ever | typical wait |", "|---|---|---|---|---|---|---|---|"]
            for t in own["by_type"]:
                wait = "–" if t["wait"] is None else f"{t['wait']:.0f} {unit}"
                lines.append(f"| {t['type'].replace('_', ' ')} ({t['kind']}) | {t['metric']} · {t['segment']} | {t['lasts']} {unit} | "
                             f"{t['by_1']}/{t['runs']} | {t['by_3']}/{t['runs']} | {t['by_7']}/{t['runs']} | {t['recognized']}/{t['runs']} | {wait} |")
            if own["campaigns"]:
                lines += ["", f"Campaign days (one day, paid channels ×1.6): {own['campaigns_flagged']} of {own['campaigns']} flagged outside ±3 SD on the day."]
            if own["gaps_shown_as_no_data"] is not None and grain == "day":
                lines += ["", f"The missing day shows as No data on every card: {'yes' if own['gaps_shown_as_no_data'] else 'no'}."]
        lines.append("")
    return "\n".join(lines)
