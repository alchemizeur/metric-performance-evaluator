import json

import numpy as np
import pandas as pd

from . import overview
from .drift import drift
from .score import NAMES, score, settings_from

STATUSES = ["No data", "Not enough history", "Steady", "Changed"] + sorted({n for names in NAMES.values() for n in names})
FIELDS = ["value", "expected", "lo3", "lo2", "hi2", "hi3", "z"]


def _numbers(values, digits=5):
    return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in values]


def build(data, settings):
    code = {name: i for i, name in enumerate(STATUSES)}
    grains, parts = {}, {}
    direction = {m["id"]: m["ideal_direction"] for m in data["metrics"]}
    plain = {**settings, "drift": {**settings.get("drift", {}), "against_last_year": False}}
    for grain, table in data["tables"].items():
        scored = score(table, data["metrics"], grain, data["known_events"], settings_from(settings))
        periods = list(scored["period"].unique())
        T = len(periods)
        S = len(scored) // T
        cols = list(zip(scored["metric_id"].values[:S], scored["segment"].values[:S]))
        grid = {field: scored[field].values.reshape(T, S) for field in FIELDS + ["points", "left_out", "streak"]}
        status = np.array([code[s] for s in scored["status"]]).reshape(T, S)
        level = scored["new_level_since"].values.reshape(T, S)
        series = {}
        for k, (metric, segment) in enumerate(cols):
            if segment == "all":
                entry = {field: _numbers(grid[field][:, k]) for field in FIELDS}
                entry.update(
                    status=status[:, k].tolist(), points=np.nan_to_num(grid["points"][:, k]).astype(int).tolist(),
                    left_out=np.nan_to_num(grid["left_out"][:, k]).astype(int).tolist(), level=level[:, k].tolist(),
                    streak=grid["streak"][:, k].astype(int).tolist(),
                    drift=drift(grid["value"][:, k], direction[metric], grain, settings),
                    drift_plain=drift(grid["value"][:, k], direction[metric], grain, plain))
                series[metric] = entry
            else:
                parts.setdefault(grain, {}).setdefault(metric, {})[segment] = dict(
                    value=_numbers(grid["value"][:, k]), expected=_numbers(grid["expected"][:, k]),
                    z=_numbers(grid["z"][:, k], 3), status=status[:, k].tolist())
        moments = []
        starts = np.array(periods)
        for label in data["labels"][data["labels"]["type"] != "campaign"].to_dict("records"):
            at = starts[starts <= label["start"]]
            if len(at):
                moments.append(dict(period=at[-1], label=label["type"].replace("_", " "), kind=label["kind"]))
        by_id = {m["id"]: m for m in data["metrics"]}
        cards = [k for k, (_, segment) in enumerate(cols) if segment == "all"]
        summary = overview.build(status[:, cards], STATUSES, [by_id[cols[k][0]]["ideal_direction"] for k in cards],
                                 [by_id[cols[k][0]]["tree"] for k in cards])
        filled = table.groupby("period")["filled"].max().reindex(periods).fillna(0).astype(int).tolist()
        grains[grain] = dict(periods=periods, series=series, moments=moments, overview=summary, filled=filled,
                             events=scored["event"].values.reshape(T, S)[:, 0].tolist())
    main = dict(
        dataset=dict(name=data["name"], description=data["description"], has_answer_key=data["has_answer_key"]),
        settings=settings, groups=data["groups"], statuses=STATUSES, states=overview.STATES, metrics=data["metrics"], grains=grains,
        known_events=json.loads(pd.DataFrame(data["known_events"]).astype(str).to_json(orient="records")),
        planted=data["labels"].to_dict("records"))
    return main, parts
