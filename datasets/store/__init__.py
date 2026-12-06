from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from evaluator import metrics

from . import events, facts
from .generate import CHANNELS, DEVICES, Config, simulate

HERE = Path(__file__).parent
DESCRIPTION = "Synthetic mid-size home goods retailer. Simulated from a fixed seed, with labeled events for validation."


def load(cfg=None, seed=None, here=HERE, name="store", description=DESCRIPTION):
    data = simulate(cfg or (Config(seed=seed) if seed is not None else Config()))
    defs = yaml.safe_load((here / "metrics.yml").read_text())
    settings = yaml.safe_load((here / "settings.yml").read_text())
    tables, errors = {}, []
    for grain in ("day", "week", "month"):
        f, medians, periods = facts.build(data, grain)
        f, filled = metrics.fill(f, periods, settings.get("fill_missing_days", {}).get(grain, 0))
        computed = metrics.values(defs, f, medians)
        errors += [(grain, *e) for e in metrics.identity_errors(defs, computed, periods, facts.SEGMENTS)]
        tables[grain] = metrics.table(defs, computed, periods, facts.SEGMENTS, filled)
    clicks, sessions = events.last_days(data, data["cfg"].event_days)
    start = np.datetime64(data["cfg"].start)
    orders = data["orders"].copy()
    orders["order_ts"] = start + orders["day"].values.astype("timedelta64[D]") + (orders["hour"].values.astype(np.int64) * 60 + orders["minute"].values).astype("timedelta64[m]")
    for column in ("gross", "discount", "shipping"):
        orders[column] = orders[column] / 100
    orders["net"] = orders["gross"] - orders["discount"]
    refunds = data["refunds"].copy()
    refunds["refund_date"] = start + refunds["day"].values.astype("timedelta64[D]")
    refunds["amount"] = refunds["amount"] / 100
    items = data["order_items"].copy()
    items["unit_price"] = items["unit_price"] / 100
    people = data["visitors"].copy()
    people["first_seen"] = start + people["first_seen"].values.astype("timedelta64[D]")
    people["home_channel"] = np.array(CHANNELS)[people["home_channel"]]
    people["main_device"] = np.array(DEVICES)[people["main_device"]]
    return dict(
        name=name, description=description, has_answer_key=True, metrics=defs, segments=facts.SEGMENTS,
        settings=settings,
        groups=yaml.safe_load((here / "groups.yml").read_text()),
        tables=tables, identity_errors=errors, labels=data["labels"], known_events=pd.DataFrame(data["known_events"]),
        dates=data["dates"], missing=data["missing"], truth=data["truth"],
        raw=dict(
            orders=orders[["order_id", "visitor_id", "order_ts", "units", "gross", "discount", "shipping", "net", "promo"]],
            order_items=items[["order_id", "product_id", "category", "qty", "unit_price"]],
            refunds=refunds[["refund_id", "order_id", "refund_date", "amount"]],
            products=data["products"], events_last_days=clicks, sessions_last_days=sessions),
        big=dict(visitors=people))
