import numpy as np
import pandas as pd

from .facts import event_counts
from .generate import CHANNELS, DEVICES

STAGE = dict(
    session_start=0.0, view_item_list=0.05, search=0.10, add_to_cart=0.65, remove_from_cart=0.68, view_cart=0.70,
    begin_checkout=0.75, add_shipping_info=0.80, add_payment_info=0.85, apply_promo_code=0.87, purchase=0.95)


def last_days(data, days):
    vd, cfg = data["vd"], data["cfg"]
    n_days = len(data["dates"])
    rng = np.random.default_rng(cfg.seed + 1)
    rows = np.flatnonzero(vd["day"] >= n_days - days)
    counts = {name: value[rows] for name, value in event_counts(vd).items()}
    pages, seconds = vd["pages"][rows].astype(np.int64), vd["seconds"][rows].astype(np.int64)
    begin = np.zeros((len(rows), 3), np.int64)
    begin[:, 0] = vd["day"][rows].astype(np.int64) * 86400 + vd["hour"][rows].astype(np.int64) * 3600 + rng.integers(0, 3600, len(rows))
    place = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_arrays([vd["day"][rows], vd["visitor_id"][rows]]))
    orders = data["orders"][data["orders"]["day"] >= n_days - days]
    bought = place.loc[list(zip(orders["day"], orders["visitor_id"]))].values
    paid = (orders["day"].values.astype(np.int64) * 86400 + orders["hour"].values.astype(np.int64) * 3600 + orders["minute"].values * 60)
    begin[bought[::-1], 0] = (paid - (STAGE["purchase"] * seconds[bought, 0]).astype(np.int64))[::-1]
    for k in (1, 2):
        begin[:, k] = begin[:, k - 1] + seconds[:, k - 1] + rng.integers(600, 3600, len(rows))
    session = rows[:, None] * 4 + np.arange(3)
    live = pages > 0
    origin = np.datetime64(cfg.start, "s")
    sessions = pd.DataFrame(dict(
        session_id=session[live], visitor_id=np.repeat(vd["visitor_id"][rows], 3)[live.ravel()],
        start_ts=origin + begin[live], end_ts=origin + begin[live] + seconds[live],
        channel=np.array(CHANNELS)[np.repeat(vd["channel"][rows], 3)[live.ravel()]],
        device=np.array(DEVICES)[np.repeat(vd["device"][rows], 3)[live.ravel()]], pages_viewed=pages[live]))

    def frame(name, local, session_col, ts, product=None, order=None):
        blank = np.full(len(local), -1)
        return pd.DataFrame(dict(
            ts=ts, visitor_id=vd["visitor_id"][rows][local], session_id=session[local, session_col], event_name=name,
            product_id=blank if product is None else product, order_id=blank if order is None else order))

    frames = [frame("session_start", *np.nonzero(live), begin[live])]
    local, col = np.nonzero(live)
    local, col = np.repeat(local, pages[live]), np.repeat(col, pages[live])
    frames.append(frame("page_view", local, col, begin[local, col] + (rng.random(len(local)) * seconds[local, col]).astype(np.int64)))
    products = len(data["products"])
    for name, count in counts.items():
        if name in ("session_start", "page_view", "purchase"):
            continue
        local = np.repeat(np.arange(len(rows)), count)
        share = rng.uniform(0.1, 0.6, len(local)) if name == "view_item" else STAGE[name]
        product = rng.integers(0, products, len(local)) if name in ("view_item", "add_to_cart", "remove_from_cart") else None
        frames.append(frame(name, local, 0, begin[local, 0] + (share * seconds[local, 0]).astype(np.int64), product))

    frames.append(frame("purchase", bought, 0, paid, order=orders["order_id"].values))
    refunds = data["refunds"][data["refunds"]["day"] >= n_days - days]
    buyer = data["orders"].set_index("order_id")["visitor_id"].loc[refunds["order_id"]].values
    frames.append(pd.DataFrame(dict(
        ts=refunds["day"].values.astype(np.int64) * 86400 + rng.integers(8 * 3600, 18 * 3600, len(refunds)),
        visitor_id=buyer, session_id=-1, event_name="refund", product_id=-1, order_id=refunds["order_id"].values)))

    events = pd.concat(frames, ignore_index=True).sort_values(["ts", "session_id"], kind="stable").reset_index(drop=True)
    events.insert(0, "event_id", np.arange(1, len(events) + 1))
    events.insert(1, "event_ts", origin + events.pop("ts").values)
    return events, sessions
