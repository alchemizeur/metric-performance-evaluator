import numpy as np
import pandas as pd

from .generate import CHANNELS, DEVICES

SEGMENTS = ["all"] + [f"channel:{c}" for c in CHANNELS] + [f"device:{d}" for d in DEVICES] + ["visitor:new", "visitor:returning"]
NSEG = len(SEGMENTS)
EMAIL = CHANNELS.index("email")
LEADING = np.array([next(k for k in range(7) if not (m >> k) & 1) for m in range(64)])


def event_counts(vd):
    depth, pages = vd["depth"], vd["pages"]
    return dict(
        session_start=vd["sessions"].astype(np.int64), page_view=pages.sum(1, dtype=np.int64),
        view_item_list=(pages[:, 0] > 1).astype(np.int64), search=vd["searches"].astype(np.int64),
        view_item=vd["items"].astype(np.int64), add_to_cart=((vd["mask"] >> 1) & 1).astype(np.int64),
        remove_from_cart=vd["removed"].astype(np.int64), view_cart=(depth >= 2).astype(np.int64),
        begin_checkout=(depth >= 3).astype(np.int64), add_shipping_info=(depth >= 4).astype(np.int64),
        add_payment_info=(depth >= 5).astype(np.int64), apply_promo_code=vd["promo_try"].astype(np.int64),
        purchase=vd["n_orders"].astype(np.int64))


def periods(dates, grain, missing):
    days = pd.DatetimeIndex(dates)
    n = len(days)
    if grain == "day":
        code = np.arange(n)
    elif grain == "week":
        code = (np.arange(n) - (7 - days[0].weekday()) % 7) // 7
    else:
        code = (days.year - days[0].year) * 12 + days.month - days[0].month
    frame = pd.DataFrame(dict(code=code, day=np.arange(n), date=days))
    table = frame.groupby("code").agg(start=("date", "first"), first_day=("day", "first"), days=("day", "size")).reset_index()
    full = {"day": 1, "week": 7}.get(grain)
    whole = table["days"] == full if full else table["days"] == table["start"].dt.days_in_month
    table = table[whole].reset_index(drop=True)
    lookup = np.full(code.max() + 2, -1)
    lookup[table["code"]] = np.arange(len(table))
    per_of_day = lookup[code]
    gaps = np.bincount(per_of_day[np.array([d for d in missing if per_of_day[d] >= 0], int)], minlength=len(table))
    table["present"] = table["days"] - gaps
    return per_of_day, table


def _spread(per, dims, values, n):
    out = np.zeros(n * NSEG)
    for codes in dims:
        out += np.bincount(per * NSEG + codes, values, n * NSEG)
    return out.reshape(n, NSEG)


def _median(per, dims, values, n):
    out = np.full(n * NSEG, np.nan)
    for codes in dims:
        got = pd.Series(values).groupby(per * NSEG + codes).median()
        out[got.index.values] = got.values
    return out.reshape(n, NSEG)


def build(data, grain):
    vd, orders, refunds = data["vd"], data["orders"], data["refunds"]
    n_days = len(data["dates"])
    per_of_day, table = periods(data["dates"], grain, data["missing"])
    n = len(table)

    row_per = per_of_day[vd["day"]]
    idx = np.flatnonzero(row_per >= 0)
    key = (row_per[idx].astype(np.int64) << 32) | vd["visitor_id"][idx]
    order = np.lexsort((vd["day"][idx], key))
    idx, key = idx[order], key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    vp_key = key[starts]
    per = (vp_key >> 32).astype(np.int64)
    span = np.diff(np.r_[starts, len(idx)])

    def total(values):
        return np.add.reduceat(values[idx].astype(np.int64), starts)

    counts = event_counts(vd)
    depth = LEADING[np.bitwise_or.reduceat(vd["mask"][idx], starts)]
    channel, device = vd["channel"][idx][starts], vd["device"][idx][starts]
    new = total(vd["is_new"]) > 0
    pages, items, searches = total(counts["page_view"]), total(vd["items"]), total(vd["searches"])
    sessions, seconds = total(vd["sessions"]), total(vd["seconds"].sum(1, dtype=np.int64))
    buyers, carters, checkouts = depth == 6, depth >= 2, depth >= 3
    dims = [np.zeros(len(per), np.int64), 1 + channel, 7 + device, 11 - new]

    values = dict(
        visitors=np.ones(len(per)), viewers=depth >= 1, carters=carters, checkouts=checkouts, shippers=depth >= 4,
        payers=depth >= 5, buyers=buyers, sessions=sessions, pages=pages, items=items, seconds=seconds,
        searches=searches, zero_searches=total(vd["zero"]), searchers=searches > 0,
        search_viewers=(searches > 0) & (depth >= 1), cart_removers=(total(vd["removed"]) > 0) & carters,
        abandoned_carts=carters & ~buyers, abandoned_checkouts=checkouts & ~buyers, new_visitors=new,
        bounces=(pages == 1) & (searches == 0), events=total(sum(counts.values())), silent_visitors=pages == 0,
        broken_purchases=total(np.where((vd["depth"] == 6) & (vd["mask"] != 63), vd["n_orders"], 0)),
        promo_attempts=total(vd["promo_try"]), promo_fails=total(vd["promo_try"] & ~vd["promo_ok"]),
        email_visitors=channel == EMAIL, email_buyers=buyers & (channel == EMAIL), purchase_events=total(vd["n_orders"]))
    facts = {name: _spread(per, dims, value, n) for name, value in values.items()}

    o = orders[per_of_day[orders["day"]] >= 0]
    o_per = per_of_day[o["day"]].astype(np.int64)
    at = np.searchsorted(vp_key, (o_per << 32) | o["visitor_id"].values)
    assert (vp_key[at] == (o_per << 32) | o["visitor_id"].values).all()
    o_dims = [d[at] for d in dims]
    for name, value in dict(
            orders=np.ones(len(o)), units=o["units"], gross=o["gross"] / 100, discount=o["discount"] / 100,
            promo_orders=o["promo"], first_time_buyers=o["first_order"]).items():
        facts[name] = _spread(o_per, o_dims, np.asarray(value, float), n)
    once = np.unique(at)
    facts["order_buyers"] = _spread(per[once], [d[once] for d in dims], np.ones(len(once)), n)

    only_all = np.full((n, NSEG), np.nan)

    def overall(per_codes, weights):
        out = only_all.copy()
        keep = per_codes >= 0
        out[:, 0] = np.bincount(per_codes[keep], np.asarray(weights, float)[keep], n)
        return out

    facts["refunds"] = overall(per_of_day[refunds["day"]], refunds["amount"] / 100)
    facts["net"] = only_all.copy()
    facts["net"][:, 0] = facts["gross"][:, 0] - facts["discount"][:, 0] - facts["refunds"][:, 0]
    facts["order_event_gap"] = only_all.copy()
    facts["order_event_gap"][:, 0] = facts["orders"][:, 0] - facts["purchase_events"][:, 0]
    facts["repeated_events"] = only_all.copy()
    facts["repeated_events"][:, 0] = 0
    later = np.r_[per_of_day[30:], np.full(30, -1)][orders["day"]]
    within = (orders["refund_day"] >= 0) & (orders["refund_day"] - orders["day"] <= 30)
    facts["cohort_orders"] = overall(later, np.ones(len(orders)))
    facts["cohort_refunded"] = overall(later, within)
    young = table["first_day"].values < 30
    facts["cohort_orders"][young] = np.nan
    facts["cohort_refunded"][young] = np.nan

    row_vp = np.repeat(np.arange(len(per)), span)
    live = vd["pages"][idx] > 0
    s_vp = np.repeat(row_vp, 3)[live.ravel()]
    s_dims = [d[s_vp] for d in dims]
    medians = dict(
        order_value=_median(o_per, o_dims, o["gross"].values / 100, n),
        visitor_pages=_median(per, dims, pages, n),
        visitor_items=_median(per, dims, items, n),
        session_pages=_median(per[s_vp], s_dims, vd["pages"][idx][live], n),
        session_seconds=_median(per[s_vp], s_dims, vd["seconds"][idx][live], n))
    return facts, medians, table
