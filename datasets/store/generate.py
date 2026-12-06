from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).parent
CHANNELS = ["organic_search", "paid_search", "paid_social", "email", "direct", "referral"]
DEVICES = ["mobile", "desktop", "tablet"]
CATEGORIES = ["kitchen", "bedding", "lighting", "decor", "storage"]
VIEW, CART, CHECKOUT, SHIP, PAY, BUY = range(6)

NEW_MIX = np.array([0.34, 0.18, 0.14, 0.06, 0.20, 0.08])
RETURN_MIX = np.array([0.20, 0.05, 0.05, 0.35, 0.30, 0.05])
DEVICE_BY_CHANNEL = np.array([
    [0.60, 0.35, 0.05], [0.58, 0.37, 0.05], [0.82, 0.14, 0.04],
    [0.62, 0.33, 0.05], [0.50, 0.44, 0.06], [0.55, 0.40, 0.05],
])
CHANNEL_Q = np.array([0.0, -0.05, -0.45, 0.45, 0.15, 0.05])
DEVICE_Q = np.array([-0.15, 0.25, 0.0])
RETURN_Q = 0.35
STEP_WEIGHT = np.array([0.5, 1.0, 0.6, 0.3, 0.3, 0.4])
STEP_BASE = np.array([0.17, -1.78, -0.16, 1.66, 1.91, 1.29])
WEEKDAY = np.array([1.00, 1.02, 1.00, 0.98, 0.95, 0.90, 0.93])
HOURS = np.array([1, 1, 1, 1, 1, 2, 3, 5, 6, 7, 7, 7, 8, 7, 7, 7, 7, 8, 9, 10, 10, 8, 5, 3], float)
REFUND_BY_CATEGORY = np.array([0.08, 0.11, 0.10, 0.07, 0.06])

PLANTED = [
    dict(n=8, type="spike_day", kind="abrupt", lag=0, start="2025-03-11", end="2025-03-11", metric="visitors", segment="channel:referral", size="visitors x3"),
    dict(n=2, type="bot_traffic", kind="abrupt", lag=0, start="2025-08-19", end="2025-08-20", metric="visitors", segment="channel:direct", size="+2500 visitors a day"),
    dict(n=6, type="price_increase", kind="sustained", lag=0, start="2025-09-02", end="", metric="average_item_price", segment="all", size="+8%, permanent"),
    dict(n=4, type="tracking_drop", kind="abrupt", lag=0, start="2026-01-21", end="2026-01-21", metric="add_to_cart_rate", segment="all", size="add_to_cart events lost 9AM-3PM"),
    dict(n=12, type="missing_day", kind="gap", lag=0, start="2026-02-17", end="2026-02-17", metric="*", segment="all", size="no data"),
    dict(n=1, type="payment_failure", kind="abrupt", lag=0, start="2026-03-10", end="2026-03-12", metric="purchase_rate", segment="device:mobile", size="mobile purchase odds x0.35"),
    dict(n=7, type="channel_off", kind="abrupt", lag=0, start="2026-04-22", end="2026-04-22", metric="visitors", segment="channel:paid_search", size="paid search off"),
    dict(n=10, type="bad_batch", kind="sustained", lag=45, start="2026-05-04", end="2026-05-17", metric="refund_rate", segment="all", size="kitchen refund odds x4"),
    dict(n=3, type="sale", kind="known", lag=0, start="2026-06-18", end="2026-06-21", metric="conversion_rate", segment="all", size="known event"),
    dict(n=11, type="large_orders", kind="abrupt", lag=0, start="2026-07-14", end="2026-07-14", metric="average_order_value", segment="all", size="4 bulk orders"),
    dict(n=5, type="slow_slide", kind="sustained", lag=0, start="2026-09-01", end="2026-09-30", metric="add_to_cart_rate", segment="all", size="-0.5% a day, compounding"),
]


@dataclass
class Config:
    seed: int = 7
    start: str = "2023-11-01"
    end: str = "2026-10-31"
    burn_in: int = 60
    base_new: float = 2450.0
    growth_per_month: float = 0.015
    products: int = 400
    event_days: int = 14


def _logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def _day_index(text, start):
    return int((np.datetime64(text) - start) / np.timedelta64(1, "D"))


def simulate(cfg=Config()):
    rng = np.random.default_rng(cfg.seed)
    start, end = np.datetime64(cfg.start), np.datetime64(cfg.end)
    n_days = int((end - start) / np.timedelta64(1, "D")) + 1
    dates = start + np.arange(n_days)

    price = np.round(rng.lognormal(3.87, 0.65, cfg.products), 2)
    category = rng.integers(0, len(CATEGORIES), cfg.products)
    popularity = rng.lognormal(0, 0.8, cfg.products)
    popularity /= popularity.sum()
    pricey = np.argsort(price)[-cfg.products // 10:]

    known = yaml.safe_load((HERE / "known_events.yml").read_text())
    kind = {}
    for event in known:
        for t in range(_day_index(event["start"], start), _day_index(event["end"], start) + 1):
            kind[t] = event["kind"]
    planted = {p["type"]: p for p in PLANTED}

    def span(name):
        p = planted[name]
        a = _day_index(p["start"], start)
        return a, (_day_index(p["end"], start) if p["end"] else n_days - 1)

    cap = 1 << 20
    home = np.zeros(cap, np.int8)
    main_device = np.zeros(cap, np.int8)
    first_seen = np.zeros(cap, np.int32)
    visits = np.zeros(cap, np.int16)
    bought = np.zeros(cap, bool)
    next_id = 0
    scheduled = {}
    calendar = pd.date_range(start - np.timedelta64(cfg.burn_in, "D"), end)
    rows, order_rows, unit_rows, campaigns = [], [], [], []
    next_order = 1
    hour_p = HOURS / HOURS.sum()

    for t in range(-cfg.burn_in, n_days):
        day = calendar[t + cfg.burn_in]
        weekday, month, dom = day.weekday(), day.month, day.day
        k = kind.get(t)
        season = 1 + 0.06 * np.cos(2 * np.pi * (day.dayofyear - 335) / 365)
        if (month == 11 and dom >= 20) or (month == 12 and dom <= 23):
            season *= 1.12
        traffic = {"black_friday": 1.8, "sale": 1.2, "holiday_dip": 0.55}.get(k, 1.0)
        convert = {"black_friday": 0.35, "sale": 0.28}.get(k, 0.0)
        price_mult = {"black_friday": 0.80, "sale": 0.85}.get(k, 1.0)
        promo_p = {"black_friday": 0.50, "sale": 0.45}.get(k, 0.12)
        campaign = rng.random() < 0.05
        mix = NEW_MIX.copy()
        if campaign:
            mix[1:3] *= 1.6
            if t >= 0:
                campaigns.append(str(day.date()))
        volume = traffic * mix.sum()
        if t == span("spike_day")[0]:
            mix[5] += 2.0
            volume *= mix.sum() / (mix.sum() - 2.0)
        paid_off = t == span("channel_off")[0]
        if paid_off:
            volume *= 1 - mix[1] / mix.sum()
            mix[1] = 0
        mix /= mix.sum()
        lam = cfg.base_new * (1 + cfg.growth_per_month) ** (t / 30.44) * WEEKDAY[weekday] * season * volume
        n_new = rng.poisson(lam * rng.lognormal(0, 0.05))
        a, b = span("bot_traffic")
        n_bots = rng.poisson(2500) if a <= t <= b else 0

        if next_id + n_new + n_bots > cap:
            cap *= 2
            home, main_device, first_seen, visits, bought = (
                np.concatenate([x, np.zeros(len(x), x.dtype)]) for x in (home, main_device, first_seen, visits, bought))
        new_ids = np.arange(next_id, next_id + n_new + n_bots)
        next_id += n_new + n_bots
        ch_new = rng.choice(6, n_new, p=mix)
        u = rng.random(n_new)
        dev_new = (u[:, None] > DEVICE_BY_CHANNEL[ch_new].cumsum(1)).sum(1).clip(0, 2)
        home[new_ids] = np.concatenate([ch_new, np.full(n_bots, 4)])
        main_device[new_ids] = np.concatenate([dev_new, np.full(n_bots, 1)])
        first_seen[new_ids] = t
        back = np.concatenate(scheduled.pop(t, [np.zeros(0, np.int64)]))
        ids = np.concatenate([new_ids, back]).astype(np.int64)
        n = len(ids)
        is_new = np.arange(n) < n_new + n_bots
        bot = (np.arange(n) >= n_new) & is_new
        stay = rng.random(n) < 0.5
        other = rng.choice(6, n, p=RETURN_MIX)
        ch = np.where(is_new | stay, home[ids], other).astype(np.int8)
        if paid_off:
            ch[ch == 1] = 0
        dev = np.where(is_new | (rng.random(n) < 0.85), main_device[ids], rng.choice(3, n, p=[0.6, 0.35, 0.05])).astype(np.int8)
        hour = rng.choice(24, n, p=hour_p).astype(np.int8)

        searches = np.where(rng.random(n) < 0.22, 1 + rng.poisson(0.5, n), 0)
        zero = rng.binomial(searches, 0.07)
        found = (searches > 0) & (zero < searches)
        q = CHANNEL_Q[ch] + DEVICE_Q[dev] + RETURN_Q * ~is_new
        logit = STEP_BASE + np.outer(q, STEP_WEIGHT) + rng.normal(0, 0.04, 6)
        logit[:, VIEW] += 0.5 * found - 0.3 * ((searches > 0) & ~found)
        logit[:, [VIEW, CART, CHECKOUT, BUY]] += convert * np.array([0.3, 1.0, 0.4, 0.3])
        p = _logistic(logit)
        a, b = span("slow_slide")
        if a <= t <= b:
            p[:, CART] *= 0.995 ** (t - a + 1)
        a, b = span("payment_failure")
        if a <= t <= b:
            p[dev == 0, BUY] *= 0.35
        passed = rng.random((n, 6)) < p
        passed[bot] = False
        depth = np.cumprod(passed, 1).sum(1)
        seen = np.arange(6)[None, :] < depth[:, None]
        observed = seen.copy()
        if t == span("tracking_drop")[0]:
            observed[(hour >= 9) & (hour < 15), CART] = False
        mask = (observed << np.arange(6)).sum(1).astype(np.int8)

        sessions = 1 + np.minimum(rng.poisson(0.22 + 0.2 * ~is_new), 2)
        sessions[bot] = 1
        items = np.where(depth >= 1, 1 + np.minimum(rng.lognormal(0.3, 1.0, n).astype(int), 39), 0)
        extra = rng.poisson(0.8, n)
        extra[bot] = 0
        pages = np.zeros((n, 3), np.int16)
        pages[:, 0] = 1 + items + extra + np.clip(depth - 1, 0, 4)
        later = 1 + rng.poisson(1.0, (n, 2))
        pages[:, 1:] = np.where(np.arange(1, 3)[None, :] < sessions[:, None], later, 0)
        pace = rng.lognormal(np.log(35), 0.6, (n, 3))
        seconds = np.where(pages > 0, np.minimum(pages * pace, 7200), 0).astype(np.int16)
        removed = (depth >= 2) & (rng.random(n) < 0.18)
        promo_try = (depth >= 3) & (rng.random(n) < promo_p)
        promo_ok = promo_try & (rng.random(n) >= 0.08)
        buyer = depth == 6
        n_orders = np.where(buyer, 1 + (rng.random(n) < 0.04), 0).astype(np.int8)

        if buyer.any():
            who = np.repeat(np.flatnonzero(buyer), n_orders[buyer])
            first = np.r_[True, who[1:] != who[:-1]]
            units = 1 + rng.poisson(0.6, len(who))
            bulk = np.zeros(len(who), bool)
            if t == span("large_orders")[0]:
                bulk[:4] = True
                units[:4] = rng.integers(12, 18, bulk.sum())
            line = np.repeat(np.arange(len(who)), units)
            product = rng.choice(cfg.products, len(line), p=popularity)
            product[bulk[line]] = rng.choice(pricey, int(bulk[line].sum()))
            level = 1.08 if t >= span("price_increase")[0] else 1.0
            cents = np.round(price[product] * level * price_mult * 100).astype(np.int64)
            gross = np.bincount(line, cents, len(who)).astype(np.int64)
            rate = rng.uniform(0.10, 0.20, len(who))
            discount = np.where(promo_ok[who] & first, np.round(gross * rate), 0).astype(np.int64)
            a, b = span("bad_batch")
            lead = category[product[np.r_[0, units.cumsum()[:-1]]]]
            refund_p = REFUND_BY_CATEGORY[lead] * np.where((a <= t <= b) & (lead == 0), 4.0, 1.0)
            refunded = rng.random(len(who)) < refund_p
            delay = 3 + rng.exponential(12, len(who)).astype(int)
            minute = rng.integers(0, 60, len(who))
            if t >= 0:
                oid = next_order + np.arange(len(who))
                next_order += len(who)
                order_rows.append(pd.DataFrame(dict(
                    order_id=oid, visitor_id=ids[who], day=t, hour=hour[who], minute=minute, units=units,
                    gross=gross, discount=discount, shipping=np.where(gross < 5000, 600, 0),
                    promo=discount > 0, first_order=first & ~bought[ids[who]],
                    refund_day=np.where(refunded, t + delay, -1))))
                unit_rows.append(pd.DataFrame(dict(order_id=oid[line], product_id=product, cents=cents)))
            bought[ids[buyer]] = True

        visits[ids] += 1
        back_p = np.clip(0.30 * 0.92 ** visits[ids] + 0.22 * bought[ids], 0, 0.75)
        returns = (rng.random(n) < back_p) & ~bot
        gap = 1 + rng.exponential(9, n).astype(int)
        when = t + gap
        for target in np.unique(when[returns & (when < n_days)]):
            scheduled.setdefault(int(target), []).append(ids[returns & (when == target)])

        if t >= 0:
            rows.append(dict(
                day=np.full(n, t, np.int16), visitor_id=ids.astype(np.int32), channel=ch, device=dev,
                is_new=is_new, bot=bot, mask=mask, depth=depth.astype(np.int8), sessions=sessions.astype(np.int8),
                pages=pages, seconds=seconds, items=items.astype(np.int16), searches=searches.astype(np.int8),
                zero=zero.astype(np.int8), removed=removed, promo_try=promo_try, promo_ok=promo_ok, hour=hour,
                n_orders=n_orders))

    vd = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    orders = pd.concat(order_rows, ignore_index=True)
    units = pd.concat(unit_rows, ignore_index=True)
    truth = dict(
        visitors=np.bincount(vd["day"], minlength=n_days),
        orders=np.bincount(orders["day"], minlength=n_days),
        gross=np.bincount(orders["day"], orders["gross"], n_days) / 100)

    gone = span("missing_day")[0]
    keep = vd["day"] != gone
    vd = {key: value[keep] for key, value in vd.items()}
    units = units[units["order_id"].isin(orders.loc[orders["day"] != gone, "order_id"])]
    orders = orders[orders["day"] != gone].reset_index(drop=True)
    for name in truth:
        truth[name] = np.where(np.arange(n_days) == gone, 0, truth[name])

    items = units.groupby(["order_id", "product_id"], as_index=False).agg(qty=("cents", "size"), unit_price=("cents", "first"))
    items["category"] = np.array(CATEGORIES)[category[items["product_id"]]]
    refunds = orders[(orders["refund_day"] >= 0) & (orders["refund_day"] < n_days)]
    refunds = pd.DataFrame(dict(
        refund_id=np.arange(1, len(refunds) + 1), order_id=refunds["order_id"].values, day=refunds["refund_day"].values,
        order_day=refunds["day"].values, amount=(refunds["gross"] - refunds["discount"]).values))
    products = pd.DataFrame(dict(product_id=np.arange(cfg.products), category=np.array(CATEGORIES)[category], price=price))
    visitors = pd.DataFrame(dict(
        visitor_id=np.arange(next_id), first_seen=first_seen[:next_id],
        home_channel=home[:next_id], main_device=main_device[:next_id]))
    extra = [dict(n=0, type="campaign", kind="abrupt", lag=0, start=d, end=d, metric="visitors", segment="channel:paid_search",
                  size="paid channels x1.6") for d in campaigns]
    labels = pd.DataFrame(PLANTED + extra).sort_values(["start", "n"]).reset_index(drop=True)
    labels["end"] = labels["end"].replace("", cfg.end)
    return dict(cfg=cfg, dates=dates, missing=[gone] if 0 <= gone < n_days else [], vd=vd, orders=orders, order_items=items, refunds=refunds,
                products=products, visitors=visitors, labels=labels, known_events=known, truth=truth)
