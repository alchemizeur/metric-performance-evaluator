import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).parent.parent
SHOW = [
    ("visitors", "all"), ("orders", "all"), ("gross_revenue", "all"), ("conversion_rate", "all"),
    ("product_view_rate", "all"), ("add_to_cart_rate", "all"), ("purchase_rate", "device:mobile"),
    ("orders_per_buyer", "all"), ("average_order_value", "all"), ("median_order_value", "all"),
    ("average_item_price", "all"), ("refund_rate", "all"), ("visitors", "channel:paid_search"),
    ("visitors", "channel:referral"), ("purchases_missing_a_step", "all"),
]


def main(name="store"):
    folder = ROOT / "out" / name
    labels = {m["id"]: m for m in yaml.safe_load((ROOT / "datasets" / name / "metrics.yml").read_text())}
    series = {}
    for grain, file in (("day", "daily"), ("week", "weekly"), ("month", "monthly")):
        table = pd.read_csv(folder / f"{file}_metrics.csv.gz")
        periods = sorted(table["period"].unique())
        charts = []
        for metric, segment in SHOW:
            rows = table[(table["metric_id"] == metric) & (table["segment"] == segment)].set_index("period")["value"]
            values = [None if pd.isna(v) else round(float(v), 6) for v in rows.reindex(periods)]
            title = labels[metric]["label"] + ("" if segment == "all" else f" · {segment.split(':')[1].replace('_', ' ')}")
            charts.append(dict(title=title, unit=labels[metric]["unit"], values=values))
        series[grain] = dict(periods=periods, charts=charts)
    data = dict(
        series=series,
        planted=pd.read_csv(folder / "planted_changes.csv").to_dict("records"),
        known=pd.read_csv(folder / "known_events.csv").to_dict("records"))
    page = (ROOT / "preview" / "template.html").read_text().replace("__DATA__", json.dumps(data))
    (folder / "preview.html").write_text(page)
    print(folder / "preview.html")


if __name__ == "__main__":
    main(*sys.argv[1:])
