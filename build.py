import argparse
import importlib
import json
import time
from pathlib import Path

from evaluator import results

ROOT = Path(__file__).parent


def build(name, out=ROOT / "out", full=False):
    began = time.time()
    data = importlib.import_module(f"datasets.{name}").load()
    if data["identity_errors"]:
        raise SystemExit(f"tree identities broken: {data['identity_errors'][:5]}")
    folder = Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    grains = dict(day="daily", week="weekly", month="monthly")
    for grain, table in data["tables"].items():
        table.to_csv(folder / f"{grains[grain]}_metrics.csv.gz", index=False, float_format="%.10g")
    data["labels"].to_csv(folder / "planted_changes.csv", index=False)
    data["known_events"].to_csv(folder / "known_events.csv", index=False)
    for key, table in {**data["raw"], **(data["big"] if full else {})}.items():
        table.to_csv(folder / f"{key}.csv.gz", index=False)
    main, parts = results.build(data, data["settings"])
    (folder / "results.json").write_text(json.dumps(main, separators=(",", ":")))
    for grain, by_metric in parts.items():
        (folder / "segments" / grain).mkdir(parents=True, exist_ok=True)
        for metric, segments in by_metric.items():
            (folder / "segments" / grain / f"{metric}.json").write_text(json.dumps(segments, separators=(",", ":")))
    listing = Path(out) / "datasets.json"
    known = [d for d in (json.loads(listing.read_text()) if listing.exists() else []) if d["name"] != name and (Path(__file__).parent / "datasets" / d["name"] / "__init__.py").exists()]
    listing.write_text(json.dumps([*known, dict(name=name, description=data["description"])], indent=1))
    day = data["tables"]["day"]
    print(f"{name}: {day['period'].nunique()} days, {day['metric_id'].nunique()} metrics, "
          f"{len(data['segments'])} segments, {len(data['labels'])} planted changes, "
          f"tree identities exact, {time.time() - began:.0f}s -> {folder}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    found = sorted(p.parent.name for p in (ROOT / "datasets").glob("*/__init__.py"))
    for name in [args.dataset] if args.dataset else ["store"] + [n for n in found if n != "store"]:
        build(name, full=args.full)
