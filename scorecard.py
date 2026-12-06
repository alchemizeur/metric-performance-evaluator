import argparse
import importlib
from pathlib import Path

from explainer import scorecard

ROOT = Path(__file__).parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="store")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    parser.add_argument("--label", default="development")
    args = parser.parse_args()
    card = scorecard.run(importlib.import_module(f"datasets.{args.dataset}").load, args.seeds, ROOT / "out" / args.dataset, label=args.label)
    print(ROOT / "out" / args.dataset / "scorecard.md")
