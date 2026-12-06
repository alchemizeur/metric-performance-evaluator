from pathlib import Path

from datasets.store import Config
from datasets.store import load as load_store

HERE = Path(__file__).parent
DESCRIPTION = "Synthetic tiny online shop: about 100 visitors and 3 orders a day. Same simulator as the store, at small volume, with labeled events for validation."


def load(cfg=None, seed=None):
    cfg = cfg or Config(seed=7 if seed is None else seed, base_new=55.0, growth_per_month=0.008, products=40)
    return load_store(cfg, here=HERE, name="tiny_shop", description=DESCRIPTION)
