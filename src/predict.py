"""Score orders with locally trained pipelines and calibration radii."""
import argparse
import joblib
from pathlib import Path

import pandas as pd

from .model import PREP, columns, estimate


def batch(orders, known, bundles=None):
    missing = set(columns(known)) - set(orders.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if known and orders[PREP].isna().any():
        raise ValueError("Use the default scenario if preparation time is unknown")
    if bundles is None:
        bundles = joblib.load(Path("reports/eta.joblib"))
    result = estimate(bundles[known], orders, known)
    return orders.join(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("orders")
    parser.add_argument("--known-prep", action="store_true")
    args = parser.parse_args()
    print(batch(pd.read_csv(args.orders), args.known_prep).to_csv(
        index=False, float_format="%.2f"), end="")
