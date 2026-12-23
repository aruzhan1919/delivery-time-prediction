"""Refit the CV-selected model on the original fitting partition for a batch."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .model import PREP, columns, predict, split


def batch(orders, known):
    missing = set(columns(known)) - set(orders.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    if known and orders[PREP].isna().any():
        raise ValueError("Use the default scenario if preparation time is unknown")
    cfg = json.loads(Path("configs/eta.json").read_text())
    fit, cal, _ = split(pd.read_csv("Food_Delivery_Times.csv"), cfg)
    cv = pd.read_csv("reports/validation.csv")
    scenario = "with_prep" if known else "without_prep"
    selected = cv[cv.scenario == scenario].sort_values("cv_mae").iloc[0].model
    result = predict(fit, cal, orders, known, selected, cfg)
    return orders.join(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("orders")
    parser.add_argument("--known-prep", action="store_true")
    args = parser.parse_args()
    print(batch(pd.read_csv(args.orders), args.known_prep).to_csv(
        index=False, float_format="%.2f"), end="")
