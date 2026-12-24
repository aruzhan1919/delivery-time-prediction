import joblib
"""Compare two information scenarios on identical order partitions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .model import calibrate, TARGET, predict, select, split


def metrics(df):
    error = df.eta - df[TARGET]
    return dict(n=len(df), mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()),
                r2=r2_score(df[TARGET], df.eta) if len(df) > 1 else np.nan,
                bias=error.mean(), p90_abs=error.abs().quantile(.9),
                within_10=(error.abs() <= 10).mean(),
                coverage=df[TARGET].between(df.lower, df.upper).mean(),
                avg_width=(df.upper - df.lower).mean())


def run(data, cfg, out):
    fit, cal, test = split(data, cfg)
    bundles = {}
    comparisons, diagnostics, predictions = [], [], []
    for known, label in [(False, "without_prep"), (True, "with_prep")]:
        cv = select(fit, known, cfg)
        bundles[known] = calibrate(fit, cal, known, cv.model.iloc[0], cfg)
        comparisons.append(cv.assign(scenario=label))
        for name in dict.fromkeys([cv.model.iloc[0], "median"]):
            result = predict(fit, cal, test, known, name, cfg)
            result = result.join(test[["Order_ID", TARGET, "Traffic_Level",
                                       "Weather", "Distance_km"]])
            result["distance"] = pd.cut(result.Distance_km, [0, 5, 10, 15, np.inf],
                                        labels=["0-5", "5-10", "10-15", "15+"])
            predictions.append(result.assign(scenario=label, model=name))
            for key in [None, "Traffic_Level", "Weather", "distance"]:
                groups = result.groupby(key, observed=True, dropna=False) if key else [("all", result)]
                for value, group in groups:
                    diagnostics.append(dict(scenario=label, model=name, feature=key or "overall",
                                            segment=str(value) if pd.notna(value) else "missing",
                                            **metrics(group)))
    out.mkdir(exist_ok=True, parents=True)
    joblib.dump(bundles, out / "eta.joblib")
    summary = pd.DataFrame(diagnostics)
    tables = {"validation": pd.concat(comparisons), "errors": summary,
              "test_predictions": pd.concat(predictions),
              "overall": summary[summary.feature == "overall"]}
    for key, table in tables.items():
        table.to_csv(out / f"{key}.csv", index=False, float_format="%.6f")
    print(tables["validation"].to_string(index=False))
    print(tables["overall"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(pd.read_csv("Food_Delivery_Times.csv"),
        json.loads(Path("configs/eta.json").read_text()), args.out)
