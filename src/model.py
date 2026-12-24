"""Fit all preprocessing inside each training fold."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Delivery_Time_min"
PREP = "Preparation_Time_min"
NUM = ["Distance_km", "Courier_Experience_yrs"]
CAT = ["Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]


def columns(known):
    return NUM + ([PREP] if known else []) + CAT


def split(data, cfg):
    if not data.Order_ID.is_unique or data.Order_ID.isna().any():
        raise ValueError("Order_ID must be unique and present")
    if not np.isfinite(data[TARGET]).all() or (data[TARGET] <= 0).any():
        raise ValueError("Expected positive observed times")
    dev, test = train_test_split(data, test_size=cfg["test_orders"],
                                 random_state=cfg["seed"])
    fit, cal = train_test_split(dev, test_size=cfg["calibration_orders"],
                                random_state=cfg["seed"] + 1)
    return fit, cal, test


def candidate(name, known, seed):
    estimators = {
        "median": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=1.0),
        "forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                                         random_state=seed),
        "boosting": GradientBoostingRegressor(n_estimators=120, max_depth=2,
                                               learning_rate=0.05, random_state=seed),
    }
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    transform = ColumnTransformer([
        ("numeric", numeric, NUM + ([PREP] if known else [])),
        ("categorical", categorical, CAT),
    ])
    return make_pipeline(transform, estimators[name])


def select(fit, known, cfg):
    folds = KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    rows = []
    for name in ("median", "ridge", "forest", "boosting"):
        model = candidate(name, known, cfg["seed"])
        mae = -cross_val_score(model, fit[columns(known)], fit[TARGET], cv=folds,
                               scoring="neg_mean_absolute_error", error_score="raise")
        rows.append(dict(model=name, cv_mae=mae.mean(), fold_sd=mae.std(ddof=1)))
    return pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)


def radius(errors, coverage):
    """Finite-sample split conformal rank for absolute residuals."""
    rank = int(np.ceil((len(errors) + 1) * coverage))
    if not 1 <= rank <= len(errors):
        raise ValueError("Coverage incompatible with calibration size")
    return float(np.sort(np.abs(errors))[rank - 1])


def calibrate(fit, cal, known, name, cfg):
    fields = columns(known)
    model = candidate(name, known, cfg["seed"]).fit(fit[fields], fit[TARGET])
    width = radius(cal[TARGET] - model.predict(cal[fields]), cfg["coverage"])
    return model, width


def estimate(bundle, orders, known):
    model, width = bundle
    point = model.predict(orders[columns(known)])
    return pd.DataFrame({"eta": point, "lower": point - width, "upper": point + width},
                        index=orders.index)


def predict(fit, cal, orders, known, name, cfg):
    return estimate(calibrate(fit, cal, known, name, cfg), orders, known)
