"""Serve the same calibrated models as the batch CLI."""
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .predict import batch


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    Distance_km: float = Field(gt=0)
    Weather: str
    Traffic_Level: str
    Time_of_Day: str
    Vehicle_Type: str
    Courier_Experience_yrs: float | None = Field(default=None, ge=0)
    Preparation_Time_min: float | None = Field(default=None, ge=0)


@asynccontextmanager
async def lifespan(app):
    app.state.models = joblib.load("reports/eta.joblib")
    yield


app = FastAPI(title="Delivery ETA in minutes", lifespan=lifespan)


@app.post("/predict")
def predict(order: Order):
    known = order.Preparation_Time_min is not None
    frame = pd.DataFrame([order.model_dump()])
    row = batch(frame, known, app.state.models).iloc[0]
    return {"known_prep": known, **{k: float(row[k]) for k in ("eta", "lower", "upper")}}
