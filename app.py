"""Serve the two final AI305 models and their fitted preprocessing."""
from contextlib import asynccontextmanager
import logging
import math
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "models"
NUMERIC_FEATURES = {"Year", "Engine_Size", "Mileage"}
LOGGER = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def load_artifacts(app: FastAPI):
    app.state.models = {}
    for name in ("regression", "classification"):
        artifact = joblib.load(MODEL_DIR / f"{name}.joblib")
        if list(artifact["pipeline"].feature_names_in_) != artifact["features"]:
            raise RuntimeError(f"{name} artifact does not match its feature schema")
        app.state.models[name] = artifact
    LOGGER.info("Loaded price and %s models", app.state.models["classification"]["target"])
    yield
    app.state.models.clear()


app = FastAPI(title="AI305 Saudi Used Cars", lifespan=load_artifacts)


def input_frame(vehicle: dict, features: list[str]) -> pd.DataFrame:
    missing = [key for key in features if key not in vehicle]
    extra = sorted(set(vehicle) - set(features))
    if missing or extra:
        raise HTTPException(422, detail={"missing_fields": missing, "unexpected_fields": extra})

    row = {}
    for key in features:
        value = vehicle[key]
        if key in NUMERIC_FEATURES:
            if type(value) not in (int, float):
                raise HTTPException(422, detail=f"{key} must be a finite number")
            try:
                value = float(value)
            except OverflowError:
                raise HTTPException(422, detail=f"{key} must be a finite number") from None
            if not math.isfinite(value):
                raise HTTPException(422, detail=f"{key} must be a finite number")
            if key == "Year" and (not value.is_integer() or not 1886 <= value <= 2100):
                raise HTTPException(422, detail="Year must be an integer between 1886 and 2100")
            if key == "Engine_Size" and value <= 0:
                raise HTTPException(422, detail="Engine_Size must be positive")
            if key == "Mileage" and value < 0:
                raise HTTPException(422, detail="Mileage cannot be negative")
            row[key] = value
        else:
            if not isinstance(value, str) or not value.strip():
                raise HTTPException(422, detail=f"{key} must be non-empty text")
            row[key] = value.strip()
    return pd.DataFrame([row], columns=features)


@app.post("/predict-price")
def predict_price(vehicle: dict, request: Request):
    artifact = request.app.state.models["regression"]
    frame = input_frame(vehicle, artifact["features"])
    price = float(artifact["pipeline"].predict(frame)[0])
    if not math.isfinite(price):
        raise HTTPException(422, detail="The supplied values are outside the model's numeric range")
    return {"price_sar": round(max(0.0, price), 2), "model": artifact["model"]}


@app.post("/predict-class")
def predict_class(vehicle: dict, request: Request):
    artifact = request.app.state.models["classification"]
    frame = input_frame(vehicle, artifact["features"])
    label = str(artifact["pipeline"].predict(frame)[0])
    return {"target": artifact["target"], "prediction": label, "model": artifact["model"]}
