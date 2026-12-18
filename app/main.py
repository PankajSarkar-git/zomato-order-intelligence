from datetime import datetime
from pathlib import Path
import json
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

# Import before loading saved pipelines
from src.features.build_features import build_features

MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"


app = FastAPI(
    title="Zomato Order Intelligence API",
    description="API for ETA prediction and cancellation risk assessment.",
    version="1.0.0",
)


# Load models and configuration
try:
    eta_model = joblib.load(ETA_MODEL_PATH)
    cancellation_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    CANCEL_THRESHOLD = float(threshold_config["selected_threshold"])

    restaurants = pd.read_csv(RESTAURANTS_PATH)
    VALID_RESTAURANT_IDS = set(restaurants["restaurant_id"].astype(int))

except Exception as error:
    raise RuntimeError(f"Failed to load API resources: {error}") from error


class OrderRequest(BaseModel):
    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(ge=0)
    weather: str = Field(min_length=1)
    payment_mode: str = Field(min_length=1)
    promo_used: int = Field(ge=0, le=1)


def prepare_input(order: OrderRequest) -> pd.DataFrame:
    if order.restaurant_id not in VALID_RESTAURANT_IDS:
        raise HTTPException(
            status_code=400,
            detail="Invalid restaurant_id.",
        )

    return pd.DataFrame(
        [
            {
                "restaurant_id": order.restaurant_id,
                "order_ts": order.order_ts,
                "city": order.city,
                "items": order.items,
                "order_value_inr": order.order_value_inr,
                "distance_km": order.distance_km,
                "weather": order.weather,
                "payment_mode": order.payment_mode,
                "promo_used": order.promo_used,
            }
        ]
    )


@app.get("/")
def root():
    return {
        "success": True,
        "message": "Zomato Order Intelligence API is running.",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "zomato-order-intelligence",
    }


@app.get("/models/status")
def model_status():
    return {
        "eta_model": "loaded",
        "cancellation_model": "loaded",
        "cancellation_threshold": CANCEL_THRESHOLD,
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest):
    try:
        input_data = prepare_input(order)
        prediction = float(eta_model.predict(input_data)[0])

        return {
            "success": True,
            "predicted_delivery_time_min": round(max(0, prediction), 2),
            "unit": "minutes",
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"ETA prediction failed: {str(error)}",
        ) from error


@app.post("/predict/cancellation")
def predict_cancellation(order: OrderRequest):
    try:
        input_data = prepare_input(order)

        probability = float(cancellation_model.predict_proba(input_data)[0][1])

        is_high_risk = probability >= CANCEL_THRESHOLD

        return {
            "success": True,
            "cancellation_probability": round(probability, 4),
            "cancellation_risk": "high" if is_high_risk else "low",
            "threshold": CANCEL_THRESHOLD,
        }

    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Cancellation prediction failed: {str(error)}",
        ) from error
