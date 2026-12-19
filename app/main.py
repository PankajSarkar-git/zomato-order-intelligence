from datetime import datetime
from pathlib import Path
import json
import logging
import sys
import time

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.monitoring import log_prediction, get_monitoring_summary
from src.features.build_features import build_features

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"

ETA_MODEL_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODELS_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"


# --------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("zomato_api")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="API for ETA prediction and cancellation risk assessment.",
    version="1.0.0",
)


# --------------------------------------------------
# REQUEST LOGGING MIDDLEWARE
# --------------------------------------------------


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration = (time.perf_counter() - start_time) * 1000

        logger.info(
            "%s %s | Status: %s | Duration: %.2f ms",
            request.method,
            request.url.path,
            response.status_code,
            duration,
        )

        return response

    except Exception:
        duration = (time.perf_counter() - start_time) * 1000

        logger.exception(
            "%s %s | Failed | Duration: %.2f ms",
            request.method,
            request.url.path,
            duration,
        )

        raise


# --------------------------------------------------
# LOAD MODELS AND CONFIGURATION
# --------------------------------------------------

try:
    eta_model = joblib.load(ETA_MODEL_PATH)
    cancellation_model = joblib.load(CANCEL_MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    CANCEL_THRESHOLD = float(threshold_config["selected_threshold"])

    restaurants = pd.read_csv(RESTAURANTS_PATH)

    VALID_RESTAURANT_IDS = set(restaurants["restaurant_id"].astype(int))

    logger.info("ETA model loaded successfully.")
    logger.info("Cancellation model loaded successfully.")
    logger.info("Cancellation threshold: %.2f", CANCEL_THRESHOLD)

except Exception as error:
    logger.exception("Failed to load API resources.")
    raise RuntimeError(f"Failed to load API resources: {error}") from error


# --------------------------------------------------
# REQUEST SCHEMA
# --------------------------------------------------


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


# --------------------------------------------------
# PREPARE MODEL INPUT
# --------------------------------------------------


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


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------


@app.get("/")
def root():
    return {
        "success": True,
        "message": "Zomato Order Intelligence API is running.",
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "zomato-order-intelligence",
    }


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------


@app.get("/models/status")
def model_status():
    return {
        "eta_model": "loaded",
        "cancellation_model": "loaded",
        "cancellation_threshold": CANCEL_THRESHOLD,
    }


# --------------------------------------------------
# PREDICTION MONITORING SUMMARY
# --------------------------------------------------


@app.get("/monitoring/summary")
def monitoring_summary():
    try:
        return {
            "success": True,
            "monitoring": get_monitoring_summary(),
        }

    except Exception as error:
        logger.exception("Monitoring summary failed.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve monitoring summary.",
        ) from error


# --------------------------------------------------
# ETA PREDICTION
# --------------------------------------------------


@app.post("/predict/eta")
def predict_eta(order: OrderRequest):

    try:
        input_data = prepare_input(order)

        prediction = float(eta_model.predict(input_data)[0])

        prediction = max(0.0, prediction)

        # Save prediction monitoring record
        log_prediction(
            endpoint="/predict/eta",
            restaurant_id=order.restaurant_id,
            city=order.city,
            prediction=prediction,
            unit="minutes",
        )

        logger.info(
            "ETA prediction generated: %.2f minutes",
            prediction,
        )

        return {
            "success": True,
            "predicted_delivery_time_min": round(prediction, 2),
            "unit": "minutes",
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("ETA prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=f"ETA prediction failed: {str(error)}",
        ) from error


# --------------------------------------------------
# CANCELLATION PREDICTION
# --------------------------------------------------


@app.post("/predict/cancellation")
def predict_cancellation(order: OrderRequest):

    try:
        input_data = prepare_input(order)

        probability = float(cancellation_model.predict_proba(input_data)[0][1])

        is_high_risk = probability >= CANCEL_THRESHOLD

        risk_level = "high" if is_high_risk else "low"

        # Save prediction monitoring record
        log_prediction(
            endpoint="/predict/cancellation",
            restaurant_id=order.restaurant_id,
            city=order.city,
            prediction=probability,
            unit="probability",
            risk_level=risk_level,
        )

        logger.info(
            "Cancellation prediction: %.4f | Risk: %s",
            probability,
            risk_level,
        )

        return {
            "success": True,
            "cancellation_probability": round(probability, 4),
            "cancellation_risk": risk_level,
            "threshold": CANCEL_THRESHOLD,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("Cancellation prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Cancellation prediction failed: {str(error)}",
        ) from error
