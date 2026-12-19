import csv
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

ROOT_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT_DIR / "logs"
PREDICTION_LOG_PATH = LOG_DIR / "prediction_logs.csv"

LOG_COLUMNS = [
    "timestamp",
    "endpoint",
    "restaurant_id",
    "city",
    "prediction",
    "unit",
    "risk_level",
]

_file_lock = Lock()


def log_prediction(
    endpoint: str,
    restaurant_id: int,
    city: str,
    prediction: float,
    unit: str,
    risk_level: str = "not_applicable",
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "restaurant_id": restaurant_id,
        "city": city,
        "prediction": round(float(prediction), 4),
        "unit": unit,
        "risk_level": risk_level,
    }

    with _file_lock:
        file_exists = PREDICTION_LOG_PATH.exists()

        with PREDICTION_LOG_PATH.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=LOG_COLUMNS,
            )

            if not file_exists:
                writer.writeheader()

            writer.writerow(record)


def get_monitoring_summary() -> dict:
    if not PREDICTION_LOG_PATH.exists():
        return {
            "total_predictions": 0,
            "eta_predictions": 0,
            "cancellation_predictions": 0,
            "high_risk_predictions": 0,
            "low_risk_predictions": 0,
        }

    with _file_lock:
        with PREDICTION_LOG_PATH.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            records = list(csv.DictReader(file))

    eta_count = sum(row["endpoint"] == "/predict/eta" for row in records)

    cancellation_count = sum(
        row["endpoint"] == "/predict/cancellation" for row in records
    )

    high_risk_count = sum(row["risk_level"] == "high" for row in records)

    low_risk_count = sum(row["risk_level"] == "low" for row in records)

    return {
        "total_predictions": len(records),
        "eta_predictions": eta_count,
        "cancellation_predictions": cancellation_count,
        "high_risk_predictions": high_risk_count,
        "low_risk_predictions": low_risk_count,
    }
