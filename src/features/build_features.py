from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RESTAURANTS_PATH = ROOT_DIR / "data" / "restaurants.csv"


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """
    Build leakage-free features using raw order data and restaurant data.
    Restaurant frequency counts must be calculated from training data only.
    """

    data = df.copy()

    # Parse order timestamp
    data["order_ts"] = pd.to_datetime(
        data["order_ts"],
        errors="coerce",
    )

    # Time-based features
    data["hour"] = data["order_ts"].dt.hour
    data["day_of_week"] = data["order_ts"].dt.dayofweek
    data["month"] = data["order_ts"].dt.month

    data["is_weekend"] = (data["day_of_week"] >= 5).astype("int64")

    data["is_peak_hour"] = (data["hour"].between(19, 21)).astype("int64")

    # Cyclical hour encoding
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)

    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    # Restaurant frequency encoding
    data["restaurant_frequency"] = data["restaurant_id"].map(freq_counts).fillna(0)

    # Join restaurant information
    restaurants = pd.read_csv(RESTAURANTS_PATH)

    data = data.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    # Rain indicator and interaction feature
    data["is_rainy"] = (
        data["weather"]
        .astype("string")
        .str.contains("rain", case=False, na=False)
        .astype("int64")
    )

    data["distance_rain_interaction"] = data["distance_km"] * data["is_rainy"]

    # Distance binning
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-np.inf, 2, 5, 10, np.inf],
        labels=["short", "medium", "long", "very_long"],
    ).astype("object")

    # Remove identifiers and target/leakage columns
    data = data.drop(
        columns=[
            "order_id",
            "customer_id",
            "restaurant_id",
            "order_ts",
            "delivery_time_min",
            "cancelled",
            "refund_issued",
            "prep_time_min",
            "rider_load",
            "is_value_outlier",
        ],
        errors="ignore",
    )

    return data
