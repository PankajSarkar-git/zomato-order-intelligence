from pathlib import Path

import pandas as pd

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load merged training dataset
df = pd.read_csv(DATA_DIR / "train_merged.csv")

# 1. City-wise aggregation
city_summary = (
    df.groupby("city")
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    .reset_index()
)

city_summary["cancellation_rate"] *= 100

print("\nCity-wise Summary:")
print(city_summary.round(2).to_string(index=False))

# 2. Weather-wise aggregation
weather_summary = (
    df.groupby("weather")
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    .reset_index()
)

weather_summary["cancellation_rate"] *= 100

print("\nWeather-wise Summary:")
print(weather_summary.round(2).to_string(index=False))

# 3. Percentage of deliveries taking more than 60 minutes per city
city_late_summary = (
    df.assign(delivery_over_60=df["delivery_time_min"] > 60)
    .groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        orders_over_60=("delivery_over_60", "sum"),
        percentage_over_60=("delivery_over_60", "mean"),
    )
    .reset_index()
)

city_late_summary["percentage_over_60"] *= 100

print("\nCity-wise Deliveries Over 60 Minutes:")
print(city_late_summary.round(2).to_string(index=False))

# Save aggregation results
city_summary.to_csv(OUTPUT_DIR / "city_summary.csv", index=False)
weather_summary.to_csv(OUTPUT_DIR / "weather_summary.csv", index=False)
city_late_summary.to_csv(OUTPUT_DIR / "city_late_summary.csv", index=False)

print("\nAggregation completed successfully!")
print("Files saved in outputs/:")
print("- city_summary.csv")
print("- weather_summary.csv")
print("- city_late_summary.csv")
