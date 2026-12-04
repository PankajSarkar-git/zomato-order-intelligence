from pathlib import Path

import numpy as np
import pandas as pd

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

# Load merged training dataset
df = pd.read_csv(DATA_DIR / "train_merged.csv")

# Load Pandas aggregation results
city_late_pandas = pd.read_csv(OUTPUT_DIR / "city_late_summary.csv")

# Convert required columns into NumPy arrays
cities = df["city"].to_numpy()
weather = df["weather"].to_numpy()
delivery_times = df["delivery_time_min"].to_numpy(dtype=float)

# Get unique city and weather categories
city_names = np.sort(np.unique(cities))
weather_names = np.sort(np.unique(weather))

# 1. Calculate city-wise percentage using NumPy masks
numpy_city_percentages = []

for city in city_names:
    city_mask = cities == city

    late_mask = delivery_times > 60

    total_orders = np.sum(city_mask)
    late_orders = np.sum(city_mask & late_mask)

    percentage = (late_orders / total_orders) * 100

    numpy_city_percentages.append(percentage)

# Compare Pandas and NumPy results
pandas_percentages = (
    city_late_pandas.set_index("city")
    .loc[city_names, "percentage_over_60"]
    .to_numpy(dtype=float)
)

numpy_city_percentages = np.array(numpy_city_percentages)

city_difference = np.abs(pandas_percentages - numpy_city_percentages)

# 2. Create 5 x 3 city/weather matrix
city_weather_matrix = np.zeros(
    (len(city_names), len(weather_names)),
    dtype=int,
)

for i, city in enumerate(city_names):
    for j, condition in enumerate(weather_names):
        mask = (cities == city) & (weather == condition)
        city_weather_matrix[i, j] = np.sum(mask)

# Verify matrix total
assert city_weather_matrix.sum() == len(df)

# 3. Display results
matrix_df = pd.DataFrame(
    city_weather_matrix,
    index=city_names,
    columns=weather_names,
)

print("\nNumPy City-wise Late Delivery Percentages:")

for city, percentage in zip(city_names, numpy_city_percentages):
    print(f"{city}: {percentage:.6f}%")

print("\n5 x 3 City/Weather Order Count Matrix:")
print(matrix_df)

print("\nPandas vs NumPy Comparison:")
print(f"Maximum absolute difference: {city_difference.max():.10f}")

# Verify numerical agreement
assert np.allclose(
    pandas_percentages,
    numpy_city_percentages,
    atol=1e-6,
), "Pandas and NumPy city percentages do not match!"

# Save matrix
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

matrix_df.to_csv(OUTPUT_DIR / "city_weather_matrix.csv")

print("\nAll NumPy verification checks passed!")
print("Saved: outputs/city_weather_matrix.csv")
