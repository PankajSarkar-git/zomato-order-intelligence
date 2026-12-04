from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load Raw and Processed Data
# --------------------------------------------------

raw_df = pd.read_csv(
    DATA_DIR / "orders.csv",
    keep_default_na=False,
    na_values=[""],
)

cleaned_df = pd.read_csv(DATA_DIR / "train.csv")
imputed_df = pd.read_csv(DATA_DIR / "train_imputed.csv")

missing_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


# --------------------------------------------------
# 2. Accuracy Analysis
# --------------------------------------------------

duplicate_mask = raw_df.duplicated()

zero_items_mask = pd.to_numeric(raw_df["items"], errors="coerce") == 0

negative_distance_mask = pd.to_numeric(raw_df["distance_km"], errors="coerce") < 0

duplicate_rows = int(duplicate_mask.sum())
zero_items = int(zero_items_mask.sum())
negative_distance = int(negative_distance_mask.sum())

accuracy_affected = int(
    (duplicate_mask | zero_items_mask | negative_distance_mask).sum()
)


# --------------------------------------------------
# 3. Completeness Analysis
# --------------------------------------------------

raw_missing_cells = int(raw_df[missing_columns].isna().sum().sum())

weather_na_mask = raw_df["weather"].astype(str).str.strip().str.upper().eq("NA")

raw_weather_na = int(weather_na_mask.sum())

missing_mask = raw_df[missing_columns].isna().any(axis=1)

completeness_affected = int((missing_mask | weather_na_mask).sum())

cleaned_missing_cells = int(cleaned_df[missing_columns].isna().sum().sum())

imputed_missing_cells = int(imputed_df[missing_columns].isna().sum().sum())


# --------------------------------------------------
# 4. Consistency Analysis
# --------------------------------------------------

raw_city_values = int(raw_df["city"].nunique())

cleaned_city_values = int(cleaned_df["city"].nunique())

bangalore_mask = raw_df["city"].astype(str).str.strip().str.lower().eq("bangalore")

text_order_value_mask = (
    raw_df["order_value_inr"].astype(str).str.contains("INR", case=False, na=False)
)

bangalore_rows = int(bangalore_mask.sum())
text_order_values = int(text_order_value_mask.sum())

consistency_affected = int((bangalore_mask | text_order_value_mask).sum())


# --------------------------------------------------
# 5. Timeliness Analysis
# --------------------------------------------------

parsed_timestamps = pd.to_datetime(
    cleaned_df["order_ts"],
    errors="coerce",
)

invalid_timestamps = int(parsed_timestamps.isna().sum())

date_min = pd.Timestamp("2026-01-01 00:00")
date_max = pd.Timestamp("2026-04-30 23:59")

outside_date_range_mask = parsed_timestamps.notna() & (
    (parsed_timestamps < date_min) | (parsed_timestamps > date_max)
)

outside_date_range = int(outside_date_range_mask.sum())

timeliness_affected = invalid_timestamps + outside_date_range


# --------------------------------------------------
# 6. Build Four Data Quality Dimensions
# --------------------------------------------------

quality_rows = [
    {
        "dimension": "Accuracy",
        "defect": (
            f"{duplicate_rows} duplicate rows, "
            f"{zero_items} zero-item rows, "
            f"{negative_distance} negative-distance rows"
        ),
        "affected_rows": accuracy_affected,
        "cleaning_action": ("Removed exact duplicates and impossible records"),
    },
    {
        "dimension": "Completeness",
        "defect": (
            f"{raw_missing_cells} missing cells and "
            f"{raw_weather_na} weather values marked NA"
        ),
        "affected_rows": completeness_affected,
        "cleaning_action": (
            "Preserved missing values during cleaning; "
            "imputed using training-set median and weather mode"
        ),
    },
    {
        "dimension": "Consistency",
        "defect": (
            f"{raw_city_values} raw city variations, "
            f"{bangalore_rows} Bangalore rows, "
            f"{text_order_values} INR text-formatted values"
        ),
        "affected_rows": consistency_affected,
        "cleaning_action": (
            "Standardized city names and converted INR values to numeric"
        ),
    },
    {
        "dimension": "Timeliness",
        "defect": (
            f"{invalid_timestamps} invalid timestamps and "
            f"{outside_date_range} timestamps outside expected date range"
        ),
        "affected_rows": timeliness_affected,
        "cleaning_action": (
            "Parsed timestamps using the two specified date formats "
            "and validated the expected date range"
        ),
    },
]

quality_df = pd.DataFrame(quality_rows)


# --------------------------------------------------
# 7. Save CSV Report
# --------------------------------------------------

quality_df.to_csv(
    OUTPUT_DIR / "data_quality_report.csv",
    index=False,
)


# --------------------------------------------------
# 8. Save Markdown Report
# --------------------------------------------------

report_path = REPORT_DIR / "partA_data_quality.md"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("# Part A - Data Quality Report\n\n")

    file.write(
        "This report evaluates the dataset across four data quality "
        "dimensions. Affected rows represent distinct records containing "
        "at least one issue within each dimension.\n\n"
    )

    file.write(quality_df.to_markdown(index=False))

    file.write("\n\n## Validation Summary\n\n")

    file.write(f"- Raw rows: {len(raw_df):,}\n")

    file.write(f"- Cleaned training rows: {len(cleaned_df):,}\n")

    file.write(f"- Missing cells before imputation: " f"{cleaned_missing_cells:,}\n")

    file.write(f"- Missing cells after imputation: " f"{imputed_missing_cells:,}\n")

    file.write(f"- Unique cities after cleaning: {cleaned_city_values}\n")

    file.write(f"- Invalid timestamps after cleaning: " f"{invalid_timestamps}\n")

    file.write(f"- Timestamps outside expected range: " f"{outside_date_range}\n")


# --------------------------------------------------
# 9. Print Results
# --------------------------------------------------

print("\nDATA QUALITY REPORT")

print(quality_df.to_string(index=False))

print("\nVALIDATION SUMMARY")

print(f"Raw rows: {len(raw_df):,}")

print(f"Cleaned training rows: {len(cleaned_df):,}")

print(f"Missing cells before imputation: {cleaned_missing_cells:,}")

print(f"Missing cells after imputation: {imputed_missing_cells:,}")

print(f"Unique cities after cleaning: {cleaned_city_values}")

print(f"Invalid timestamps: {invalid_timestamps}")

print(f"Outside date range: {outside_date_range}")

print("\nREPORTS SAVED")

print(OUTPUT_DIR / "data_quality_report.csv")

print(report_path)

print("\nDATA QUALITY ANALYSIS COMPLETED SUCCESSFULLY.")
