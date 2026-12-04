# import pandas as pd


# def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Clean the raw Zomato orders dataset.

#     Steps:
#     1. Remove exact duplicates.
#     2. Standardize string values.
#     3. Correct data types.
#     4. Remove impossible values.
#     """

#     df = df.copy()

#     # Step 1: Remove exact duplicate rows
#     df = df.drop_duplicates(keep="first").copy()

#     # Step 2: Standardize strings
#     for column in df.select_dtypes(include=["object"]).columns:
#         df[column] = df[column].str.strip()

#     df["city"] = df["city"].str.title()
#     df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

#     df["weather"] = df["weather"].replace("NA", pd.NA)

#     # Step 3: Correct data types
#     df["order_value_inr"] = (
#         df["order_value_inr"]
#         .astype(str)
#         .str.replace("INR", "", regex=False)
#         .str.replace(",", "", regex=False)
#         .str.strip()
#     )

#     df["order_value_inr"] = pd.to_numeric(df["order_value_inr"], errors="coerce")

#     # Parse both timestamp formats explicitly
#     year_first = pd.to_datetime(
#         df["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce"
#     )

#     day_first = pd.to_datetime(df["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce")

#     df["order_ts"] = year_first.fillna(day_first)

#     # Step 4: Remove impossible values
#     df = df[df["items"] != 0].copy()

#     df = df[df["distance_km"].isna() | (df["distance_km"] >= 0)].copy()

#     # Step 5: Validate cleaned data

#     # No duplicate rows
#     assert not df.duplicated().any()

#     # Exactly five valid cities
#     expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
#     assert set(df["city"].unique()) == expected_cities

#     # Items must be at least 1
#     assert (df["items"] >= 1).all()

#     # Distance must be positive wherever present
#     assert (df["distance_km"].dropna() > 0).all()

#     # All timestamps must be valid
#     assert df["order_ts"].notna().all()

#     # Timestamps must be within the expected date range
#     assert df["order_ts"].between("2026-01-01 00:00:00", "2026-04-30 23:59:00").all()

#     # Order value must be numeric
#     assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

#     return df


from pathlib import Path

import pandas as pd

# --------------------------------------------------
# Project Paths and Audit Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"

AUDIT_PATH = REPORTS_DIR / "partA_data_audit.md"

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

# Stores all audit entries for one complete report
AUDIT_ROWS = []


def get_missing_cells(df: pd.DataFrame) -> int:
    """Count missing cells in the required audit columns."""

    return int(df[MISSING_COLUMNS].isna().sum().sum())


def add_audit_entry(
    step: str,
    df: pd.DataFrame,
    outliers: int = 0,
) -> None:
    """Add a cleaning stage to the consolidated audit log."""

    AUDIT_ROWS.append(
        {
            "Cleaning Step": step,
            "Row Count": len(df),
            "Missing Cells": get_missing_cells(df),
            "Outlier Count": outliers,
        }
    )


def write_audit_report() -> None:
    """Write all audit stages into one Markdown table."""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    audit_df = pd.DataFrame(AUDIT_ROWS)

    with AUDIT_PATH.open("w", encoding="utf-8") as file:
        file.write("# Part A - Data Cleaning Audit Report\n\n")

        file.write(
            "This report records row counts, missing cells, and "
            "outlier counts after each cleaning and preprocessing stage.\n\n"
        )

        file.write(audit_df.to_markdown(index=False))
        file.write("\n")

    print(f"Audit report updated: {AUDIT_PATH}")


# --------------------------------------------------
# 1. Clean Orders
# --------------------------------------------------


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Zomato orders dataset.

    Cleaning order:
    1. Remove exact duplicates.
    2. Standardize strings.
    3. Correct data types.
    4. Remove impossible values.
    5. Validate cleaned data.
    """

    global AUDIT_ROWS

    df = df.copy()

    # Reset audit entries for a fresh cleaning run
    AUDIT_ROWS = []

    # Initial raw dataset
    add_audit_entry("Raw Data", df)

    # --------------------------------------------------
    # Step 1: Remove exact duplicate rows
    # --------------------------------------------------

    df = df.drop_duplicates(keep="first").copy()

    add_audit_entry(
        "After Step 1: Remove Duplicates",
        df,
    )

    # --------------------------------------------------
    # Step 2: Standardize strings
    # --------------------------------------------------

    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()

    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    df["weather"] = df["weather"].replace(
        "NA",
        pd.NA,
    )

    add_audit_entry(
        "After Step 2: Standardize Strings",
        df,
    )

    # --------------------------------------------------
    # Step 3: Correct data types
    # --------------------------------------------------

    df["order_value_inr"] = (
        df["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"],
        errors="coerce",
    )

    # Parse year-first timestamps
    year_first = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )

    # Parse day-first timestamps
    day_first = pd.to_datetime(
        df["order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )

    df["order_ts"] = year_first.fillna(day_first)

    add_audit_entry(
        "After Step 3: Correct Data Types",
        df,
    )

    # --------------------------------------------------
    # Step 4: Remove impossible values
    # --------------------------------------------------

    df = df[df["items"] != 0].copy()

    df = df[df["distance_km"].isna() | (df["distance_km"] >= 0)].copy()

    add_audit_entry(
        "After Step 4: Remove Impossible Values",
        df,
    )

    # --------------------------------------------------
    # Step 5: Validate Cleaned Data
    # --------------------------------------------------

    assert not df.duplicated().any(), "Duplicate rows found after cleaning"

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    assert set(df["city"].unique()) == expected_cities, "Unexpected city values found"

    assert (df["items"] >= 1).all(), "Invalid item counts found"

    assert (df["distance_km"].dropna() > 0).all(), "Non-positive distances found"

    assert df["order_ts"].notna().all(), "Invalid timestamps found"

    assert (
        df["order_ts"]
        .between(
            "2026-01-01 00:00:00",
            "2026-04-30 23:59:00",
        )
        .all()
    ), "Timestamps outside expected date range"

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric"

    print("\nData Cleaning Completed Successfully!")
    print(f"Cleaned rows: {len(df)}")

    return df


# --------------------------------------------------
# 2. Flag Outliers
# --------------------------------------------------


def flag_outliers(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect order-value outliers using IQR fences
    calculated only from the training dataset.
    """

    train = train.copy()
    test = test.copy()

    # Calculate IQR using training data only
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    # Apply the same training-derived fences to both datasets
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_bound)
        | (train["order_value_inr"] > upper_bound)
    ).astype(int)

    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_bound)
        | (test["order_value_inr"] > upper_bound)
    ).astype(int)

    train_outliers = int(train["is_value_outlier"].sum())
    test_outliers = int(test["is_value_outlier"].sum())

    # Display results
    print("\nORDER VALUE IQR OUTLIER DETECTION")

    print(f"Q1: {q1:.2f}")
    print(f"Q3: {q3:.2f}")
    print(f"IQR: {iqr:.2f}")

    print(f"Lower fence: {lower_bound:.2f}")
    print(f"Upper fence: {upper_bound:.2f}")

    print(f"\nTraining outliers: {train_outliers}")
    print(f"Testing outliers: {test_outliers}")

    # Add both datasets to the consolidated audit
    add_audit_entry(
        "After Outlier Flagging: Training",
        train,
        train_outliers,
    )

    add_audit_entry(
        "After Outlier Flagging: Testing",
        test,
        test_outliers,
    )

    write_audit_report()

    return train, test


# --------------------------------------------------
# 3. Impute Train and Test
# --------------------------------------------------


def impute_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Impute missing values using statistics calculated
    only from the training dataset.
    """

    train = train.copy()
    test = test.copy()

    # --------------------------------------------------
    # Numeric columns: Training Median
    # --------------------------------------------------

    numeric_columns = [
        column
        for column in train.select_dtypes(include="number").columns
        if train[column].isna().any()
    ]

    for column in numeric_columns:
        median_value = train[column].median()

        train[column] = train[column].fillna(median_value)

        test[column] = test[column].fillna(median_value)

        print(f"{column} median: {median_value:.2f}")

    # --------------------------------------------------
    # Weather: Training Mode
    # --------------------------------------------------

    weather_mode = train["weather"].mode().iloc[0]

    train["weather"] = train["weather"].fillna(weather_mode)

    test["weather"] = test["weather"].fillna(weather_mode)

    print(f"Weather mode: {weather_mode}")

    # --------------------------------------------------
    # Validate Missing Values
    # --------------------------------------------------

    train_missing = int(train.isna().sum().sum())
    test_missing = int(test.isna().sum().sum())

    assert train_missing == 0, "Training data still contains missing values"

    assert test_missing == 0, "Testing data still contains missing values"

    # --------------------------------------------------
    # Add Imputation Results to Audit
    # --------------------------------------------------

    add_audit_entry(
        "After Imputation: Training",
        train,
    )

    add_audit_entry(
        "After Imputation: Testing",
        test,
    )

    # Rewrite the complete audit report as one table
    write_audit_report()

    # --------------------------------------------------
    # Save Imputed Datasets
    # --------------------------------------------------

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        DATA_DIR / "train_imputed.csv",
        index=False,
    )

    test.to_csv(
        DATA_DIR / "test_imputed.csv",
        index=False,
    )

    print("\nIMPUTATION COMPLETED SUCCESSFULLY!")

    print(f"Training missing values: {train_missing}")
    print(f"Testing missing values: {test_missing}")

    print("\nFiles saved:")
    print(DATA_DIR / "train_imputed.csv")
    print(DATA_DIR / "test_imputed.csv")

    return train, test
