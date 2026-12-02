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


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw Zomato orders dataset and generate an audit log.
    """

    df = df.copy()

    audit_rows = []

    # Columns used to calculate missing cell count
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    def log_audit(step: str, data: pd.DataFrame) -> None:
        audit_rows.append(
            {
                "Cleaning Step": step,
                "Row Count": len(data),
                "Missing Cells": int(data[missing_columns].isna().sum().sum()),
            }
        )

    # Initial raw dataset
    log_audit("Raw Data", df)

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first").copy()

    log_audit("After Step 1: Remove Duplicates", df)

    # Step 2: Standardize strings
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})

    df["weather"] = df["weather"].replace("NA", pd.NA)

    log_audit("After Step 2: Standardize Strings", df)

    # Step 3: Correct data types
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

    log_audit("After Step 3: Correct Data Types", df)

    # Step 4: Remove impossible values
    df = df[df["items"] != 0].copy()

    df = df[df["distance_km"].isna() | (df["distance_km"] >= 0)].copy()

    log_audit("After Step 4: Remove Impossible Values", df)

    # Step 5: Validate cleaned data

    assert not df.duplicated().any()

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    assert set(df["city"].unique()) == expected_cities

    assert (df["items"] >= 1).all()

    assert (df["distance_km"].dropna() > 0).all()

    assert df["order_ts"].notna().all()

    assert (
        df["order_ts"]
        .between(
            "2026-01-01 00:00:00",
            "2026-04-30 23:59:00",
        )
        .all()
    )

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

    # Save audit report
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    audit_df = pd.DataFrame(audit_rows)

    report_path = reports_dir / "partA_data_audit.md"

    with report_path.open("w", encoding="utf-8") as file:
        file.write("# Part A - Data Cleaning Audit Report\n\n")
        file.write(audit_df.to_markdown(index=False))
        file.write("\n")

    print(f"Audit report saved: {report_path}")
    print(f"Cleaned rows: {len(df)}")

    return df
