from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / "data" / "train.csv"
TEST_PATH = ROOT_DIR / "data" / "test.csv"

OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "reports"

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.20

EXCLUDED_COLUMNS = [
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
]


def calculate_psi(reference, current, bins=10):
    """Calculate Population Stability Index for a numeric feature."""

    reference = pd.to_numeric(reference, errors="coerce").dropna()

    current = pd.to_numeric(current, errors="coerce").dropna()

    if reference.empty or current.empty:
        return None

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(reference.quantile(quantiles).to_numpy())

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)

    current_counts, _ = np.histogram(current, bins=edges)

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    epsilon = 0.0001

    reference_pct = np.clip(reference_pct, epsilon, None)
    current_pct = np.clip(current_pct, epsilon, None)

    psi = np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))

    return float(psi)


def calculate_categorical_psi(reference, current):
    """Calculate PSI for categorical features."""

    reference = reference.fillna("MISSING").astype(str)
    current = current.fillna("MISSING").astype(str)

    categories = sorted(set(reference.unique()) | set(current.unique()))

    if not categories:
        return None

    reference_counts = reference.value_counts().reindex(categories, fill_value=0)

    current_counts = current.value_counts().reindex(categories, fill_value=0)

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    epsilon = 0.0001

    reference_pct = np.clip(reference_pct.to_numpy(), epsilon, None)
    current_pct = np.clip(current_pct.to_numpy(), epsilon, None)

    psi = np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))

    return float(psi)


def get_drift_status(psi):
    if psi is None:
        return "insufficient_data"

    if psi >= PSI_CRITICAL_THRESHOLD:
        return "critical_drift"

    if psi >= PSI_WARNING_THRESHOLD:
        return "warning"

    return "stable"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    feature_columns = [
        column
        for column in train_df.columns
        if column not in EXCLUDED_COLUMNS and column in test_df.columns
    ]

    results = []

    for column in feature_columns:
        reference = train_df[column]
        current = test_df[column]

        if pd.api.types.is_numeric_dtype(reference) and pd.api.types.is_numeric_dtype(
            current
        ):
            psi = calculate_psi(reference, current)
            feature_type = "numeric"
        else:
            psi = calculate_categorical_psi(reference, current)
            feature_type = "categorical"

        results.append(
            {
                "feature": column,
                "feature_type": feature_type,
                "psi": round(psi, 6) if psi is not None else None,
                "status": get_drift_status(psi),
            }
        )

    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "partE_drift_results.csv"
    results_df.to_csv(output_path, index=False)

    summary = {
        "reference_dataset": "data/train.csv",
        "current_dataset": "data/test.csv",
        "comparison_note": (
            "Test data is used as a proxy for incoming data. "
            "This is an offline drift check, not live production monitoring."
        ),
        "features_checked": len(results_df),
        "stable_features": int((results_df["status"] == "stable").sum()),
        "warning_features": int((results_df["status"] == "warning").sum()),
        "critical_drift_features": int(
            (results_df["status"] == "critical_drift").sum()
        ),
        "thresholds": {
            "warning": PSI_WARNING_THRESHOLD,
            "critical": PSI_CRITICAL_THRESHOLD,
        },
    }

    report_path = REPORT_DIR / "partE_drift_detection.md"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# Part E: Data Drift Detection\n\n")
        file.write("## Summary\n\n")
        file.write(f"- Features checked: {summary['features_checked']}\n")
        file.write(f"- Stable: {summary['stable_features']}\n")
        file.write(f"- Warning: {summary['warning_features']}\n")
        file.write(f"- Critical drift: {summary['critical_drift_features']}\n")
        file.write(f"- Warning threshold: {PSI_WARNING_THRESHOLD}\n")
        file.write(f"- Critical threshold: {PSI_CRITICAL_THRESHOLD}\n")
        file.write("\n## Feature-level Results\n\n")
        file.write(results_df.to_markdown(index=False))
        file.write(
            "\n\n## Methodology\n\n"
            "Population Stability Index (PSI) compares "
            "training and test feature distributions. "
            "Test data is used as an offline proxy for "
            "incoming production data.\n"
        )

    json_path = OUTPUT_DIR / "partE_drift_summary.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nDATA DRIFT DETECTION SUMMARY")
    print("----------------------------")
    print(json.dumps(summary, indent=4))

    print("\nFEATURE-LEVEL RESULTS")
    print(results_df.to_string(index=False))

    print(f"\nCSV saved: {output_path}")
    print(f"Report saved: {report_path}")
    print(f"Summary saved: {json_path}")


if __name__ == "__main__":
    main()
