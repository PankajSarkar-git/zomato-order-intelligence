# from pathlib import Path

# import numpy as np
# import pandas as pd
# from sklearn.ensemble import IsolationForest
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import precision_score, recall_score, f1_score
# from scipy.stats import zscore

# ROOT_DIR = Path(__file__).resolve().parent.parent

# ORDERS_PATH = ROOT_DIR / "data" / "orders.csv"
# TRUTH_PATH = ROOT_DIR / "data" / "anomaly_truth.csv"
# OUTPUT_DIR = ROOT_DIR / "outputs"

# IF_FEATURES = [
#     "items",
#     "order_value_inr",
#     "distance_km",
#     "prep_time_min",
#     "rider_load",
# ]


# def evaluate_predictions(y_true, y_pred, method_name):
#     return {
#         "Method": method_name,
#         "Flagged_Count": int(np.sum(y_pred)),
#         "True_Positives": int(np.sum((y_true == 1) & (y_pred == 1))),
#         "Precision": precision_score(y_true, y_pred, zero_division=0),
#         "Recall": recall_score(y_true, y_pred, zero_division=0),
#         "F1": f1_score(y_true, y_pred, zero_division=0),
#     }


# def main():
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

#     print("=" * 65)
#     print("PART C - ANOMALY DETECTION")
#     print("=" * 65)

#     # Load orders and ground truth
#     orders = pd.read_csv(ORDERS_PATH)
#     truth = pd.read_csv(TRUTH_PATH)

#     # Duplicate order IDs are duplicate records, not separate orders.
#     # Keep the first record for a unique order-level evaluation.
#     orders = orders.drop_duplicates(
#         subset="order_id",
#         keep="first",
#     ).copy()

#     truth_ids = set(truth["order_id"].dropna())

#     orders["is_anomaly"] = orders["order_id"].isin(truth_ids).astype(int)

#     y_true = orders["is_anomaly"].to_numpy()

#     print(f"\nUnique orders: {len(orders)}")
#     print(f"Ground-truth anomalies found: {y_true.sum()}")

#     # -------------------------------
#     # Method A: Z-score
#     # -------------------------------
#     print("\nMethod A: Z-score")

#     values = pd.to_numeric(
#         orders["order_value_inr"],
#         errors="coerce",
#     )

#     # Median imputation for missing order values
#     values = values.fillna(values.median())

#     z_scores = np.abs(zscore(values, nan_policy="omit"))

#     z_predictions = z_scores > 3

#     # -------------------------------
#     # Method B: IQR
#     # -------------------------------
#     print("Method B: IQR")

#     q1 = values.quantile(0.25)
#     q3 = values.quantile(0.75)
#     iqr = q3 - q1

#     lower_bound = q1 - 1.5 * iqr
#     upper_bound = q3 + 1.5 * iqr

#     iqr_predictions = ((values < lower_bound) | (values > upper_bound)).to_numpy()

#     print(f"IQR lower bound: {lower_bound:.4f}")
#     print(f"IQR upper bound: {upper_bound:.4f}")

#     # -------------------------------
#     # Method C: Isolation Forest
#     # -------------------------------
#     print("\nMethod C: Isolation Forest")

#     X = orders[IF_FEATURES].copy()
#     for column in IF_FEATURES:
#         X[column] = pd.to_numeric(
#             X[column],
#             errors="coerce",
#         )
#     imputer = SimpleImputer(strategy="median")
#     X_imputed = imputer.fit_transform(X)

#     isolation_forest = IsolationForest(
#         contamination=0.01,
#         random_state=42,
#         n_estimators=100,
#         n_jobs=-1,
#     )

#     isolation_forest.fit(X_imputed)

#     # IsolationForest: -1 = anomaly, 1 = normal
#     isolation_predictions = isolation_forest.predict(X_imputed) == -1

#     # -------------------------------
#     # Evaluate all methods
#     # -------------------------------
#     results = [
#         evaluate_predictions(
#             y_true,
#             z_predictions,
#             "Z-score (|z| > 3)",
#         ),
#         evaluate_predictions(
#             y_true,
#             iqr_predictions,
#             "IQR (1.5 × IQR)",
#         ),
#         evaluate_predictions(
#             y_true,
#             isolation_predictions,
#             "Isolation Forest (0.01)",
#         ),
#     ]

#     results_df = pd.DataFrame(results)

#     results_path = OUTPUT_DIR / "anomaly_detection_results.csv"

#     results_df.to_csv(results_path, index=False)

#     print("\n" + "=" * 65)
#     print("ANOMALY DETECTION COMPARISON")
#     print("=" * 65)

#     print(
#         results_df.to_string(
#             index=False,
#             formatters={
#                 "Precision": "{:.4f}".format,
#                 "Recall": "{:.4f}".format,
#                 "F1": "{:.4f}".format,
#             },
#         )
#     )

#     print(f"\nResults saved: {results_path}")

#     print("\nAnomaly detection completed.")


# if __name__ == "__main__":
#     main()


from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)
from scipy.stats import zscore

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

IF_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def evaluate_predictions(y_true, y_pred, method_name):
    return {
        "Method": method_name,
        "Flagged_Count": int(np.sum(y_pred)),
        "True_Positives": int(np.sum((y_true == 1) & (y_pred == 1))),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PART C - ANOMALY DETECTION")
    print("=" * 65)

    # Load cleaned train and test data together
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    orders = pd.concat(
        [train, test],
        ignore_index=True,
    )

    truth = pd.read_csv(DATA_DIR / "anomaly_truth.csv")

    # Ground-truth labels
    truth_ids = set(truth["order_id"].dropna())

    orders["is_anomaly"] = orders["order_id"].isin(truth_ids).astype(int)

    y_true = orders["is_anomaly"].to_numpy()

    print(f"\nTrain records: {len(train)}")
    print(f"Test records: {len(test)}")
    print(f"Combined records: {len(orders)}")
    print(f"Ground-truth anomalies matched: {y_true.sum()}")

    # Convert numeric columns and impute missing values
    for column in IF_FEATURES:
        orders[column] = pd.to_numeric(
            orders[column],
            errors="coerce",
        )

    # -------------------------------
    # Method A: Z-score
    # -------------------------------
    print("\nMethod A: Z-score")

    values = orders["order_value_inr"].copy()
    values = values.fillna(values.median())

    skewness = values.skew()

    z_scores = np.abs(zscore(values, nan_policy="omit"))

    z_predictions = z_scores > 3

    # -------------------------------
    # Method B: IQR
    # -------------------------------
    print("Method B: IQR")

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    iqr_predictions = ((values < lower_bound) | (values > upper_bound)).to_numpy()

    print(f"IQR lower bound: {lower_bound:.4f}")
    print(f"IQR upper bound: {upper_bound:.4f}")
    print(f"Order value skewness: {skewness:.4f}")

    # -------------------------------
    # Prepare Isolation Forest data
    # -------------------------------
    print("\nPreparing Isolation Forest features")

    X = orders[IF_FEATURES].copy()

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    # -------------------------------
    # Evaluate Z-score and IQR
    # -------------------------------
    results = [
        evaluate_predictions(
            y_true,
            z_predictions,
            "Z-score (|z| > 3)",
        ),
        evaluate_predictions(
            y_true,
            iqr_predictions,
            "IQR (1.5 x IQR)",
        ),
    ]

    # -------------------------------
    # Isolation Forest sensitivity
    # -------------------------------
    print("\nIsolation Forest sensitivity analysis")

    for contamination in [0.005, 0.01, 0.02]:

        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            n_jobs=-1,
        )

        model.fit(X_imputed)

        predictions = model.predict(X_imputed) == -1

        results.append(
            evaluate_predictions(
                y_true,
                predictions,
                f"Isolation Forest ({contamination})",
            )
        )

    # -------------------------------
    # Save results
    # -------------------------------
    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "anomaly_detection_results.csv"

    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 75)
    print("ANOMALY DETECTION RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Precision": "{:.4f}".format,
                "Recall": "{:.4f}".format,
                "F1": "{:.4f}".format,
            },
        )
    )

    print(f"\nResults saved: {results_path}")
    print("\nAnomaly detection completed.")


if __name__ == "__main__":
    main()
