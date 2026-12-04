# from pathlib import Path

# import numpy as np
# import pandas as pd

# # Project directories
# ROOT_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = ROOT_DIR / "data"
# OUTPUT_DIR = ROOT_DIR / "outputs"

# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# # Load imputed training data
# df = pd.read_csv(DATA_DIR / "train_merged.csv")

# # 1. Calculate skewness before and after log transformation
# columns_to_analyze = [
#     "delivery_time_min",
#     "order_value_inr",
# ]

# skewness_results = []

# for column in columns_to_analyze:
#     original_skewness = df[column].skew()

#     # Log1p safely handles zero values
#     log_values = np.log1p(df[column])
#     log_skewness = log_values.skew()

#     skewness_results.append(
#         {
#             "Feature": column,
#             "Skewness Before Log": original_skewness,
#             "Skewness After Log": log_skewness,
#         }
#     )

# skewness_df = pd.DataFrame(skewness_results)

# print("\nSkewness Analysis:")
# print(skewness_df.round(4).to_string(index=False))

# # 2. Calculate numerical feature correlations
# numeric_df = df.select_dtypes(include="number")

# # Exclude identifiers and target/leakage columns
# excluded_columns = [
#     "order_id",
#     "customer_id",
#     "restaurant_id",
#     "delivery_time_min",
#     "cancelled",
#     "refund_issued",
# ]

# correlation_df = numeric_df.drop(
#     columns=excluded_columns,
#     errors="ignore",
# )

# correlation_matrix = correlation_df.corr()

# # Find the top 3 feature pairs by absolute correlation
# correlation_pairs = (
#     correlation_matrix.where(
#         np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
#     )
#     .stack()
#     .reset_index()
# )

# correlation_pairs.columns = [
#     "Feature 1",
#     "Feature 2",
#     "Correlation",
# ]

# correlation_pairs["Absolute Correlation"] = correlation_pairs["Correlation"].abs()

# top_3_correlations = correlation_pairs.nlargest(
#     3,
#     "Absolute Correlation",
# )

# print("\nTop 3 Correlated Feature Pairs:")
# print(top_3_correlations.round(4).to_string(index=False))

# # 3. Save EDA results
# skewness_df.to_csv(
#     OUTPUT_DIR / "skewness_analysis.csv",
#     index=False,
# )

# top_3_correlations.to_csv(
#     OUTPUT_DIR / "top_3_correlations.csv",
#     index=False,
# )

# correlation_matrix.to_csv(
#     OUTPUT_DIR / "correlation_matrix.csv",
# )

# print("\nEDA completed successfully!")
# print("Files saved:")
# print("- outputs/skewness_analysis.csv")
# print("- outputs/top_3_correlations.csv")
# print("- outputs/correlation_matrix.csv")


from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load merged training data
df = pd.read_csv(DATA_DIR / "train_merged.csv")

# --------------------------------------------------
# 1. Skewness Analysis
# --------------------------------------------------

skewness_results = []

for column in ["delivery_time_min", "order_value_inr"]:
    original_skewness = df[column].skew()
    log_skewness = np.log1p(df[column]).skew()

    skewness_results.append(
        {
            "feature": column,
            "skewness_before_log": original_skewness,
            "skewness_after_log": log_skewness,
        }
    )

skewness_df = pd.DataFrame(skewness_results)

skewness_df.to_csv(
    OUTPUT_DIR / "skewness_analysis.csv",
    index=False,
)

print("\nSKEWNESS ANALYSIS")
print(skewness_df.to_string(index=False))


# --------------------------------------------------
# 2. Top 3 Features Correlated with Delivery Time
# --------------------------------------------------

excluded_columns = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
]

numeric_df = df.select_dtypes(include=np.number)

feature_columns = [
    column for column in numeric_df.columns if column not in excluded_columns
]

correlations = (
    numeric_df[feature_columns].corrwith(numeric_df["delivery_time_min"]).dropna()
)

top_3_correlations = (
    correlations.sort_values(key=lambda values: values.abs(), ascending=False)
    .head(3)
    .reset_index()
)

top_3_correlations.columns = [
    "feature",
    "correlation_with_delivery_time",
]

top_3_correlations.to_csv(
    OUTPUT_DIR / "top_3_correlations.csv",
    index=False,
)

print("\nTOP 3 FEATURES CORRELATED WITH DELIVERY TIME")
print(top_3_correlations.to_string(index=False))


# --------------------------------------------------
# 3. Full Correlation Matrix
# --------------------------------------------------

correlation_matrix = numeric_df.corr()

correlation_matrix.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

print("\nFull correlation matrix saved.")

print("\nEDA ANALYSIS COMPLETED SUCCESSFULLY.")
