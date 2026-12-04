# from pathlib import Path

# import pandas as pd
# from sklearn.model_selection import train_test_split

# from src.cleaning import clean_orders, flag_outliers

# # Project root directory
# ROOT_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = ROOT_DIR / "data"

# # Load raw dataset
# orders = pd.read_csv(
#     DATA_DIR / "orders.csv",
#     keep_default_na=False,
#     na_values=[""],
# )

# # Step 1: Clean the dataset
# cleaned_orders = clean_orders(orders)

# # Step 2: Split data into 80% training and 20% testing
# train_df, test_df = train_test_split(
#     cleaned_orders,
#     test_size=0.20,
#     random_state=42,
#     stratify=cleaned_orders["cancelled"],
# )

# # Step 3: Detect outliers using training data only
# train_df, test_df = flag_outliers(train_df, test_df)

# # Step 4: Save datasets with outlier flags
# train_df.to_csv(DATA_DIR / "train.csv", index=False)
# test_df.to_csv(DATA_DIR / "test.csv", index=False)

# # Display split summary
# print("\nTrain-Test Split Completed!")
# print(f"Total cleaned rows: {len(cleaned_orders)}")
# print(f"Training rows: {len(train_df)}")
# print(f"Testing rows: {len(test_df)}")

# print("\nTraining cancellation distribution:")
# print(train_df["cancelled"].value_counts(normalize=True))

# print("\nTesting cancellation distribution:")
# print(test_df["cancelled"].value_counts(normalize=True))

# print("\nOutlier flag distribution:")
# print("Training:")
# print(train_df["is_value_outlier"].value_counts())

# print("\nTesting:")
# print(test_df["is_value_outlier"].value_counts())

# print("\nFiles saved:")
# print(DATA_DIR / "train.csv")
# print(DATA_DIR / "test.csv")


from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Load raw dataset
orders = pd.read_csv(
    DATA_DIR / "orders.csv",
    keep_default_na=False,
    na_values=[""],
)

# Step 1: Clean the dataset
cleaned_orders = clean_orders(orders)

# Step 2: Split data into 80% training and 20% testing
train_df, test_df = train_test_split(
    cleaned_orders,
    test_size=0.20,
    random_state=42,
    stratify=cleaned_orders["cancelled"],
)

# Step 3: Flag outliers using training data only
train_df, test_df = flag_outliers(train_df, test_df)

# Save datasets before imputation
train_df.to_csv(DATA_DIR / "train.csv", index=False)
test_df.to_csv(DATA_DIR / "test.csv", index=False)

# Step 4: Impute missing values using training statistics
train_imputed, test_imputed = impute_train_test(train_df, test_df)

# Display split summary
print("\nTrain-Test Split Completed!")
print(f"Total cleaned rows: {len(cleaned_orders)}")
print(f"Training rows: {len(train_df)}")
print(f"Testing rows: {len(test_df)}")

print("\nTraining cancellation distribution:")
print(train_df["cancelled"].value_counts(normalize=True))

print("\nTesting cancellation distribution:")
print(test_df["cancelled"].value_counts(normalize=True))

print("\nOutlier flag distribution:")
print("Training:")
print(train_df["is_value_outlier"].value_counts())

print("\nTesting:")
print(test_df["is_value_outlier"].value_counts())

print("\nImputation verification:")
print(f"Training missing values: {train_imputed.isna().sum().sum()}")
print(f"Testing missing values: {test_imputed.isna().sum().sum()}")

print("\nFiles saved:")
print(DATA_DIR / "train.csv")
print(DATA_DIR / "test.csv")
print(DATA_DIR / "train_imputed.csv")
print(DATA_DIR / "test_imputed.csv")
