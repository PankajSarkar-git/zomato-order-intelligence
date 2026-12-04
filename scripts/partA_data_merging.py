from pathlib import Path

import pandas as pd

# Project directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

# Load datasets
train = pd.read_csv(DATA_DIR / "train_imputed.csv")
restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
customers = pd.read_csv(DATA_DIR / "customers.csv")

print("Original dataset shapes:")
print(f"Training: {train.shape}")
print(f"Restaurants: {restaurants.shape}")
print(f"Customers: {customers.shape}")

# Merge restaurant information
merged_df = train.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
)

# Merge customer information
# Remove customer city to avoid duplicate city columns
customers = customers.drop(columns=["city"])

merged_df = merged_df.merge(
    customers,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
)

# Display merge results
print("\nMerge completed!")
print(f"Merged dataset shape: {merged_df.shape}")

print("\nRestaurant merge indicator:")
print(merged_df["_merge_restaurant"].value_counts())

print("\nCustomer merge indicator:")
print(merged_df["_merge_customer"].value_counts())

# Verify no unmatched records
assert (merged_df["_merge_restaurant"] == "both").all()
assert (merged_df["_merge_customer"] == "both").all()

# Verify row count is unchanged
assert len(merged_df) == len(train)

# Verify city column is not duplicated
assert "city_x" not in merged_df.columns
assert "city_y" not in merged_df.columns

# Save merged training dataset
output_path = DATA_DIR / "train_merged.csv"
merged_df.to_csv(output_path, index=False)

print("\nAll merge validations passed!")
print(f"Merged dataset saved: {output_path}")
