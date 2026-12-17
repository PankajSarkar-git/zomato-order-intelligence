from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "customers.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

CHOSEN_K = 3


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PART C - CUSTOMER PROFILES AND PCA")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)

    # Standardise behavioural features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    # Fit selected K-Means model
    kmeans = KMeans(
        n_clusters=CHOSEN_K,
        n_init=10,
        random_state=42,
    )

    labels = kmeans.fit_predict(X_scaled)

    df["segment"] = labels

    # Segment sizes and original unscaled feature means
    profile = (
        df.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .reset_index()
    )

    profile["customer_percentage"] = profile["customer_count"] / len(df) * 100

    profile_path = OUTPUT_DIR / "customer_segment_profiles.csv"

    profile.to_csv(profile_path, index=False)

    # Save customer-to-segment assignments
    assignments_path = OUTPUT_DIR / "customer_segment_assignments.csv"

    df[["customer_id", "segment"]].to_csv(
        assignments_path,
        index=False,
    )

    print("\nSEGMENT PROFILES (ORIGINAL FEATURE MEANS)")
    print(profile.to_string(index=False))

    # PCA on all four standardised features
    pca = PCA()
    pca.fit(X_scaled)

    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    components_needed = int(np.argmax(cumulative_variance >= 0.95) + 1)

    pca_results = pd.DataFrame(
        {
            "Component": [f"PC{i + 1}" for i in range(len(explained_variance))],
            "Explained_Variance_Ratio": explained_variance,
            "Cumulative_Explained_Variance": cumulative_variance,
        }
    )

    pca_results.to_csv(
        OUTPUT_DIR / "customer_pca_variance.csv",
        index=False,
    )

    # Transform K-Means centroids into PCA coordinates
    centroid_coordinates = pca.transform(kmeans.cluster_centers_)

    centroid_df = pd.DataFrame(
        {
            "segment": range(CHOSEN_K),
            "PC1": centroid_coordinates[:, 0],
            "PC2": centroid_coordinates[:, 1],
        }
    )

    centroid_df.to_csv(
        OUTPUT_DIR / "customer_pca_centroids.csv",
        index=False,
    )

    print("\nPCA EXPLAINED VARIANCE")
    print(pca_results.to_string(index=False))

    print(
        "\nComponents needed for 95% variance:",
        components_needed,
    )

    print(
        "\nSum of explained variance ratios:",
        f"{explained_variance.sum():.12f}",
    )

    print("\nPCA CLUSTER CENTROIDS")
    print(centroid_df.to_string(index=False))

    print("\nSaved outputs:")
    print(profile_path)
    print(assignments_path)
    print(OUTPUT_DIR / "customer_pca_variance.csv")
    print(OUTPUT_DIR / "customer_pca_centroids.csv")

    print("\nCustomer profiling and PCA completed.")


if __name__ == "__main__":
    main()
