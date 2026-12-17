from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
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


def calculate_dunn_index(X, labels):
    """
    Dunn Index =
    Minimum inter-cluster distance / Maximum intra-cluster diameter
    """

    clusters = np.unique(labels)

    max_diameter = 0.0
    min_intercluster_distance = np.inf

    cluster_points = {cluster: X[labels == cluster] for cluster in clusters}

    # Maximum diameter within any cluster
    for cluster in clusters:
        points = cluster_points[cluster]

        if len(points) > 1:
            diameter = pdist(points, metric="euclidean").max()
            max_diameter = max(max_diameter, diameter)

    # Minimum distance between any two different clusters
    for i, cluster_a in enumerate(clusters):
        for cluster_b in clusters[i + 1 :]:
            distances = cdist(
                cluster_points[cluster_a],
                cluster_points[cluster_b],
                metric="euclidean",
            )

            min_intercluster_distance = min(
                min_intercluster_distance,
                distances.min(),
            )

    if max_diameter == 0:
        return np.nan

    return min_intercluster_distance / max_diameter


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PART C - CUSTOMER SEGMENTATION")
    print("=" * 60)

    # Load customer data
    df = pd.read_csv(DATA_PATH)

    print(f"\nCustomers loaded: {len(df)}")

    # Validate required columns
    missing_columns = [column for column in FEATURES if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df[FEATURES].isnull().any().any():
        raise ValueError("Missing values found in behavioural features.")

    # Standardise four behavioural features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    print(f"Features standardised: {len(FEATURES)}")

    # Evaluate K from 2 to 7
    results = []

    print("\nEvaluating K-Means models...")

    for k in range(2, 8):
        print(f"\nRunning K = {k}")

        kmeans = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42,
        )

        labels = kmeans.fit_predict(X_scaled)

        wcss = kmeans.inertia_
        dunn_index = calculate_dunn_index(
            X_scaled,
            labels,
        )

        results.append(
            {
                "K": k,
                "WCSS": wcss,
                "Dunn_Index": dunn_index,
            }
        )

        print(f"WCSS: {wcss:.4f}")
        print(f"Dunn Index: {dunn_index:.6f}")

    # Results table
    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "customer_segmentation_k_evaluation.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("K-MEANS EVALUATION RESULTS")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "WCSS": "{:.4f}".format,
                "Dunn_Index": "{:.6f}".format,
            },
        )
    )

    print(f"\nResults saved: {output_path}")

    print("\nSegmentation evaluation completed.")


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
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


def calculate_dunn_index(X, labels):
    """
    Dunn Index =
    Minimum inter-cluster distance / Maximum intra-cluster diameter
    """

    clusters = np.unique(labels)

    max_diameter = 0.0
    min_intercluster_distance = np.inf

    cluster_points = {cluster: X[labels == cluster] for cluster in clusters}

    # Maximum diameter within any cluster
    for cluster in clusters:
        points = cluster_points[cluster]

        if len(points) > 1:
            diameter = pdist(points, metric="euclidean").max()
            max_diameter = max(max_diameter, diameter)

    # Minimum distance between any two different clusters
    for i, cluster_a in enumerate(clusters):
        for cluster_b in clusters[i + 1 :]:
            distances = cdist(
                cluster_points[cluster_a],
                cluster_points[cluster_b],
                metric="euclidean",
            )

            min_intercluster_distance = min(
                min_intercluster_distance,
                distances.min(),
            )

    if max_diameter == 0:
        return np.nan

    return min_intercluster_distance / max_diameter


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PART C - CUSTOMER SEGMENTATION")
    print("=" * 60)

    # Load customer data
    df = pd.read_csv(DATA_PATH)

    print(f"\nCustomers loaded: {len(df)}")

    # Validate required columns
    missing_columns = [column for column in FEATURES if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df[FEATURES].isnull().any().any():
        raise ValueError("Missing values found in behavioural features.")

    # Standardise four behavioural features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    print(f"Features standardised: {len(FEATURES)}")

    # Evaluate K from 2 to 7
    results = []

    print("\nEvaluating K-Means models...")

    for k in range(2, 8):
        print(f"\nRunning K = {k}")

        kmeans = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42,
        )

        labels = kmeans.fit_predict(X_scaled)

        wcss = kmeans.inertia_
        dunn_index = calculate_dunn_index(
            X_scaled,
            labels,
        )

        results.append(
            {
                "K": k,
                "WCSS": wcss,
                "Dunn_Index": dunn_index,
            }
        )

        print(f"WCSS: {wcss:.4f}")
        print(f"Dunn Index: {dunn_index:.6f}")

    # Results table
    results_df = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "customer_segmentation_k_evaluation.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("K-MEANS EVALUATION RESULTS")
    print("=" * 60)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "WCSS": "{:.4f}".format,
                "Dunn_Index": "{:.6f}".format,
            },
        )
    )

    print(f"\nResults saved: {output_path}")

    print("\nSegmentation evaluation completed.")


if __name__ == "__main__":
    main()
