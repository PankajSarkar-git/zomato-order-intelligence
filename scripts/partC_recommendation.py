from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "interactions.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"


def calculate_rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def build_item_model(ratings, restaurant_ids):
    """
    Build user-mean-centred item-item cosine similarity.
    All means and similarities are learned from the supplied ratings.
    """
    matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    matrix = matrix.reindex(columns=restaurant_ids)

    user_means = ratings.groupby("user_id")["rating"].mean()
    global_mean = float(ratings["rating"].mean())

    centered = matrix.sub(user_means, axis=0).fillna(0)

    similarity = cosine_similarity(centered.T)

    similarity_df = pd.DataFrame(
        similarity,
        index=restaurant_ids,
        columns=restaurant_ids,
    )

    return user_means, global_mean, similarity_df


def predict_rating(
    user_id,
    restaurant_id,
    user_ratings,
    user_means,
    global_mean,
    similarity_df,
    max_neighbors=10,
):
    """
    Predict using the top 10 positive-similarity restaurants.
    Ties are resolved using smaller restaurant_id.
    """
    if user_id not in user_means.index:
        return global_mean

    if restaurant_id not in similarity_df.index:
        return float(user_means.loc[user_id])

    if user_id not in user_ratings.index:
        return global_mean

    rated = user_ratings.loc[user_id].dropna()

    if rated.empty:
        return float(user_means.loc[user_id])

    similarities = similarity_df.loc[restaurant_id, rated.index]

    neighbors = pd.DataFrame(
        {
            "restaurant_id": similarities.index.astype(int),
            "similarity": similarities.to_numpy(),
            "rating": rated.to_numpy(),
        }
    )

    neighbors = neighbors[neighbors["similarity"] > 0]

    if neighbors.empty:
        return float(user_means.loc[user_id])

    neighbors = neighbors.sort_values(
        ["similarity", "restaurant_id"],
        ascending=[False, True],
    ).head(max_neighbors)

    centered_ratings = neighbors["rating"] - user_means.loc[user_id]

    weighted_sum = (neighbors["similarity"] * centered_ratings).sum()

    similarity_sum = neighbors["similarity"].abs().sum()

    if similarity_sum == 0:
        return float(user_means.loc[user_id])

    prediction = user_means.loc[user_id] + weighted_sum / similarity_sum

    return float(prediction)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PART C - ITEM-BASED COLLABORATIVE FILTERING")
    print("=" * 65)

    # Load interactions
    interactions = pd.read_csv(DATA_PATH)

    restaurant_ids = sorted(interactions["restaurant_id"].unique())

    user_ids = sorted(interactions["user_id"].unique())

    # Dataset sparsity
    total_possible = len(user_ids) * len(restaurant_ids)
    sparsity = (1 - len(interactions) / total_possible) * 100

    print(f"\nUsers: {len(user_ids)}")
    print(f"Restaurants: {len(restaurant_ids)}")
    print(f"Interactions: {len(interactions)}")
    print(f"Sparsity: {sparsity:.2f}%")

    # Random 80/20 holdout
    train, test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=42,
        shuffle=True,
    )

    train = train.copy()
    test = test.copy()

    print(f"\nTraining ratings: {len(train)}")
    print(f"Testing ratings: {len(test)}")

    # Fit model on training data only
    user_means, global_mean, similarity_df = build_item_model(train, restaurant_ids)

    user_ratings = train.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    # Global mean baseline
    global_predictions = np.full(
        len(test),
        global_mean,
    )

    global_rmse = calculate_rmse(
        test["rating"].to_numpy(),
        global_predictions,
    )

    # Item-based predictions
    item_predictions = []

    for row in test.itertuples(index=False):
        prediction = predict_rating(
            user_id=row.user_id,
            restaurant_id=row.restaurant_id,
            user_ratings=user_ratings,
            user_means=user_means,
            global_mean=global_mean,
            similarity_df=similarity_df,
            max_neighbors=10,
        )

        item_predictions.append(prediction)

    item_rmse = calculate_rmse(
        test["rating"].to_numpy(),
        np.array(item_predictions),
    )

    print("\n" + "=" * 65)
    print("MODEL EVALUATION")
    print("=" * 65)

    print(f"Training global mean: {global_mean:.6f}")
    print(f"Global mean RMSE: {global_rmse:.6f}")
    print(f"Item-based CF RMSE: {item_rmse:.6f}")
    print("RMSE improvement: " f"{(global_rmse - item_rmse) / global_rmse * 100:.2f}%")

    # Save evaluation
    evaluation = pd.DataFrame(
        [
            {
                "Model": "Global Mean Baseline",
                "RMSE": global_rmse,
            },
            {
                "Model": "Item-based Collaborative Filtering",
                "RMSE": item_rmse,
            },
        ]
    )

    evaluation.to_csv(
        OUTPUT_DIR / "recommendation_evaluation.csv",
        index=False,
    )

    # Refit on all interactions for final recommendations
    all_user_means, all_global_mean, all_similarity = build_item_model(
        interactions, restaurant_ids
    )

    all_user_ratings = interactions.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    recommendation_rows = []

    for user_id in [1, 2, 3]:

        if user_id not in all_user_means.index:
            print(f"\nUser {user_id} not found.")
            continue

        already_rated = set(all_user_ratings.loc[user_id].dropna().index)

        candidates = [
            restaurant_id
            for restaurant_id in restaurant_ids
            if restaurant_id not in already_rated
        ]

        predictions = []

        for restaurant_id in candidates:
            prediction = predict_rating(
                user_id=user_id,
                restaurant_id=restaurant_id,
                user_ratings=all_user_ratings,
                user_means=all_user_means,
                global_mean=all_global_mean,
                similarity_df=all_similarity,
                max_neighbors=10,
            )

            predictions.append(
                {
                    "user_id": user_id,
                    "restaurant_id": restaurant_id,
                    "predicted_rating": round(prediction, 6),
                }
            )

        recommendations = pd.DataFrame(predictions)

        recommendations = recommendations.sort_values(
            ["predicted_rating", "restaurant_id"],
            ascending=[False, True],
        ).head(5)

        recommendation_rows.extend(recommendations.to_dict("records"))

        print(f"\nTop 5 recommendations for User {user_id}:")
        print(recommendations.to_string(index=False))

    recommendations_df = pd.DataFrame(recommendation_rows)

    recommendations_df.to_csv(
        OUTPUT_DIR / "top5_recommendations.csv",
        index=False,
    )

    print("\nSaved:")
    print("- outputs/recommendation_evaluation.csv")
    print("- outputs/top5_recommendations.csv")
    print("\nRecommendation system completed.")


if __name__ == "__main__":
    main()
