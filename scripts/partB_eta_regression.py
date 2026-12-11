from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.features.build_features import build_features

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"

TARGET = "delivery_time_min"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "rating",
    "avg_prep_min",
    "price_tier",
    "is_rainy",
    "distance_rain_interaction",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

LINEAR_MODEL_NAMES = {
    "Linear Regression",
    "Ridge",
    "Lasso",
    "ElasticNet",
}


def load_data():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    # Calculate restaurant frequency using training data only.
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    return X_train, X_test, y_train, y_test, freq_counts


def build_preprocessor(drop_first=False):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(
            alpha=0.1,
            max_iter=10000,
        ),
        "ElasticNet": ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=10000,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            max_depth=None,
            min_samples_split=2,
            random_state=2026,
            n_jobs=-1,
        ),
    }


def build_pipeline(model_name, estimator, freq_counts):
    drop_first = model_name in LINEAR_MODEL_NAMES

    return Pipeline(
        steps=[
            (
                "build_features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            (
                "preprocessor",
                build_preprocessor(drop_first),
            ),
            ("model", estimator),
        ]
    )


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, freq_counts = load_data()

    print("TRAINING DATA:", X_train.shape)
    print("TEST DATA:", X_test.shape)
    print("\nStarting ETA Regression...\n")

    models = get_models()

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []
    fitted_pipelines = {}

    for model_name, estimator in models.items():
        print(f"\nTraining: {model_name}")

        pipeline = build_pipeline(
            model_name,
            estimator,
            freq_counts,
        )

        # Cross-validation uses training data only.
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )

        cv_mae = -cv_scores.mean()

        # Fit the pipeline on the complete training dataset.
        pipeline.fit(X_train, y_train)

        # Evaluate once on the untouched test dataset.
        test_metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
        )

        fitted_pipelines[model_name] = pipeline

        results.append(
            {
                "Model": model_name,
                "CV_MAE": cv_mae,
                "CV_MAE_STD": cv_scores.std(),
                **test_metrics,
            }
        )

        print(
            f"CV MAE: {cv_mae:.4f} | "
            f"Test MAE: {test_metrics['MAE']:.4f} | "
            f"Test RMSE: {test_metrics['RMSE']:.4f} | "
            f"Test R2: {test_metrics['R2']:.4f}"
        )

    results_df = pd.DataFrame(results)

    # Select the best model using CV MAE, not test MAE.
    results_df = results_df.sort_values(
        by="CV_MAE",
        ascending=True,
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]

    # Save comparison results.
    results_path = OUTPUT_DIR / "eta_regression_results.csv"
    results_df.to_csv(results_path, index=False)

    # Save complete feature engineering + preprocessing + model pipeline.
    model_path = MODEL_DIR / "eta_pipeline.joblib"
    joblib.dump(
        best_pipeline,
        model_path,
        compress=3,
    )

    print("\nFINAL MODEL COMPARISON")
    print(results_df.to_string(index=False))

    print(f"\nSelected model: {best_model_name}")
    print(f"Results saved: {results_path}")
    print(f"Pipeline saved: {model_path}")

    print("\nPipeline steps:")
    print(list(best_pipeline.named_steps.keys()))


if __name__ == "__main__":
    main()
