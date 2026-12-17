from pathlib import Path
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading support tickets...")
    df = pd.read_csv(DATA_PATH)

    required_columns = {"ticket_id", "text", "category"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    df = df.dropna(subset=["text", "category"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    df = df[(df["text"] != "") & (df["category"] != "")]

    print(f"Valid tickets: {len(df)}")
    print(f"Categories: {sorted(df['category'].unique())}")

    class_counts = df["category"].value_counts()

    if len(class_counts) < 2:
        raise ValueError("At least two categories are required.")

    if class_counts.min() < 2:
        raise ValueError(
            "Each category needs at least two tickets for stratified splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["category"],
    )

    print(f"Training tickets: {len(X_train)}")
    print(f"Testing tickets: {len(X_test)}")

    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    stop_words="english",
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    print("\nTraining ticket classification model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    labels = sorted(df["category"].unique())

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    )

    invalid_predictions = sum(prediction not in labels for prediction in predictions)
    invalid_rate = invalid_predictions / len(predictions)

    metrics = {
        "total_tickets": int(len(df)),
        "training_tickets": int(len(X_train)),
        "testing_tickets": int(len(X_test)),
        "accuracy": float(accuracy),
        "invalid_predictions": int(invalid_predictions),
        "invalid_rate": float(invalid_rate),
        "labels": labels,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    output_path = OUTPUT_DIR / "partD_ticket_triage_metrics.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    model_path = OUTPUT_DIR / "partD_ticket_triage_model.joblib"

    import joblib

    joblib.dump(model, model_path)

    print("\n========== TICKET TRIAGE RESULTS ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Invalid rate: {invalid_rate:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(pd.DataFrame(matrix, index=labels, columns=labels))

    print(f"\nMetrics saved: {output_path}")
    print(f"Model saved: {model_path}")


if __name__ == "__main__":
    main()
