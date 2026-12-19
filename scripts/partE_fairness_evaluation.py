from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

# Import required by the saved pipeline
from src.features.build_features import build_features

MODEL_PATH = ROOT_DIR / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT_DIR / "models" / "cancel_threshold.json"
TEST_PATH = ROOT_DIR / "data" / "test.csv"

OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "cancelled"
GROUP_COLUMN = "city"


def calculate_group_metrics(y_true, y_pred):
    """Calculate classification and fairness metrics for one group."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)

    recall = recall_score(y_true, y_pred, zero_division=0)

    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    prediction_rate = float(np.mean(y_pred))

    return {
        "samples": len(y_true),
        "actual_cancellation_rate": round(float(np.mean(y_true)), 4),
        "predicted_cancellation_rate": round(prediction_rate, 4),
        "precision": round(float(precision), 4),
        "recall_tpr": round(float(recall), 4),
        "false_positive_rate": round(float(fpr), 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def calculate_gap(series):
    """Calculate max-min gap across city groups."""

    valid_values = series.dropna()

    if len(valid_values) < 2:
        return None

    return round(
        float(valid_values.max() - valid_values.min()),
        4,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cancellation model and test data...")

    model = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["selected_threshold"])

    test_df = pd.read_csv(TEST_PATH)

    if TARGET not in test_df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    if GROUP_COLUMN not in test_df.columns:
        raise ValueError(f"Missing group column: {GROUP_COLUMN}")

    y_true = test_df[TARGET].astype(int)

    X_test = test_df.drop(columns=[TARGET])

    print("Generating cancellation predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    y_pred = (probabilities >= threshold).astype(int)

    evaluation_df = pd.DataFrame(
        {
            "city": test_df[GROUP_COLUMN].fillna("Unknown").astype(str),
            "actual": y_true,
            "predicted": y_pred,
        }
    )

    results = []

    for city, group in evaluation_df.groupby("city"):
        metrics = calculate_group_metrics(
            group["actual"].to_numpy(),
            group["predicted"].to_numpy(),
        )

        metrics["city"] = city
        results.append(metrics)

    results_df = pd.DataFrame(results)

    metric_columns = [
        "actual_cancellation_rate",
        "predicted_cancellation_rate",
        "precision",
        "recall_tpr",
        "false_positive_rate",
    ]

    fairness_gaps = {
        metric: calculate_gap(results_df[metric]) for metric in metric_columns
    }

    summary = {
        "evaluation": "Cancellation model fairness by city",
        "dataset": "data/test.csv",
        "group_column": GROUP_COLUMN,
        "decision_threshold": threshold,
        "cities_evaluated": len(results_df),
        "total_samples": len(evaluation_df),
        "fairness_gaps_max_minus_min": fairness_gaps,
        "interpretation": (
            "Group-level diagnostic metrics. Differences indicate "
            "potential disparities and require further investigation. "
            "They do not establish discrimination or causation."
        ),
    }

    csv_path = OUTPUT_DIR / "partE_fairness_results.csv"
    results_df.to_csv(csv_path, index=False)

    json_path = OUTPUT_DIR / "partE_fairness_summary.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    report_path = REPORT_DIR / "partE_fairness_evaluation.md"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("# Part E: Fairness Evaluation\n\n")

        file.write("## Evaluation Setup\n\n")
        file.write("- Model: Saved cancellation classification pipeline\n")
        file.write("- Dataset: Test dataset\n")
        file.write(f"- Grouping feature: {GROUP_COLUMN}\n")
        file.write(f"- Decision threshold: {threshold}\n")
        file.write("- Positive class: Cancelled order\n")

        file.write("\n## City-level Results\n\n")
        file.write(results_df.to_markdown(index=False))

        file.write("\n\n## Fairness Gaps\n\n")

        for metric, gap in fairness_gaps.items():
            file.write(f"- {metric}: {gap if gap is not None else 'Not available'}\n")

        file.write(
            "\n## Interpretation and Limitations\n\n"
            "City is used as a geographic grouping variable for a "
            "group-level fairness diagnostic. It is not necessarily "
            "a protected attribute. Differences in metrics may reflect "
            "sample size, class prevalence, or data distribution. "
            "These results alone do not establish discrimination or "
            "causation. Small group sizes can make metrics unstable.\n"
        )

    print("\nFAIRNESS EVALUATION SUMMARY")
    print("---------------------------")
    print(json.dumps(summary, indent=4))

    print("\nCITY-LEVEL METRICS")
    print(results_df.to_string(index=False))

    print("\nGenerated files:")
    print(csv_path)
    print(json_path)
    print(report_path)


if __name__ == "__main__":
    main()
