from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import shap

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.features.build_features import build_features

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "cancelled"
RANDOM_STATE = 42

FN_COST = 120
FP_COST = 15

for folder in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


def load_data():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET].astype(int)

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    # Frequency counts are calculated from training data only.
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    return X_train, X_test, y_train, y_test, freq_counts


def get_feature_columns(X_train, freq_counts):
    sample = build_features(X_train.head(20), freq_counts)

    categorical = sample.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numeric = [column for column in sample.columns if column not in categorical]

    return numeric, categorical


def build_preprocessor(numeric_features, categorical_features, drop_first=False):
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
                    handle_unknown="ignore",
                    drop="first" if drop_first else None,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_model_pipeline(
    estimator,
    numeric_features,
    categorical_features,
    freq_counts,
    drop_first=False,
    use_smote=False,
):
    steps = [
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
            build_preprocessor(
                numeric_features,
                categorical_features,
                drop_first=drop_first,
            ),
        ),
    ]

    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)))

    steps.append(("model", estimator))

    return ImbPipeline(steps=steps)


def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(y_true, probabilities),
    }


def calculate_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()

    total_cost = (FN_COST * fn) + (FP_COST * fp)
    cost_per_1000 = (total_cost / len(y_true)) * 1000

    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_per_1000": float(cost_per_1000),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def task_9_class_distribution(y_train, y_test, report):
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()

    train_rate = y_train.mean()
    test_rate = y_test.mean()

    dummy_accuracy = max(y_test.value_counts(normalize=True))

    lines = [
        "# Part B — Cancellation Risk Classification",
        "",
        "## Task 9 — Class distribution and baseline",
        "",
        f"- Training not-cancelled: {int(train_counts.get(0, 0))}",
        f"- Training cancelled: {int(train_counts.get(1, 0))}",
        f"- Test not-cancelled: {int(test_counts.get(0, 0))}",
        f"- Test cancelled: {int(test_counts.get(1, 0))}",
        f"- Training cancellation rate / no-skill PR-AUC: {train_rate:.4f}",
        f"- Test cancellation rate: {test_rate:.4f}",
        f"- Never-cancelled dummy accuracy on test: {dummy_accuracy:.4f}",
        "",
        "Accuracy is misleading because the majority class dominates the dataset. "
        "A model can achieve high accuracy while missing most cancellations. "
        "ROC-AUC measures ranking across both classes but can look optimistic "
        "under severe class imbalance. PR-AUC focuses on precision and recall "
        "for the rare cancelled class, so it is the preferred headline metric.",
        "",
    ]

    report.extend(lines)


def task_10_leakage_diagnostic(X_train, X_test, y_train, y_test, report):
    # This diagnostic intentionally uses two unavailable-at-order-time fields.
    # It is never used for model selection or saved as a production model.
    numeric_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "promo_used",
        "refund_issued",
        "delivery_time_min",
    ]
    categorical_columns = ["city", "weather", "payment_mode"]

    diagnostic_preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns,
        drop_first=True,
    )

    diagnostic_model = Pipeline(
        steps=[
            ("preprocessor", diagnostic_preprocessor),
            (
                "model",
                LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            ),
        ]
    )

    diagnostic_columns = numeric_columns + categorical_columns

    diagnostic_model.fit(
        X_train[diagnostic_columns],
        y_train,
    )

    leaky_probabilities = diagnostic_model.predict_proba(X_test[diagnostic_columns])[
        :, 1
    ]

    leaky_roc_auc = roc_auc_score(y_test, leaky_probabilities)

    report.extend(
        [
            "## Task 10 — Leakage diagnostic",
            "",
            f"- Logistic Regression test ROC-AUC with `refund_issued` and "
            f"`delivery_time_min`: **{leaky_roc_auc:.4f}**",
            "",
            "This is an intentionally leaky reporting-only experiment. "
            "`refund_issued` and `delivery_time_min` are not available when "
            "the order is placed, so both are excluded from every valid "
            "cancellation model and from the saved production pipeline.",
            "",
            "### Leakage register",
            "",
            "| Column | Decision | Reason |",
            "|---|---|---|",
            "| order_id | Exclude | Identifier, not a predictive order-time feature. |",
            "| customer_id | Exclude | Identifier; can cause memorization. |",
            "| cancelled | Target | Never included in input features. |",
            "| refund_issued | Exclude | Known only after a cancellation/refund event. |",
            "| delivery_time_min | Exclude | Outcome observed after the order is placed. |",
            "| is_value_outlier | Exclude | Data-quality flag, not an order-time business feature. |",
            "| order_ts | Transform | Used to derive hour, day, month and peak-hour features. |",
            "| restaurant_id | Transform | Replaced with train-only frequency encoding; restaurant data is joined. |",
            "| prep_time_min | Exclude | Actual kitchen preparation time is not guaranteed to be available when the order is placed. |",
            "| rider_load | Exclude | Rider assignment workload is not guaranteed to be available when the order is placed. |",
            "",
        ]
    )

    return leaky_roc_auc


def task_11_logistic_baselines(
    X_train,
    X_test,
    y_train,
    y_test,
    numeric_features,
    categorical_features,
    freq_counts,
    report,
):
    results = []

    for name, class_weight in [
        ("Default Logistic Regression", None),
        ("Balanced Logistic Regression", "balanced"),
    ]:
        estimator = LogisticRegression(
            max_iter=3000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

        model = build_model_pipeline(
            estimator,
            numeric_features,
            categorical_features,
            freq_counts,
            drop_first=True,
        )

        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

        precision_manual = tp / (tp + fp) if (tp + fp) else 0
        recall_manual = tp / (tp + fn) if (tp + fn) else 0
        f1_manual = (
            2 * precision_manual * recall_manual / (precision_manual + recall_manual)
            if (precision_manual + recall_manual)
            else 0
        )

        metrics = calculate_metrics(y_test, probabilities, 0.5)

        assert np.isclose(precision_manual, metrics["Precision"], atol=1e-12)
        assert np.isclose(recall_manual, metrics["Recall"], atol=1e-12)
        assert np.isclose(f1_manual, metrics["F1"], atol=1e-12)

        results.append((name, metrics, (tn, fp, fn, tp)))

        report.extend(
            [
                f"### {name}",
                "",
                f"- Accuracy: {metrics['Accuracy']:.4f}",
                f"- Precision: {metrics['Precision']:.4f}",
                f"- Recall: {metrics['Recall']:.4f}",
                f"- F1: {metrics['F1']:.4f}",
                f"- ROC-AUC: {metrics['ROC_AUC']:.4f}",
                f"- PR-AUC: {metrics['PR_AUC']:.4f}",
                f"- Confusion matrix TN={tn}, FP={fp}, FN={fn}, TP={tp}",
                "",
                "Manual metric verification:",
                f"- Precision = TP / (TP + FP) = {precision_manual:.4f}",
                f"- Recall = TP / (TP + FN) = {recall_manual:.4f}",
                f"- F1 = 2 × Precision × Recall / (Precision + Recall) = {f1_manual:.4f}",
                "- Manual calculations match scikit-learn metrics.",
                "",
            ]
        )

        if name == "Default Logistic Regression":
            five = pd.DataFrame(
                {
                    "test_order_index": X_test.index[:5],
                    "actual_cancelled": y_test.iloc[:5].values,
                    "predicted_class": predictions[:5],
                    "cancel_probability": probabilities[:5],
                }
            )

            report.extend(
                [
                    "Five test-order predictions from default Logistic Regression:",
                    "",
                    five.to_markdown(index=False),
                    "",
                ]
            )

    return results


def task_12_cross_validation(
    X_train,
    y_train,
    numeric_features,
    categorical_features,
    freq_counts,
    report,
):
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    models = {
        "Logistic Regression": build_model_pipeline(
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            numeric_features,
            categorical_features,
            freq_counts,
            drop_first=True,
        ),
        "Logistic Regression Balanced": build_model_pipeline(
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            numeric_features,
            categorical_features,
            freq_counts,
            drop_first=True,
        ),
        "Logistic Regression + SMOTE": build_model_pipeline(
            LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            numeric_features,
            categorical_features,
            freq_counts,
            drop_first=True,
            use_smote=True,
        ),
        "Random Forest Balanced": build_model_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            numeric_features,
            categorical_features,
            freq_counts,
        ),
        "XGBoost": build_model_pipeline(
            XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            numeric_features,
            categorical_features,
            freq_counts,
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    rows = []

    for name, model in models.items():
        print(f"\n5-fold CV: {name}")

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        row = {
            "Model": name,
            "Mean_Precision": scores["test_precision"].mean(),
            "Mean_Recall": scores["test_recall"].mean(),
            "Mean_F1": scores["test_f1"].mean(),
            "Mean_PR_AUC": scores["test_pr_auc"].mean(),
            "Std_PR_AUC": scores["test_pr_auc"].std(ddof=1),
            "Mean_ROC_AUC": scores["test_roc_auc"].mean(),
        }

        rows.append(row)

        print(f"PR-AUC: {row['Mean_PR_AUC']:.4f} " f"+/- {row['Std_PR_AUC']:.4f}")

    results_df = (
        pd.DataFrame(rows)
        .sort_values("Mean_PR_AUC", ascending=False)
        .reset_index(drop=True)
    )

    results_df.to_csv(
        OUTPUT_DIR / "cancellation_cv_results.csv",
        index=False,
    )

    best_name = results_df.iloc[0]["Model"]
    best_model = models[best_name]

    top_mean = results_df.iloc[0]["Mean_PR_AUC"]
    top_std = results_df.iloc[0]["Std_PR_AUC"]

    near_tie = (
        len(results_df) > 1 and (top_mean - results_df.iloc[1]["Mean_PR_AUC"]) < top_std
    )

    report.extend(
        [
            "## Task 12 — Stratified 5-fold cross-validation",
            "",
            "All five approaches use the same shuffled StratifiedKFold splits "
            "with random_state=42. SMOTE is applied only inside each training "
            "fold through an imbalanced-learn pipeline.",
            "",
            results_df.to_markdown(index=False, floatfmt=".4f"),
            "",
            f"Selected model by mean CV PR-AUC: **{best_name}**.",
            "",
        ]
    )

    if near_tie:
        report.append(
            "The top two mean PR-AUC scores differ by less than one fold "
            "standard deviation of the selected model. This is a near-tie; "
            "the model with the highest mean CV PR-AUC is selected by the "
            "predefined criterion."
        )
        report.append("")

    return best_name, best_model, results_df


def task_13_decision_tree(
    X_train,
    X_test,
    y_train,
    y_test,
    numeric_features,
    categorical_features,
    freq_counts,
    report,
):
    def make_tree(max_depth=None, min_samples_leaf=1):
        return build_model_pipeline(
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=RANDOM_STATE,
            ),
            numeric_features,
            categorical_features,
            freq_counts,
        )

    unpruned = make_tree()
    unpruned.fit(X_train, y_train)

    unpruned_train_prob = unpruned.predict_proba(X_train)[:, 1]
    unpruned_test_prob = unpruned.predict_proba(X_test)[:, 1]

    unpruned_train_pr = average_precision_score(y_train, unpruned_train_prob)
    unpruned_test_pr = average_precision_score(y_test, unpruned_test_prob)

    root_gini_manual = 1 - ((y_train.value_counts(normalize=True) ** 2).sum())
    root_gini_sklearn = unpruned.named_steps["model"].tree_.impurity[0]

    assert abs(root_gini_manual - root_gini_sklearn) < 1e-9

    pruned = make_tree(max_depth=4, min_samples_leaf=50)
    pruned.fit(X_train, y_train)

    pruned_train_prob = pruned.predict_proba(X_train)[:, 1]
    pruned_test_prob = pruned.predict_proba(X_test)[:, 1]

    pruned_train_pr = average_precision_score(y_train, pruned_train_prob)
    pruned_test_pr = average_precision_score(y_test, pruned_test_prob)

    unpruned_gap = unpruned_train_pr - unpruned_test_pr
    pruned_gap = pruned_train_pr - pruned_test_pr

    feature_names = pruned.named_steps["preprocessor"].get_feature_names_out()

    rules = export_text(
        pruned.named_steps["model"],
        feature_names=list(feature_names),
        max_depth=4,
    )

    report.extend(
        [
            "## Task 13 — Decision Tree and pruning",
            "",
            "| Metric | Unpruned tree | Pruned tree |",
            "|---|---:|---:|",
            f"| Train PR-AUC | {unpruned_train_pr:.4f} | {pruned_train_pr:.4f} |",
            f"| Test PR-AUC | {unpruned_test_pr:.4f} | {pruned_test_pr:.4f} |",
            f"| Train-test PR-AUC gap | {unpruned_gap:.4f} | {pruned_gap:.4f} |",
            "",
            f"- Manual root Gini: {root_gini_manual:.10f}",
            f"- scikit-learn root Gini: {root_gini_sklearn:.10f}",
            "- Manual and scikit-learn root Gini values match within 1e-9.",
            "",
            "Pruned tree rules (maximum depth 4):",
            "",
            "```text",
            rules,
            "```",
            "",
        ]
    )


def task_14_threshold_optimization(
    best_model,
    X_train,
    X_test,
    y_train,
    y_test,
    report,
):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probabilities = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)

    threshold_results = [
        calculate_cost(y_train, oof_probabilities, threshold)
        for threshold in thresholds
    ]

    threshold_df = pd.DataFrame(threshold_results)
    threshold_df.to_csv(
        OUTPUT_DIR / "cancellation_threshold_sweep.csv",
        index=False,
    )

    best_row = threshold_df.loc[threshold_df["cost_per_1000"].idxmin()]
    best_threshold = float(best_row["threshold"])
    best_model.fit(X_train, y_train)

    test_probabilities = best_model.predict_proba(X_test)[:, 1]

    at_050 = calculate_cost(y_test, test_probabilities, 0.50)
    optimized = calculate_cost(y_test, test_probabilities, best_threshold)

    threshold_data = {
        "selected_threshold": best_threshold,
        "selection_method": "Minimum expected cost on training OOF predictions",
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "oof_cost_per_1000_orders_inr": float(best_row["cost_per_1000"]),
    }

    with open(MODEL_DIR / "cancel_threshold.json", "w") as file:
        json.dump(threshold_data, file, indent=4)

    report.extend(
        [
            "## Task 14 — Business-cost threshold optimization",
            "",
            f"- False Negative cost: ₹{FN_COST}",
            f"- False Positive cost: ₹{FP_COST}",
            "- Threshold candidates: 0.05 to 0.95, step 0.01.",
            "- Threshold selected using training out-of-fold probabilities only.",
            f"- Selected threshold: **{best_threshold:.2f}**",
            "",
            "| Test metric | Threshold 0.50 | Optimized threshold |",
            "|---|---:|---:|",
            f"| Cost per 1,000 orders | ₹{at_050['cost_per_1000']:.2f} | ₹{optimized['cost_per_1000']:.2f} |",
            f"| Precision | {at_050['precision']:.4f} | {optimized['precision']:.4f} |",
            f"| Recall | {at_050['recall']:.4f} | {optimized['recall']:.4f} |",
            f"| TN | {at_050['tn']} | {optimized['tn']} |",
            f"| FP | {at_050['fp']} | {optimized['fp']} |",
            f"| FN | {at_050['fn']} | {optimized['fn']} |",
            f"| TP | {at_050['tp']} | {optimized['tp']} |",
            "",
            "The test set was not used to choose the threshold. It was used "
            "only once to evaluate the threshold selected from training OOF predictions.",
            "",
        ]
    )

    return best_threshold


def task_15_shap(
    X_train,
    X_test,
    y_train,
    numeric_features,
    categorical_features,
    freq_counts,
    report,
):
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    xgb_pipeline = build_model_pipeline(
        XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=negative_count / positive_count,
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        numeric_features,
        categorical_features,
        freq_counts,
    )

    xgb_pipeline.fit(X_train, y_train)

    X_test_features = build_features(X_test, freq_counts)
    X_test_transformed = xgb_pipeline.named_steps["preprocessor"].transform(
        X_test_features
    )

    if hasattr(X_test_transformed, "toarray"):
        X_test_transformed = X_test_transformed.toarray()

    model = xgb_pipeline.named_steps["model"]
    feature_names = xgb_pipeline.named_steps["preprocessor"].get_feature_names_out()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = np.asarray(base_value).reshape(-1)[-1]
    base_value = float(base_value)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Mean_Absolute_SHAP": mean_abs_shap,
        }
    ).sort_values("Mean_Absolute_SHAP", ascending=False)

    importance.head(5).to_csv(
        OUTPUT_DIR / "cancellation_shap_top5.csv",
        index=False,
    )

    raw_margin = model.predict(X_test_transformed, output_margin=True)

    # Choose highest-risk, median-risk and lowest-risk test orders.
    xgb_probabilities = model.predict_proba(X_test_transformed)[:, 1]
    order = np.argsort(xgb_probabilities)

    selected_indices = [
        int(order[-1]),
        int(order[len(order) // 2]),
        int(order[0]),
    ]
    labels = ["Highest risk", "Near median risk", "Lowest risk"]

    report.extend(
        [
            "## Task 15 — SHAP explanations",
            "",
            "XGBoost is used as the tree-based SHAP explainer model.",
            "",
            "Top five features by mean absolute SHAP value:",
            "",
            importance.head(5).to_markdown(index=False, floatfmt=".5f"),
            "",
        ]
    )

    for label, index in zip(labels, selected_indices):
        contributions = shap_values[index]
        reconstructed_margin = base_value + contributions.sum()

        assert np.isclose(
            reconstructed_margin,
            raw_margin[index],
            atol=1e-4,
        )

        top_indices = np.argsort(np.abs(contributions))[::-1][:3]

        report.extend(
            [
                f"### {label} test order",
                "",
                f"- XGBoost cancellation probability: {xgb_probabilities[index]:.4f}",
                f"- SHAP base value (raw margin): {base_value:.5f}",
                f"- Sum of base value and SHAP contributions: {reconstructed_margin:.5f}",
                "- Top three feature contributions:",
                "",
            ]
        )

        for feature_index in top_indices:
            report.append(
                f"  - `{feature_names[feature_index]}`: "
                f"{contributions[feature_index]:+.5f}"
            )

        report.extend(
            [
                "",
                "Positive SHAP contributions increase the model's raw cancellation "
                "score; negative contributions decrease it. These are model "
                "associations, not proof of causation.",
                "",
            ]
        )


def main():
    report = []

    X_train, X_test, y_train, y_test, freq_counts = load_data()

    numeric_features, categorical_features = get_feature_columns(X_train, freq_counts)

    print("TRAINING DATA:", X_train.shape)
    print("TEST DATA:", X_test.shape)
    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())
    print("\nEngineered numeric features:", len(numeric_features))
    print("Engineered categorical features:", len(categorical_features))

    task_9_class_distribution(y_train, y_test, report)

    print("\nTask 10: Leakage diagnostic...")
    task_10_leakage_diagnostic(X_train, X_test, y_train, y_test, report)

    print("\nTask 11: Logistic Regression baselines...")
    task_11_logistic_baselines(
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_features,
        categorical_features,
        freq_counts,
        report,
    )

    print("\nTask 12: Five-model cross-validation...")
    best_name, best_model, cv_results = task_12_cross_validation(
        X_train,
        y_train,
        numeric_features,
        categorical_features,
        freq_counts,
        report,
    )

    print("\nTask 13: Decision Tree analysis...")
    task_13_decision_tree(
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_features,
        categorical_features,
        freq_counts,
        report,
    )

    print("\nTask 14: Threshold optimization...")
    best_threshold = task_14_threshold_optimization(
        best_model,
        X_train,
        X_test,
        y_train,
        y_test,
        report,
    )

    print("\nTask 15: SHAP explanations...")
    task_15_shap(
        X_train,
        X_test,
        y_train,
        numeric_features,
        categorical_features,
        freq_counts,
        report,
    )

    print("\nRefitting selected model on full training data...")
    best_model.fit(X_train, y_train)

    pipeline_path = MODEL_DIR / "cancel_pipeline.joblib"
    joblib.dump(best_model, pipeline_path, compress=3)

    pipeline_size_mb = pipeline_path.stat().st_size / (1024 * 1024)

    report.extend(
        [
            "## Task 16 — Saved cancellation pipeline",
            "",
            f"- Selected CV model: {best_name}",
            f"- Pipeline path: `models/cancel_pipeline.joblib`",
            f"- Pipeline size: {pipeline_size_mb:.4f} MB",
            f"- Threshold path: `models/cancel_threshold.json`",
            "",
            "The saved pipeline starts with the `build_features` FunctionTransformer. "
            "Its restaurant frequency counts were calculated from training data only. "
            "The preprocessing and model are fitted on the training split.",
            "",
        ]
    )

    if pipeline_size_mb >= 25:
        warnings.warn("Saved cancellation pipeline is 25 MB or larger.")

    report_path = REPORT_DIR / "partB_cancel_risk.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\nCANCELLATION CLASSIFICATION COMPLETE")
    print("Selected model:", best_name)
    print(f"Selected threshold: {best_threshold:.2f}")
    print(f"Pipeline size: {pipeline_size_mb:.4f} MB")
    print("CV results:", OUTPUT_DIR / "cancellation_cv_results.csv")
    print("SHAP top 5:", OUTPUT_DIR / "cancellation_shap_top5.csv")
    print("Pipeline:", pipeline_path)
    print("Threshold:", MODEL_DIR / "cancel_threshold.json")
    print("Report:", report_path)


if __name__ == "__main__":
    main()
