# Part B — Cancellation Risk Classification

## Task 9 — Class distribution and baseline

- Training not-cancelled: 8942
- Training cancelled: 626
- Test not-cancelled: 2235
- Test cancelled: 157
- Training cancellation rate / no-skill PR-AUC: 0.0654
- Test cancellation rate: 0.0656
- Never-cancelled dummy accuracy on test: 0.9344

Accuracy is misleading because the majority class dominates the dataset. A model can achieve high accuracy while missing most cancellations. ROC-AUC measures ranking across both classes but can look optimistic under severe class imbalance. PR-AUC focuses on precision and recall for the rare cancelled class, so it is the preferred headline metric.

## Task 10 — Leakage diagnostic

- Logistic Regression test ROC-AUC with `refund_issued` and `delivery_time_min`: **0.9978**

This is an intentionally leaky reporting-only experiment. `refund_issued` and `delivery_time_min` are not available when the order is placed, so both are excluded from every valid cancellation model and from the saved production pipeline.

### Leakage register

| Column | Decision | Reason |
|---|---|---|
| order_id | Exclude | Identifier, not a predictive order-time feature. |
| customer_id | Exclude | Identifier; can cause memorization. |
| cancelled | Target | Never included in input features. |
| refund_issued | Exclude | Known only after a cancellation/refund event. |
| delivery_time_min | Exclude | Outcome observed after the order is placed. |
| is_value_outlier | Exclude | Data-quality flag, not an order-time business feature. |
| order_ts | Transform | Used to derive hour, day, month and peak-hour features. |
| restaurant_id | Transform | Replaced with train-only frequency encoding; restaurant data is joined. |
| prep_time_min | Exclude | Actual kitchen preparation time is not guaranteed to be available when the order is placed. |
| rider_load | Exclude | Rider assignment workload is not guaranteed to be available when the order is placed. |

### Default Logistic Regression

- Accuracy: 0.9360
- Precision: 0.7000
- Recall: 0.0446
- F1: 0.0838
- ROC-AUC: 0.7602
- PR-AUC: 0.2435
- Confusion matrix TN=2232, FP=3, FN=150, TP=7

Manual metric verification:
- Precision = TP / (TP + FP) = 0.7000
- Recall = TP / (TP + FN) = 0.0446
- F1 = 2 × Precision × Recall / (Precision + Recall) = 0.0838
- Manual calculations match scikit-learn metrics.

Five test-order predictions from default Logistic Regression:

|   test_order_index |   actual_cancelled |   predicted_class |   cancel_probability |
|-------------------:|-------------------:|------------------:|---------------------:|
|                  0 |                  0 |                 0 |            0.0307168 |
|                  1 |                  0 |                 0 |            0.0429558 |
|                  2 |                  0 |                 0 |            0.0213625 |
|                  3 |                  0 |                 0 |            0.0200572 |
|                  4 |                  1 |                 0 |            0.142764  |

### Balanced Logistic Regression

- Accuracy: 0.7178
- Precision: 0.1481
- Recall: 0.6943
- F1: 0.2441
- ROC-AUC: 0.7619
- PR-AUC: 0.2397
- Confusion matrix TN=1608, FP=627, FN=48, TP=109

Manual metric verification:
- Precision = TP / (TP + FP) = 0.1481
- Recall = TP / (TP + FN) = 0.6943
- F1 = 2 × Precision × Recall / (Precision + Recall) = 0.2441
- Manual calculations match scikit-learn metrics.

## Task 12 — Stratified 5-fold cross-validation

All five approaches use the same shuffled StratifiedKFold splits with random_state=42. SMOTE is applied only inside each training fold through an imbalanced-learn pipeline.

| Model                        |   Mean_Precision |   Mean_Recall |   Mean_F1 |   Mean_PR_AUC |   Std_PR_AUC |   Mean_ROC_AUC |
|:-----------------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| Logistic Regression          |           0.3071 |        0.0144 |    0.0274 |        0.2026 |       0.0211 |         0.7420 |
| Logistic Regression Balanced |           0.1350 |        0.6470 |    0.2233 |        0.1975 |       0.0200 |         0.7404 |
| Logistic Regression + SMOTE  |           0.1342 |        0.6374 |    0.2216 |        0.1951 |       0.0155 |         0.7380 |
| Random Forest Balanced       |           0.3186 |        0.0447 |    0.0779 |        0.1852 |       0.0133 |         0.7171 |
| XGBoost                      |           0.1872 |        0.3978 |    0.2541 |        0.1846 |       0.0182 |         0.7219 |

Selected model by mean CV PR-AUC: **Logistic Regression**.

The top two mean PR-AUC scores differ by less than one fold standard deviation of the selected model. This is a near-tie; the model with the highest mean CV PR-AUC is selected by the predefined criterion.

## Task 13 — Decision Tree and pruning

| Metric | Unpruned tree | Pruned tree |
|---|---:|---:|
| Train PR-AUC | 1.0000 | 0.1889 |
| Test PR-AUC | 0.0777 | 0.2004 |
| Train-test PR-AUC gap | 0.9223 | -0.0115 |

- Manual root Gini: 0.1222916096
- scikit-learn root Gini: 0.1222916096
- Manual and scikit-learn root Gini values match within 1e-9.

Pruned tree rules (maximum depth 4):

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__distance_km <= 0.27
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  0.27
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |--- numeric__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.05
|   |   |   |--- numeric__price_tier <= 0.75
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__price_tier >  0.75
|   |   |   |   |--- class: 0
|--- numeric__distance_km >  1.52
|   |--- categorical__weather_heavy_rain <= 0.50
|   |   |--- numeric__order_value_inr <= -0.15
|   |   |   |--- numeric__day_of_week <= 0.24
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__day_of_week >  0.24
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.15
|   |   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__weather_heavy_rain >  0.50
|   |   |--- class: 0

```

## Task 14 — Business-cost threshold optimization

- False Negative cost: ₹120
- False Positive cost: ₹15
- Threshold candidates: 0.05 to 0.95, step 0.01.
- Threshold selected using training out-of-fold probabilities only.
- Selected threshold: **0.10**

| Test metric | Threshold 0.50 | Optimized threshold |
|---|---:|---:|
| Cost per 1,000 orders | ₹7543.90 | ₹5882.11 |
| Precision | 0.7000 | 0.1935 |
| Recall | 0.0446 | 0.5287 |
| TN | 2232 | 1889 |
| FP | 3 | 346 |
| FN | 150 | 74 |
| TP | 7 | 83 |

The test set was not used to choose the threshold. It was used only once to evaluate the threshold selected from training OOF predictions.

## Task 15 — SHAP explanations

XGBoost is used as the tree-based SHAP explainer model.

Top five features by mean absolute SHAP value:

| Feature                       |   Mean_Absolute_SHAP |
|:------------------------------|---------------------:|
| numeric__distance_km          |              0.51496 |
| numeric__order_value_inr      |              0.47871 |
| categorical__payment_mode_cod |              0.42068 |
| numeric__promo_used           |              0.28408 |
| numeric__avg_prep_min         |              0.19547 |

### Highest risk test order

- XGBoost cancellation probability: 0.9408
- SHAP base value (raw margin): 0.11824
- Sum of base value and SHAP contributions: 2.76521
- Top three feature contributions:

  - `numeric__distance_km`: +0.99872
  - `categorical__payment_mode_cod`: +0.66755
  - `numeric__hour_sin`: +0.23178

Positive SHAP contributions increase the model's raw cancellation score; negative contributions decrease it. These are model associations, not proof of causation.

### Near median risk test order

- XGBoost cancellation probability: 0.2024
- SHAP base value (raw margin): 0.11824
- Sum of base value and SHAP contributions: -1.37166
- Top three feature contributions:

  - `numeric__items`: -0.60596
  - `categorical__payment_mode_cod`: -0.36406
  - `numeric__distance_km`: -0.32857

Positive SHAP contributions increase the model's raw cancellation score; negative contributions decrease it. These are model associations, not proof of causation.

### Lowest risk test order

- XGBoost cancellation probability: 0.0064
- SHAP base value (raw margin): 0.11824
- Sum of base value and SHAP contributions: -5.05063
- Top three feature contributions:

  - `numeric__avg_prep_min`: -1.90394
  - `numeric__promo_used`: -0.58869
  - `numeric__order_value_inr`: -0.53693

Positive SHAP contributions increase the model's raw cancellation score; negative contributions decrease it. These are model associations, not proof of causation.

## Task 16 — Saved cancellation pipeline

- Selected CV model: Logistic Regression
- Pipeline path: `models/cancel_pipeline.joblib`
- Pipeline size: 0.0035 MB
- Threshold path: `models/cancel_threshold.json`

The saved pipeline starts with the `build_features` FunctionTransformer. Its restaurant frequency counts were calculated from training data only. The preprocessing and model are fitted on the training split.
