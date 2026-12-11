# Part B — ETA Regression

## 1. Objective

The objective of ETA Regression is to predict food delivery time in minutes using historical order information.

## 2. Dataset

- Training records: 9,568
- Testing records: 2,392
- Target variable: `delivery_time_min`
- Missing values handled using Pipeline-based imputation.
- Categorical variables encoded using OneHotEncoder.
- Numerical features scaled using StandardScaler.
- Cross-validation: 5-Fold KFold with shuffle and random state 42.

## 3. Leakage Register and Feature Availability

| Feature             | Decision  | Reason                                                                                      |
| ------------------- | --------- | ------------------------------------------------------------------------------------------- |
| `delivery_time_min` | Target    | This is the prediction target and is not used as an input feature.                          |
| `cancelled`         | Exclude   | Cancellation outcome is not available at order placement.                                   |
| `refund_issued`     | Exclude   | Refund information is only known after order processing.                                    |
| `prep_time_min`     | Exclude   | Actual kitchen preparation time is not guaranteed to be available when the order is placed. |
| `rider_load`        | Exclude   | Rider assignment workload is not guaranteed to be available when the order is placed.       |
| `order_ts`          | Transform | Used to derive time-based features such as hour, day, and month.                            |
| `restaurant_id`     | Transform | Used for train-only restaurant frequency encoding.                                          |

The ETA model excludes `prep_time_min` and `rider_load` to avoid relying on information that may not be available at prediction time.

## 4. Models Evaluated

The following six regression models were trained and evaluated:

1. Linear Regression
2. K-Nearest Neighbors (KNN)
3. Ridge Regression
4. Lasso Regression
5. ElasticNet Regression
6. Random Forest Regression

## 5. Model Performance

| Model             | CV MAE | Test MAE | Test RMSE | Test R² |
| ----------------- | -----: | -------: | --------: | ------: |
| Ridge             | 4.6384 |   4.6516 |    6.1183 |  0.8279 |
| Linear Regression | 4.6385 |   4.6517 |    6.1183 |  0.8279 |
| Lasso             | 4.6415 |   4.6494 |    6.1128 |  0.8282 |
| ElasticNet        | 4.7183 |   4.7274 |    6.2086 |  0.8228 |
| Random Forest     | 4.9398 |   4.9514 |    6.4498 |  0.8088 |
| KNN               | 6.3220 |   6.2161 |    8.1052 |  0.6980 |

## 6. Best Model

Ridge Regression was selected based on the lowest cross-validation MAE of approximately 4.6384 minutes.

Its test MAE was approximately 4.6516 minutes, RMSE was 6.1183 minutes, and R² was 0.8279.

## 7. Saved Artifacts

- Results: `outputs/eta_regression_results.csv`
- Model pipeline: `models/eta_pipeline.joblib`

The saved pipeline includes feature engineering, preprocessing, and the trained Ridge Regression model.

## 8. Conclusion

Ridge Regression achieved the lowest cross-validation MAE among the six evaluated models. The test results indicate that the selected features provide useful information for estimating delivery time.

The model excludes features that may not be available at order placement, reducing the risk of data leakage.
