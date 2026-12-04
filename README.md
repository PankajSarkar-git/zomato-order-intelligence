# Zomato Order Intelligence Platform

An end-to-end data science and machine learning project focused on food delivery intelligence. The platform aims to analyze delivery performance, predict estimated delivery time (ETA), identify cancellation risks, detect unusual orders, understand customer behavior, and develop an intelligent customer support assistant.

## Project Overview

This project uses a synthetic Zomato-style dataset to build a data-driven food delivery intelligence platform.

### Key Objectives

- Analyze food delivery order patterns and business performance.
- Predict estimated delivery time (ETA).
- Identify orders with a high risk of cancellation.
- Detect unusual order patterns and anomalies.
- Understand customer behavior and restaurant performance.
- Develop an intelligent support assistant using a knowledge base.
- Build responsible, reproducible machine learning workflows.

## Technology Stack

- Python 3.11 / 3.12
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Tabulate
- Git and GitHub

## Repository Structure

```text

zomato-order-intelligence/
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   ├── test_imputed.csv
│   └── train_merged.csv
│
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── data/
│   │   └── __init__.py
│   ├── evaluation/
│   │   └── __init__.py
│   ├── features/
│   │   └── __init__.py
│   ├── models/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
│
├── scripts/
│   ├── partA_train_test_split.py
│   ├── partA_data_merging.py
│   ├── partA_pandas_aggregation.py
│   ├── partA_numpy_verification.py
│   ├── partA_eda.py
│   ├── partA_data_quality.py
│   └── partA_hypothesis_testing.py
│
├── outputs/
├── reports/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md

```

## Dataset Description

All source datasets are synthetically generated using `data/generate_data.py` with a fixed random seed of 2026.

### Main Dataset: orders.csv

| Column            | Description                                    |
| ----------------- | ---------------------------------------------- |
| order_id          | Unique order identifier                        |
| customer_id       | Customer identifier                            |
| restaurant_id     | Restaurant identifier                          |
| order_ts          | Order timestamp                                |
| city              | Customer/order city                            |
| items             | Number of items ordered                        |
| order_value_inr   | Order value in Indian Rupees                   |
| distance_km       | Restaurant-to-customer distance                |
| prep_time_min     | Restaurant food preparation time               |
| rider_load        | Number of orders already assigned to the rider |
| weather           | Weather conditions                             |
| payment_mode      | Payment method                                 |
| promo_used        | Whether a promotion was used (0/1)             |
| delivery_time_min | Actual delivery time in minutes                |
| cancelled         | Whether the order was cancelled (0/1)          |
| refund_issued     | Whether a refund was issued (0/1)              |

**Note:** `refund_issued` is an intentionally leaky feature and must not be used as a predictor when building models.

### Other Source Datasets

| File              | Description                                                               |
| ----------------- | ------------------------------------------------------------------------- |
| restaurants.csv   | Restaurant information, cuisine, ratings, preparation time and price tier |
| customers.csv     | Customer information and behavioral attributes                            |
| anomaly_truth.csv | Reference order IDs for 120 injected anomalous baskets                    |
| interactions.csv  | User-restaurant rating interactions                                       |
| tickets.csv       | Customer support tickets and their categories                             |
| help_center.json  | 18 customer support policy documents                                      |
| golden_set.json   | 16 evaluation questions with expected document IDs                        |

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd zomato-order-intelligence
```

### 2. Create a virtual environment

Use Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv
```

### 3. Activate the virtual environment

Linux / macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Data Generation

Run the generator from the project root:

```bash
python data/generate_data.py
```

The generator creates eight source datasets inside the `data/` directory.

## Part A — Data Foundation and Statistical Audit

**Status: Completed**

Part A establishes the data foundation, performs preprocessing, explores delivery patterns, and conducts statistical analysis.

### 1. Data Cleaning

Implemented in `src/cleaning.py`.

Completed operations:

- Removed exact duplicate records.
- Standardized string values and city names.
- Converted Bangalore to Bengaluru.
- Handled literal `NA` weather values as missing values.
- Converted INR-formatted order values into numeric values.
- Parsed timestamps using two explicitly specified formats.
- Removed impossible records with zero items or negative distances.
- Preserved missing values for subsequent imputation.
- Added validation assertions and cleaning audit logs.

### Data Cleaning Results

| Cleaning Stage           |   Rows | Missing Cells |
| ------------------------ | -----: | ------------: |
| Raw Dataset              | 12,400 |         1,245 |
| Duplicate Removal        | 12,000 |         1,200 |
| String Standardization   | 12,000 |         1,440 |
| Type Correction          | 12,000 |         1,440 |
| Impossible Value Removal | 11,960 |         1,437 |

Detailed audit report: `reports/partA_data_audit.md`

### 2. Train-Test Split

Implemented in `scripts/partA_train_test_split.py`.

- Applied an 80:20 train-test split.
- Used `random_state=42`.
- Applied stratification on the `cancelled` target column.
- Training dataset: 9,568 rows.
- Testing dataset: 2,392 rows.
- Verified no duplicate or overlapping order IDs between the splits.
- Preserved the cancellation distribution across both datasets.

### 3. Outlier Detection and Imputation

- Calculated IQR fences using the training dataset only.
- Applied the training-derived fences to both training and testing datasets.
- Flagged outliers without removing records.
- Imputed numeric missing values using training medians.
- Imputed missing weather values using the training mode.
- Verified zero missing values after imputation.

**Outlier results:**

| Dataset  | Outlier Records |
| -------- | --------------: |
| Training |             124 |
| Testing  |              30 |

### 4. Data Merging

Implemented in `scripts/partA_data_merging.py`.

- Merged the imputed training data with restaurant information.
- Merged customer behavioral attributes.
- Used left joins and verified matching records.
- Checked that the merged dataset retained all 9,568 training records.

Output: `data/train_merged.csv`

### 5. Pandas Aggregation

Implemented in `scripts/partA_pandas_aggregation.py`.

Performed business-level aggregations:

- Average delivery time by city.
- Order count and cancellation rate by city.
- Average delivery time and cancellation rate by weather.
- Percentage of orders with delivery time above 60 minutes by city.

Generated outputs:

- `outputs/city_summary.csv`
- `outputs/weather_summary.csv`
- `outputs/city_late_summary.csv`

### 6. NumPy Verification

Implemented in `scripts/partA_numpy_verification.py`.

- Recalculated city-level delivery metrics using NumPy.
- Generated a city-weather order count matrix.
- Compared NumPy results with Pandas aggregations.
- Verified matching results using numerical tolerance.

Output: `outputs/city_weather_matrix.csv`

### 7. Exploratory Data Analysis

Implemented in `scripts/partA_eda.py`.

Completed analysis:

- Examined feature skewness before and after log transformation.
- Calculated correlations with delivery time.
- Identified the top three correlated features.
- Generated a full correlation matrix.

Key findings:

| Feature       | Correlation with Delivery Time |
| ------------- | -----------------------------: |
| distance_km   |                         0.7820 |
| prep_time_min |                         0.3703 |
| avg_prep_min  |                         0.3310 |

Generated outputs:

- `outputs/skewness_analysis.csv`
- `outputs/top_3_correlations.csv`
- `outputs/correlation_matrix.csv`

### 8. Data Quality Assessment

Implemented in `scripts/partA_data_quality.py`.

Evaluated data quality across four dimensions:

- Accuracy
- Completeness
- Consistency
- Timeliness

Generated outputs:

- `outputs/data_quality_report.csv`
- `reports/partA_data_quality.md`

### 9. Statistical Hypothesis Testing

Implemented in `scripts/partA_hypothesis_testing.py`.

Conducted statistical tests at a 5% significance level.

| Analysis                     | Statistical Test |       P-value | Decision          |
| ---------------------------- | ---------------- | ------------: | ----------------- |
| Clear vs Rain delivery time  | Mann-Whitney U   | 3.996 × 10⁻¹⁵ | Reject H0         |
| Delivery time across cities  | Kruskal-Wallis   |        0.5589 | Fail to reject H0 |
| Payment mode vs Cancellation | Chi-square       | 2.917 × 10⁻³⁹ | Reject H0         |

Also calculated a 95% confidence interval for average delivery time:

- Sample mean: 53.92 minutes
- 95% confidence interval: 53.62–54.21 minutes

Generated outputs:

- `outputs/hypothesis_test_results.csv`
- `outputs/chi_square_observed.csv`
- `outputs/chi_square_expected.csv`
- `outputs/city_normality_results.csv`
- `reports/partA_statistical_analysis.md`

**Statistical interpretation:** These tests identify associations and differences in the observed data. They do not establish causation.

## Running Part A Scripts

Run commands from the repository root with the virtual environment activated.

```bash
python -m scripts.partA_train_test_split
python -m scripts.partA_data_merging
python -m scripts.partA_pandas_aggregation
python -m scripts.partA_numpy_verification
python -m scripts.partA_eda
python -m scripts.partA_data_quality
python -m scripts.partA_hypothesis_testing
```

## Reproducibility

The project uses fixed random seeds wherever required.

- Data generation seed: 2026
- Train-test split seed: 42

Scripts should be executed from the repository root using Python module execution (`python -m scripts.<module_name>`).

## Project Status

The project is being developed in multiple parts. Part A — Data Foundation and Statistical Audit — is completed.

Further work will include:

- ETA regression modeling.
- Cancellation-risk classification.
- Neural network challenger model.
- Customer segmentation.
- Anomaly detection.
- Recommendation system.
- LLM-powered customer support assistant.
- FastAPI deployment, Docker, monitoring, drift detection, and fairness evaluation.
