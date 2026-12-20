# Zomato Order Intelligence Platform

An end-to-end data science and machine learning project focused on food delivery intelligence. This platform analyzes delivery performance, predicts estimated delivery time (ETA), identifies cancellation risks, segments customers, detects anomalies, recommends restaurants, and provides a knowledge-base-driven customer support assistant.

## Acknowledgements

This project uses publicly available open-source Python libraries and tools for data science, machine learning and deployment.

## Project Overview

This project uses a synthetic Zomato-style dataset to build a complete food delivery intelligence platform.

### Key Objectives

- Build a reliable data cleaning and statistical analysis pipeline.
- Predict estimated delivery time using regression models.
- Identify cancellation risks using machine learning and a neural network challenger.
- Segment customers based on their ordering behavior.
- Detect unusual order patterns and anomalies.
- Build a restaurant recommendation system.
- Develop a customer support assistant using hybrid information retrieval and guardrails.
- Deploy prediction services through FastAPI and Docker.
- Evaluate data drift and city-level fairness metrics.

## Technology Stack

**Programming Language**

- Python 3.12

**Data Analysis and Machine Learning**

- NumPy
- Pandas
- SciPy
- Scikit-learn
- XGBoost
- SHAP
- PyTorch
- Joblib

**LLM and Retrieval**

- Sentence Transformers
- ChromaDB
- BM25
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder Reranking
- Hugging Face Transformers

**Backend and Deployment**

- FastAPI
- Uvicorn
- Pydantic
- Docker

**Development Tools**

- Git
- GitHub
- VS Code
- Linux Terminal

## Project Structure

This project was developed as part of a hands-on Machine Learning Capstone Project.

```text
zomato-order-intelligence/
│
├── app/
│   ├── main.py
│   ├── monitoring.py
│   ├── support_assistant.py
│   ├── answer_generator.py
│   ├── llm_judge.py
│   └── test_answer_generator.py
│
├── data/
│   ├── generate_data.py
│   ├── orders.csv
│   ├── customers.csv
│   ├── restaurants.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   └── golden_set.json
│
├── guardrails/
│   ├── input_guardrails.py
│   └── output_guardrails.py
│
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_mlp.pt
│   └── cancel_threshold.json
│
├── outputs/
│   └── Generated evaluation results
│
├── reports/
│   └── Part A, B, C, D and E reports
│
├── scripts/
│   ├── Part A — Data Foundation
│   ├── Part B — Predictive Modelling
│   ├── Part C — Segmentation and Recommendation
│   ├── Part D — Support Assistant
│   └── Part E — Monitoring and Fairness
│
├── src/
│   └── cleaning.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-api.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/PankajSarkar-git/zomato-order-intelligence.git
cd zomato-order-intelligence
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Generate the Dataset (Optional)

The synthetic dataset is already included in the repository. Run this command only if you want to regenerate it:

```bash
python data/generate_data.py
```

**Note:** Regenerating the dataset may overwrite the existing generated CSV and JSON files.

## Running the API Locally

Start the FastAPI application:

```bash
uvicorn app.main:app --reload
```

Open the following URLs:

- API: `http://localhost:8000`
- Swagger API Documentation: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

## Running with Docker

Build the Docker image:

```bash
docker build -t zomato-order-intelligence-api .
```

Start the container:

```bash
docker run -d -p 8000:8000 --name zomato-api zomato-order-intelligence-api
```

Check container logs:

```bash
docker logs zomato-api
```

Stop the container:

```bash
docker stop zomato-api
```

## Project Maintenance

The repository is maintained with a focus on reproducibility, clear documentation and modular code organization.

## Project Parts and Marks

| Part      | Description                                        |   Marks |
| --------- | -------------------------------------------------- | ------: |
| A         | Data Foundation and Statistical Audit              |      10 |
| B         | Predictive Modelling                               |      42 |
| C         | Segmentation, Anomaly Detection and Recommendation |      12 |
| D         | Customer Support Assistant                         |      20 |
| E         | Serving, MLOps and Responsible AI                  |      16 |
| **Total** |                                                    | **100** |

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
git clone https://github.com/PankajSarkar-git/zomato-order-intelligence.git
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

## Part B — Predictive Modelling

**Status: Completed**

Part B implements three predictive models using the Part A training and testing datasets.

### 1. ETA Regression

- Developed a delivery-time regression pipeline.
- Evaluated models using cross-validation.
- Selected Ridge Regression based on cross-validation MAE.

**Test Results:**

| Metric   |         Result |
| -------- | -------------: |
| MAE      | 4.6516 minutes |
| RMSE     | 6.1183 minutes |
| R² Score |         0.8279 |

### 2. Cancellation Risk Classification

- Built a Logistic Regression classifier.
- Addressed class imbalance.
- Evaluated Precision, Recall, F1-score, ROC-AUC and PR-AUC.
- Used a business-oriented classification threshold of 0.10 in the deployed API.

**Test Results:**

| Metric          | Result |
| --------------- | -----: |
| PR-AUC          | 0.2435 |
| ROC-AUC         | 0.7602 |
| Accuracy at 0.5 | 0.9360 |

### 3. Neural Network Challenger

- Implemented a PyTorch neural network.
- Used Batch Normalization, ReLU and weighted Binary Cross-Entropy.
- Applied early stopping using validation PR-AUC.
- Compared the neural network against Logistic Regression.

The neural network achieved higher recall and F1-score at the evaluated threshold, while Logistic Regression achieved higher PR-AUC.

### Part B Files

- `scripts/partB_eta_regression.py`
- `scripts/partB_cancellation_classification.py`
- `scripts/partB_neural_network.py`
- `models/eta_pipeline.joblib`
- `models/cancel_pipeline.joblib`
- `models/cancel_mlp.pt`
- `reports/partB_eta_regression.md`
- `reports/partB_cancel_risk.md`
- `reports/partB_neural_network.md`

## Part C — Segmentation, Anomaly Detection and Recommendation

**Status: Completed**

### 1. Customer Segmentation

- Applied K-Means clustering.
- Evaluated clusters using WCSS and Dunn Index.
- Selected K=3 customer segments.
- Used PCA for dimensionality reduction and cluster analysis.

**Identified Segments:**

| Segment | Customer Type            | Count |
| ------- | ------------------------ | ----: |
| 0       | Premium Night Owls       |   338 |
| 1       | Occasional Budget Diners |   842 |
| 2       | Frequent Deal Seekers    |   620 |

### 2. Anomaly Detection

Implemented and compared three anomaly detection approaches:

- Z-score
- IQR
- Isolation Forest

**Evaluation Results:**

| Method                  | Precision | Recall |     F1 |
| ----------------------- | --------: | -----: | -----: |
| Z-score                 |    1.0000 | 1.0000 | 1.0000 |
| IQR                     |    0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (0.01) |    0.9750 | 0.9750 | 0.9750 |

The evaluation uses the injected anomaly labels in the synthetic dataset.

### 3. Restaurant Recommendation

- Implemented user-mean-centered item-based collaborative filtering.
- Used cosine similarity between restaurants.
- Generated top-5 restaurant recommendations.
- Evaluated recommendations using RMSE.

| Model                              |   RMSE |
| ---------------------------------- | -----: |
| Global Mean Baseline               | 1.1751 |
| Item-Based Collaborative Filtering | 1.0055 |

The collaborative filtering model improved RMSE by approximately 14.44% over the baseline.

### Part C Files

- `scripts/partC_customer_profiles.py`
- `scripts/partC_customer_segmentation.py`
- `scripts/partC_anomaly_detection.py`
- `scripts/partC_recommendation.py`
- `reports/partC_customer_segmentation.md`
- `reports/partC_anomaly_detection.md`
- `reports/partC_recommendation.md`

## Part D — LLM-Based Customer Support Assistant

**Status: Completed**

Developed a customer support assistant using a hybrid Retrieval-Augmented Generation (RAG) pipeline.

### 1. Ticket Classification

- Built a TF-IDF and Logistic Regression ticket classification model.
- Classified tickets into six support categories.
- Evaluated using accuracy, precision, recall, F1-score and confusion matrix.

**Test Results:**

| Metric       | Result |
| ------------ | -----: |
| Test Tickets |    150 |
| Accuracy     |   100% |
| Invalid Rate |     0% |

The evaluation uses synthetic tickets, so these results should not be interpreted as real-world production performance.

### 2. Hybrid Retrieval System

Implemented a hybrid retrieval pipeline using:

- Dense embeddings with Sentence Transformers.
- BM25 keyword retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- ChromaDB persistent vector storage.

**Retrieval Evaluation:**

| Metric                     | Result |
| -------------------------- | -----: |
| Hit@3                      | 0.8750 |
| Mean Reciprocal Rank (MRR) | 0.8438 |
| Knowledge Base Documents   |     18 |

### 3. Grounded Answer Generation and Guardrails

- Generated policy-grounded responses using retrieved support documents.
- Added relevance checks and a fixed refusal response when evidence is insufficient.
- Implemented input and output guardrails.
- Tested prompt injection, harmful requests and unsupported responses.

**Implementation Note:** Answer generation currently uses a template-based approach rather than a fully generative LLM.

### 4. LLM Judge and Human Evaluation

- Implemented a local FLAN-T5-based evaluation component.
- Compared automated judge scores with human evaluations.
- Documented limitations in judge reliability and agreement.

### Part D Files

- `app/support_assistant.py`
- `app/answer_generator.py`
- `app/llm_judge.py`
- `guardrails/input_guardrails.py`
- `guardrails/output_guardrails.py`
- `scripts/partD_build_index.py`
- `scripts/partD_hybrid_retrieval.py`
- `scripts/partD_ticket_triage.py`
- `reports/partD_final_report.md`
- `reports/partD_retrieval_evaluation.md`
- `reports/partD_ticket_triage.md`
- `reports/partD_grounded_answers.md`
- `reports/partD_guardrails.md`
- `reports/partD_human_judge_comparison.md`

## Part E — Deployment, Monitoring and Fairness

**Status: Completed**

### 1. FastAPI Deployment

Developed a REST API using FastAPI to serve trained machine learning models.

**Available Endpoints:**

| Method | Endpoint                | Purpose                       |
| ------ | ----------------------- | ----------------------------- |
| GET    | `/`                     | API information               |
| GET    | `/health`               | Health check                  |
| GET    | `/models/status`        | Model loading status          |
| POST   | `/predict/eta`          | Delivery time prediction      |
| POST   | `/predict/cancellation` | Cancellation risk prediction  |
| GET    | `/monitoring/summary`   | Prediction monitoring summary |

- Integrated trained ETA and cancellation models.
- Added Pydantic request validation.
- Implemented prediction logging.
- Configured the cancellation threshold to 0.10.

### 2. Docker Deployment

- Created a Dockerfile for containerized deployment.
- Added `.dockerignore` to exclude unnecessary files.
- Built and successfully ran the API inside a Docker container.
- Verified model loading and API startup through Docker logs.

**Run with Docker:**

```bash
docker build -t zomato-order-intelligence-api .
docker run -d -p 8000:8000 --name zomato-api zomato-order-intelligence-api
```

API documentation:

`http://localhost:8000/docs`

### 3. Data Drift Monitoring

- Implemented Population Stability Index (PSI).
- Compared training data against test data as an offline reference.
- Evaluated seven input features.
- Applied warning and critical drift thresholds.

**Result:** All seven evaluated features were classified as stable in this offline comparison.

### 4. Fairness Evaluation

- Evaluated cancellation predictions across five cities.
- Compared actual cancellation rates, precision, recall and false positive rates.
- Identified differences in model performance between cities.
- Documented potential disparities and limitations.

This is a group-level diagnostic evaluation, not proof of discrimination or a live production fairness assessment.

### Part E Files

- `app/main.py`
- `app/monitoring.py`
- `scripts/partE_drift_detection.py`
- `scripts/partE_fairness_evaluation.py`
- `Dockerfile`
- `.dockerignore`
- `requirements-api.txt`
- `reports/partE_drift_detection.md`
- `reports/partE_fairness_evaluation.md`

## Project Status

All five parts of the Zomato Order Intelligence Platform have been implemented.

| Part      | Description                                                    |   Marks |
| --------- | -------------------------------------------------------------- | ------: |
| A         | Data Foundation and Statistical Audit                          |      10 |
| B         | ETA Regression, Cancellation Classification and Neural Network |      42 |
| C         | Customer Segmentation, Anomaly Detection and Recommendation    |      12 |
| D         | Support Assistant, Hybrid Retrieval and Guardrails             |      20 |
| E         | FastAPI, Docker, Monitoring, Drift and Fairness                |      16 |
| **Total** |                                                                | **100** |

Implementation, evaluation reports, generated datasets, saved models and deployment files are included in this repository.

Final documentation review and submission verification are in progress.
