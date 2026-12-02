# Zomato Order Intelligence Platform

An end-to-end data science and machine learning project focused on food delivery intelligence. The platform aims to analyze delivery performance, predict delivery time, identify cancellation risks, detect unusual orders, and build an intelligent customer support assistant.

## Project Overview

The project uses a synthetic Zomato-style dataset to develop a data-driven food delivery intelligence platform.

### Key Objectives

- Analyze food delivery order patterns and business performance.
- Predict estimated delivery time (ETA).
- Identify orders with a high risk of cancellation.
- Detect unusual order patterns and anomalies.
- Understand customer behavior and restaurant performance.
- Develop an intelligent support assistant using a knowledge base.
- Build responsible and reproducible ML workflows.

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook
- Matplotlib
- Seaborn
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
│   └── golden_set.json
│
├── notebooks/
├── src/
│   └── cleaning.py
│
├── scripts/
├── experiments/
├── models/
├── outputs/
├── reports/
│   └── partA_data_audit.md
│
├── prompts/
├── app/
├── guardrails/
├── tests/
├── docs/
│
├── requirements.txt
└── README.md
```

## Dataset Description

All datasets are synthetically generated using `data/generate_data.py` with a fixed random seed of 2026.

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

### Other Datasets

| File              | Description                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------- |
| restaurants.csv   | Restaurant information, cuisine, ratings, preparation time and price tier                     |
| customers.csv     | Customer information and behavioral attributes                                                |
| anomaly_truth.csv | Reference order IDs for 120 injected anomalous baskets; used for anomaly detection evaluation |
| interactions.csv  | User-restaurant rating interactions                                                           |
| tickets.csv       | Customer support tickets and their categories                                                 |
| help_center.json  | 18 customer support policy documents                                                          |
| golden_set.json   | 16 evaluation questions with their expected document IDs                                      |

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd zomato-order-intelligence
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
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

Run the following command from the project root:

```bash
python data/generate_data.py
```

The generator creates all eight source datasets inside the `data/` directory.

## Project Progress

### Part A — Data Foundation and Statistical Audit

**Current progress: Data cleaning and audit logging implemented.**

Completed work:

- Generated the synthetic datasets.
- Removed exact duplicate records.
- Standardized city names and string values.
- Converted order values into numeric format.
- Parsed both timestamp formats explicitly.
- Removed impossible order records.
- Added data validation assertions.
- Generated a Markdown data audit report.

### Data Cleaning Results

| Cleaning Stage           |   Rows | Missing Cells |
| ------------------------ | -----: | ------------: |
| Raw Dataset              | 12,400 |         1,245 |
| Duplicate Removal        | 12,000 |         1,200 |
| String Standardization   | 12,000 |         1,440 |
| Type Correction          | 12,000 |         1,440 |
| Impossible Value Removal | 11,960 |         1,437 |

Detailed audit report:

`reports/partA_data_audit.md`

**Remaining Part A work:** Train-test split, training-only outlier detection, imputation, exploratory analysis, statistical hypothesis testing and final documentation.

## Reproducibility

The project uses fixed random seeds wherever required to ensure reproducible results.

- Data generation seed: 2026
- Experiment and model random seed: 42

All scripts are intended to run from the repository root.

## Project Status

This project is under active development. Further modeling, evaluation, support-assistant development, API integration, and responsible AI components will be added progressively.
