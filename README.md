# Fraud Detection Pipeline for Loyalty Transactions

This repository contains a privacy-safe demo version of an end-to-end fraud detection pipeline for loyalty transaction data.

The project demonstrates how transactional data can be transformed into behavioral features, scored by a machine learning model, and converted into analyst-friendly fraud alerts and reports.

> **Privacy note:**  
> This repository contains only synthetic sample data.  
> No real company data, customer identifiers, transaction records, employee information, station names, internal reports, API keys, or production models are included.

---

## Project Overview

The goal of this project is to detect suspicious loyalty-related transactions and generate daily fraud alerts for further investigation.

The pipeline covers:

- input data validation
- transaction preprocessing
- behavioral feature engineering
- customer segment mapping
- model training with CatBoost
- holdout-based validation
- inference on new transactions
- fraud alert generation
- export of analyst-friendly reports

---

## Business Problem

Loyalty programs may be exposed to several types of abuse, including:

- unusually frequent bonus accruals
- suspiciously high transaction volumes
- repeated activity under the same customer or operator patterns
- abnormal transaction gaps
- inconsistent bonus-to-amount ratios
- behavior that significantly differs from historical customer patterns

The purpose of the model is not to automatically accuse users of fraud, but to prioritize suspicious cases for manual review.

---

## Technical Approach

The solution is built as a batch inference pipeline.

### 1. Data Validation

Before running the model, input files are checked for:

- required columns
- correct data types
- missing values
- unexpected date formats
- duplicate records
- basic value ranges

### 2. Feature Engineering

The model uses behavioral and transaction-level features such as:

- transaction frequency over rolling windows
- volume per day
- maximum transaction volume
- bonus amount ratios
- customer tenure
- transaction gap duration
- impossible transaction gaps
- fuel type diversity
- station behavior entropy
- customer historical average volume
- customer segment

Example features:

```python
feature_cols = [
    "fuel_type_id",
    "gap_sec",
    "impossible_gap",
    "txn_count_7d",
    "max_volume_30d",
    "unique_fuels_7d",
    "volume_per_day_30d",
    "log_amount_bonuses",
    "bonus_amount_ratio",
    "bonus_earned_7d",
    "bonus_earned_30d",
    "volume_per_day_7d",
    "user_avg_volume_sofar",
    "frequency_ratio_7d",
    "user_station_entropy",
    "amount_consistency",
    "segment",
    "user_tenure_days",
]


3. Model Training

The classification model is based on CatBoost, which is well-suited for tabular data and supports categorical features.

The training pipeline includes:

train / holdout period split
categorical feature handling
ROC-AUC and PR-AUC evaluation
hyperparameter optimization with Optuna
model artifact saving


4. Inference

The inference pipeline applies the trained model to new transaction data and produces a risk score for each transaction or customer-level case.

The output can be used to prioritize cases by risk level.


5. Alert Reporting

The reporting layer converts model scores and rule-based checks into structured analyst reports.

Generated reports may include:

high-risk transactions
repeated suspicious activity
abnormal bonus usage
high-frequency patterns
cases requiring manual investigation


Repository Structure
antifraud-project/
│
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── data/
│   └── sample/
│       ├── transactions_sample.csv
│       ├── stations_sample.csv
│       └── segments_mapping_sample.csv
│
├── notebooks/
│   ├── pu_model_v4.ipynb
│   └── inference_v4.ipynb
│
├── scripts/
│   ├── check_inputs.py
│   ├── building_segments_mapping.py
│   ├── convert_inference_csv_to_parquet.py
│   └── generate_alert_reports.py
│
├── src/
│   └── antifraud/
│
├── outputs/
│   └── sample/
│
└── artifacts/
    └── example/


Tech Stack
Python
pandas
Polars
NumPy
CatBoost
scikit-learn
Optuna
OpenPyXL
Jupyter Notebook
Parquet / CSV
Telegram notification integration via environment variables


Installation
git clone https://github.com/your-username/antifraud-project.git
cd antifraud-project
python -m venv .venv


Activate virtual environment:

Windows PowerShell
.venv\Scripts\Activate.ps1

macOS / Linux
source .venv/bin/activate

Install dependencies:
pip install -r requirements.txt

Environment Variables



The project uses environment variables for optional integrations.

Create a local .env file based on .env.example:
ANTIFRAUD_BASE_DIR=.
ANTIFRAUD_MODEL_DIR=artifacts/models

TG_TOKEN=your_telegram_bot_token_here
TG_CHAT_ID=your_chat_id_here
The .env file must never be committed to GitHub.


Example Usage
1. Validate input files
python scripts/check_inputs.py

2. Build segment mapping
python scripts/building_segments_mapping.py

3. Convert inference data
python scripts/convert_inference_csv_to_parquet.py

4. Generate alert reports
python scripts/generate_alert_reports.py


Model Evaluation

The model can be evaluated using:

ROC-AUC
Average Precision / PR-AUC
holdout period validation
risk score distribution
manual review precision on top-ranked alerts

The public version of this repository does not include production metrics or real validation results because they were calculated on confidential internal data.

Privacy and Security

This repository intentionally excludes:

real transaction data
real customer identifiers
real employee/operator identifiers
real station names
real company names
internal reports
trained production models
API keys
Telegram bot tokens
.env files
raw Excel exports
production Parquet files

Only synthetic sample files are included for demonstration purposes.



What This Project Demonstrates

This project demonstrates practical experience in:

fraud analytics
tabular machine learning
feature engineering
transaction monitoring
model validation
batch inference pipelines
alert generation
automated reporting
privacy-safe ML project packaging
Disclaimer

This is a demo version of a fraud detection system built for portfolio purposes.
The repository does not contain any proprietary data, production secrets, or confidential business logic.