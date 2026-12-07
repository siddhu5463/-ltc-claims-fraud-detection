# LTC Claims Fraud & Anomaly Detection

A personal data-science project that flags suspicious long-term care (LTC)
insurance claims for manual review. It combines a supervised classification
model with unsupervised anomaly detection and a small policy-document
retrieval step, mirroring how an associate data scientist might support a
fraud/risk team.

**All data in this project is synthetic.** No real policyholder, claim, or
company data is used.

## What it does

1. **Generates synthetic LTC claims** (`src/generate_data.py`) with features
   such as claimant age, care setting, claim amount, days of care, provider
   claim volume, and time since policy start. A small share of claims are
   labelled fraudulent with deliberately different patterns.
2. **Stores and queries claims with SQL** (`src/pipeline.py` uses SQLite)
   to build an analysis-ready table.
3. **Trains a classification model** (scikit-learn `RandomForestClassifier`)
   to predict fraud probability and reports precision, recall, F1, and
   ROC-AUC on a held-out test set.
4. **Runs anomaly detection** (scikit-learn `IsolationForest`) to surface
   unusual claims that may not match known fraud patterns.
5. **Retrieves relevant policy text** with TF-IDF vector search over a small
   set of synthetic policy clauses, so a reviewer can see which policy rule
   a flagged claim may relate to.

## Tech stack

Python, SQL (SQLite), pandas, scikit-learn, TF-IDF vector retrieval.
The pipeline is written so the modelling step can be moved to Databricks /
Azure ML and tracked with MLflow in a cloud environment.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

This prints model metrics and writes `outputs/metrics.json` plus
`outputs/flagged_claims.csv` (highest-risk claims for review).

## Tests

```bash
python -m unittest discover -s tests
```

## Project structure

```
src/
  generate_data.py   # synthetic LTC claims generator
  retrieval.py       # TF-IDF policy-clause retrieval
  pipeline.py        # SQL load, train, evaluate, flag claims
tests/
  test_project.py
requirements.txt
```
