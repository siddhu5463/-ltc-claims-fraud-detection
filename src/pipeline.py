"""End-to-end pipeline: SQL load -> classification + anomaly detection.

Run with:  python -m src.pipeline
Writes outputs/metrics.json and outputs/flagged_claims.csv.
"""

import json
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.generate_data import generate_claims
from src.retrieval import PolicyRetriever

FEATURES = [
    "claimant_age", "care_setting", "days_of_care", "claim_amount",
    "months_since_policy_start", "provider_claims_last_year", "prior_claims",
]
NUMERIC = [f for f in FEATURES if f != "care_setting"]


def load_claims_via_sql(df: pd.DataFrame) -> pd.DataFrame:
    """Store claims in SQLite and read back an analysis-ready table."""
    conn = sqlite3.connect(":memory:")
    df.to_sql("claims", conn, index=False)
    query = """
        SELECT *,
               claim_amount / NULLIF(days_of_care, 0) AS amount_per_day
        FROM claims
        WHERE claim_amount > 0
    """
    result = pd.read_sql(query, conn)
    conn.close()
    return result


def train_and_evaluate(df: pd.DataFrame):
    features = FEATURES + ["amount_per_day"]
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["is_fraud"], test_size=0.25,
        random_state=42, stratify=df["is_fraud"],
    )
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["care_setting"]),
        ("num", "passthrough", NUMERIC + ["amount_per_day"]),
    ])
    model = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=42)),
    ])
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
        "test_claims": int(len(y_test)),
        "fraud_rate": round(float(df["is_fraud"].mean()), 3),
    }
    return model, metrics


def flag_claims(df: pd.DataFrame, model, top_n: int = 25) -> pd.DataFrame:
    features = FEATURES + ["amount_per_day"]
    scored = df.copy()
    scored["fraud_probability"] = model.predict_proba(df[features])[:, 1]

    anomaly = IsolationForest(contamination=0.05, random_state=42)
    scored["anomaly_flag"] = (anomaly.fit_predict(df[NUMERIC + ["amount_per_day"]]) == -1).astype(int)

    retriever = PolicyRetriever()
    top = scored.sort_values("fraud_probability", ascending=False).head(top_n).copy()
    top["related_policy_clause"] = [
        retriever.search(
            f"{row.care_setting} claim amount {row.claim_amount:.0f} "
            f"days of care {row.days_of_care}")[0][0]
        for row in top.itertuples()
    ]
    return top


def main():
    df = load_claims_via_sql(generate_claims())
    model, metrics = train_and_evaluate(df)
    flagged = flag_claims(df, model)

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    flagged.to_csv(out_dir / "flagged_claims.csv", index=False)

    print("Model metrics:", metrics)
    print(f"Flagged {len(flagged)} highest-risk claims -> outputs/flagged_claims.csv")


if __name__ == "__main__":
    main()
