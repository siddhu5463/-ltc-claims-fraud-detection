"""Generate synthetic long-term care (LTC) insurance claims.

No real policyholder or company data is used. Fraudulent claims are given
deliberately different patterns (higher amounts, shorter time since policy
start, more care days than the setting usually supports) so a classifier
has a learnable signal.
"""

import numpy as np
import pandas as pd

CARE_SETTINGS = ["home_care", "assisted_living", "nursing_facility"]


def generate_claims(n_claims: int = 4000, fraud_rate: float = 0.06,
                    seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n_claims) < fraud_rate

    age = rng.normal(78, 8, n_claims).clip(55, 100).round()
    care_setting = rng.choice(CARE_SETTINGS, n_claims, p=[0.45, 0.30, 0.25])
    days_of_care = rng.integers(5, 90, n_claims)
    daily_rate = np.select(
        [care_setting == "home_care",
         care_setting == "assisted_living",
         care_setting == "nursing_facility"],
        [180, 260, 420],
    )
    claim_amount = days_of_care * daily_rate * rng.normal(1.0, 0.15, n_claims)
    months_since_policy_start = rng.integers(3, 240, n_claims)
    provider_claims_last_year = rng.integers(1, 120, n_claims)
    prior_claims = rng.integers(0, 5, n_claims)

    # Fraud pattern: inflated amounts, claims soon after policy start,
    # high-volume providers, more prior claims.
    claim_amount = np.where(is_fraud, claim_amount * rng.normal(1.9, 0.3, n_claims), claim_amount)
    months_since_policy_start = np.where(
        is_fraud, rng.integers(3, 18, n_claims), months_since_policy_start)
    provider_claims_last_year = np.where(
        is_fraud, rng.integers(80, 200, n_claims), provider_claims_last_year)
    prior_claims = np.where(is_fraud, rng.integers(2, 8, n_claims), prior_claims)

    return pd.DataFrame({
        "claim_id": np.arange(1, n_claims + 1),
        "claimant_age": age.astype(int),
        "care_setting": care_setting,
        "days_of_care": days_of_care,
        "claim_amount": claim_amount.round(2),
        "months_since_policy_start": months_since_policy_start,
        "provider_claims_last_year": provider_claims_last_year,
        "prior_claims": prior_claims,
        "is_fraud": is_fraud.astype(int),
    })


if __name__ == "__main__":
    df = generate_claims()
    print(df.head())
    print(df["is_fraud"].mean())
