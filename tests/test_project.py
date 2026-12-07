import unittest

from src.generate_data import generate_claims
from src.pipeline import flag_claims, load_claims_via_sql, train_and_evaluate
from src.retrieval import PolicyRetriever


class TestProject(unittest.TestCase):
    def test_generate_claims_shape_and_labels(self):
        df = generate_claims(n_claims=500)
        self.assertEqual(len(df), 500)
        self.assertTrue(set(df["is_fraud"].unique()) <= {0, 1})
        self.assertGreater(df["claim_amount"].min(), 0)

    def test_sql_load_adds_amount_per_day(self):
        df = load_claims_via_sql(generate_claims(n_claims=200))
        self.assertIn("amount_per_day", df.columns)

    def test_model_beats_random(self):
        df = load_claims_via_sql(generate_claims(n_claims=2000))
        _, metrics = train_and_evaluate(df)
        self.assertGreater(metrics["roc_auc"], 0.7)

    def test_flagged_claims_sorted_by_risk(self):
        df = load_claims_via_sql(generate_claims(n_claims=1000))
        model, _ = train_and_evaluate(df)
        flagged = flag_claims(df, model, top_n=10)
        probs = flagged["fraud_probability"].tolist()
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_retrieval_returns_clause(self):
        results = PolicyRetriever().search("duplicate claim same dates of service")
        self.assertIn("Duplicate", results[0][0])


if __name__ == "__main__":
    unittest.main()
