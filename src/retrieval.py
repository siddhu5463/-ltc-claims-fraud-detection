"""Small TF-IDF retrieval over synthetic LTC policy clauses.

This is a lightweight stand-in for a vector-database / RAG retrieval step:
a claim note is embedded as a TF-IDF vector and matched to the closest
policy clauses by cosine similarity.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_CLAUSES = [
    "Claims submitted within the elimination period are not payable.",
    "Home care benefits require a licensed home health aide and a plan of care.",
    "Nursing facility benefits require certification of chronic illness by a licensed practitioner.",
    "Duplicate claims for the same dates of service will be denied.",
    "Claim amounts above the daily benefit maximum are capped at the policy limit.",
    "Providers must submit itemized invoices showing dates and hours of care.",
]


class PolicyRetriever:
    def __init__(self, clauses=None):
        self.clauses = clauses or POLICY_CLAUSES
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.clauses)

    def search(self, query: str, top_k: int = 2):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        ranked = scores.argsort()[::-1][:top_k]
        return [(self.clauses[i], float(scores[i])) for i in ranked]
