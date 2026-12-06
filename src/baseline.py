"""
Keyword-matching baseline.

For each class, the keywords are its N most frequent tokens in the TRAINING set
(never the test set, to keep the comparison fair). N is chosen by 5-fold
cross-validation on the training set (evaluate.py), the same way as the Naive
Bayes alpha, so the baseline is not handicapped. n_keywords=None = all words.

This differs from the proposal's "predefined keywords": instead of a hand-written
list (which we could unconsciously bias), the keywords are learned from data. To predict, count how many of
each class's keywords appear in the input and choose the class with the most
matches. Ties go to the class with more training records. If nothing matches,
the prediction is "unknown" (counted as wrong).
"""
from collections import Counter


class KeywordBaseline:
    def __init__(self, n_keywords=None):
        self.n_keywords = n_keywords
        self.keywords = {}       # label -> set of keywords
        self.class_counts = {}   # label -> number of training records

    def fit(self, token_docs, y):
        per_class = {}
        for tokens, label in zip(token_docs, y):
            per_class.setdefault(label, Counter()).update(tokens)
        self.keywords = {
            label: {w for w, _ in counts.most_common(self.n_keywords)}
            for label, counts in per_class.items()
        }
        self.class_counts = Counter(y)
        return self

    def predict_one(self, tokens):
        token_set = set(tokens)
        best_label, best_score = "unknown", 0
        for label, kws in self.keywords.items():
            score = len(token_set & kws)
            if score > best_score or (
                score == best_score and score > 0
                and self.class_counts[label] > self.class_counts.get(best_label, 0)
            ):
                best_label, best_score = label, score
        return best_label

    def predict(self, token_docs):
        return [self.predict_one(t) for t in token_docs]
