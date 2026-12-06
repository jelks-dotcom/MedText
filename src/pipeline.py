"""
MedText pipeline. NLP and Pattern Recognition feed each other:

    raw text -> preprocess() -> spelling correction -> word counts -> Naive Bayes -> top-k
                                                                          |
     symptom-term extractor (which of the user's words drove the prediction) <-+

Input validation:
  - empty input                         -> rejected
  - no known words, or under 30% known  -> rejected as irrelevant / out of scope
  - fewer than 3 known words            -> answered, with a low-information warning
    (Naive Bayes probabilities are overconfident, so we warn based on how much
     evidence the input gives, not on the probability itself)
  - only denied symptoms ("I don't have fever or cough")
                                        -> rejected: there is nothing to classify

Denied symptoms: the training descriptions almost never say what a patient does
NOT have, so a token like NOT_fever is usually not in the vocabulary and Naive
Bayes would simply ignore it. We treat a denied word as evidence AGAINST the
conditions where that word is typical: its symptom-term score (how much more
likely the word is under a condition than under an average condition) is
subtracted from each condition's score. This is a rule on top of Naive Bayes,
not something it learned.
"""
import numpy as np

from .preprocess import preprocess
from .spelling import SpellingCorrector
from .features import Vectorizer
from .naive_bayes import MultinomialNaiveBayes

MIN_KNOWN_TOKENS = 1     # need at least this many words the model has seen
MIN_COVERAGE = 0.30      # and at least this share of the input's words known
WARN_KNOWN_TOKENS = 3    # fewer known words than this -> low-information warning
LOW_INFO_WARNING = "Very little information was given, so this result is uncertain."
DENIED_ONLY = ("You only mentioned symptoms you don't have. "
               "Please describe the symptoms you do have.")


def load_best_settings(default_alpha=0.0005, default_features="counts"):
    """Features and alpha chosen by cross-validation in evaluate.py (results/metrics.json)."""
    import json, os
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "metrics.json")
    try:
        with open(path) as f:
            m = json.load(f)
        return {"alpha": m["best_alpha"], "features": m["best_features"]}
    except (OSError, KeyError, ValueError):
        return {"alpha": default_alpha, "features": default_features}


def _base(token):
    return token[4:] if token.startswith("NOT_") else token

DISCLAIMER = ("This is a dataset-based classification for educational use only. "
              "It is not a medical diagnosis. Please consult a health professional.")


class MedText:
    def __init__(self, alpha=0.001, features="counts", negation=True, spelling=True):
        self.negation = negation
        self.spelling = spelling
        self.speller = SpellingCorrector()
        self.vectorizer = Vectorizer(mode=features)
        self.model = MultinomialNaiveBayes(alpha=alpha)

    def _tokens(self, text):
        """Preprocess one text; returns (tokens, spelling changes)."""
        tokens = preprocess(text, negation=self.negation)
        if self.spelling:
            return self.speller.correct(tokens)
        return tokens, []

    def fit(self, X_texts, y):
        tokens = [preprocess(t, negation=self.negation) for t in X_texts]
        self.speller.fit(tokens)                    # vocabulary for spelling
        X = self.vectorizer.fit_transform(tokens)   # fit on TRAIN only
        self.model.fit(X, y)
        return self

    def _denied(self, token_docs):
        """Counts of denied words (NOT_w) that the model only knows as w."""
        vocab = self.vectorizer.vocab
        D = np.zeros((len(token_docs), len(vocab)))
        for i, doc in enumerate(token_docs):
            for t in doc:
                if t.startswith("NOT_") and t not in vocab and t[4:] in vocab:
                    D[i, vocab[t[4:]]] += 1
        return D

    def _scores(self, token_docs):
        """Word features and log scores, with denied symptoms counted against."""
        X = self.vectorizer.transform(token_docs)
        scores = self.model.predict_log_scores(X)
        if self.negation:
            L = self.model.log_likelihood
            relative = L - L.mean(axis=0)        # same quantity as the extractor's
            scores = scores - self._denied(token_docs) @ relative.T
        return X, scores

    def predict(self, X_texts):
        tokens = [self._tokens(t)[0] for t in X_texts]
        _, scores = self._scores(tokens)
        return list(self.model.classes[np.argmax(scores, axis=1)])

    def predict_text(self, text, k=3):
        """Full prediction for one input, with validation. Returns a dict."""
        tokens, changes = self._tokens(text)
        if not tokens:
            return {"status": "rejected",
                    "reason": "Empty input or no meaningful words. Please describe your symptoms.",
                    "tokens": [], "known": [], "corrections": [], "top_k": [], "symptom_terms": []}

        # a word counts as known if it, or its non-negated form, was seen in training
        vocab_bases = self.speller.word_freq
        known = [t for t in tokens if t in self.vectorizer.vocab or _base(t) in vocab_bases]
        coverage = len(known) / len(tokens)
        if len(known) < MIN_KNOWN_TOKENS or coverage < MIN_COVERAGE:
            return {"status": "rejected",
                    "reason": "Input does not look like a symptom description the system knows.",
                    "tokens": tokens, "known": known, "corrections": changes,
                    "top_k": [], "symptom_terms": []}

        denied = [t[4:] for t in tokens if t.startswith("NOT_") and t[4:] in self.speller.word_freq]
        present = [t for t in tokens if not t.startswith("NOT_") and t in self.vectorizer.vocab]
        if not present:
            return {"status": "rejected", "reason": DENIED_ONLY,
                    "tokens": tokens, "known": known, "denied": denied, "corrections": changes,
                    "top_k": [], "symptom_terms": []}

        X, scores = self._scores([tokens])
        probs = np.exp(scores[0] - scores[0].max())
        probs = probs / probs.sum()
        top = [(str(self.model.classes[i]), float(probs[i])) for i in np.argsort(probs)[::-1][:k]]
        # symptom-term extractor: the classifier feeds back to the NLP output,
        # naming the user's words that drove this prediction
        symptom_terms = self.model.extract_symptom_terms(X[0], top[0][0], self.vectorizer.vocab)
        warning = LOW_INFO_WARNING if len(known) < WARN_KNOWN_TOKENS else None
        return {"status": "ok", "tokens": tokens, "known": known, "denied": denied,
                "warning": warning, "corrections": changes, "coverage": round(coverage, 2),
                "top_k": top, "symptom_terms": symptom_terms}
