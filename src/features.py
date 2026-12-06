"""
Feature extraction, written from scratch: turns token lists into numbers.

Two options, compared fairly by cross-validation on the training set (evaluate.py):

  "counts" (DEFAULT): x_w = number of times word w appears in the description.
      These are true counts, which is what Multinomial Naive Bayes assumes:
      it models a description as words drawn from a class-specific word
      distribution, and its likelihood is defined over counts.

  "tfidf" (compared, not used by default): x_w = tf * idf, then each row is
      L2-normalized, with idf(w) = ln((1 + N) / (1 + df(w))) + 1.
      TF-IDF values are NOT counts, so using them in Multinomial Naive Bayes
      breaks the model's assumption. It can still work in practice
      (Rennie et al., 2003, "Tackling the Poor Assumptions of Naive Bayes
      Text Classifiers"), but on our training data it did not beat raw counts
      in cross-validation, so we use counts.

fit() must only see TRAINING documents, to avoid data leakage.
Words not in the training vocabulary are ignored by transform().
"""
import numpy as np


class Vectorizer:
    def __init__(self, mode="counts"):
        if mode not in ("counts", "tfidf"):
            raise ValueError("mode must be 'counts' or 'tfidf'")
        self.mode = mode
        self.vocab = {}             # word -> column index
        self.idf = None

    def fit(self, token_docs):
        """token_docs: list of token lists (already preprocessed)."""
        vocab_words = sorted({w for doc in token_docs for w in doc})
        self.vocab = {w: i for i, w in enumerate(vocab_words)}

        N = len(token_docs)
        df = np.zeros(len(self.vocab))          # in how many documents each word appears
        for doc in token_docs:
            for w in set(doc):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + N) / (1 + df)) + 1
        return self

    def transform(self, token_docs):
        X = np.zeros((len(token_docs), len(self.vocab)))
        for i, doc in enumerate(token_docs):
            for w in doc:
                j = self.vocab.get(w)
                if j is not None:
                    X[i, j] += 1                # raw count
        if self.mode == "tfidf":
            X = X * self.idf
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            X = X / norms
        return X

    def fit_transform(self, token_docs):
        return self.fit(token_docs).transform(token_docs)

    def known_tokens(self, tokens):
        """Tokens that are in the training vocabulary."""
        return [w for w in tokens if w in self.vocab]
