"""
Multinomial Naive Bayes, implemented from scratch (core technique).

Training:
  log P(c)    = log( N_c / N )
  log P(w|c)  = log( (F_cw + alpha) / (sum_w F_cw + alpha * V) )
    F_cw  = total feature value of word w over all training docs of class c
    alpha = Laplace smoothing (so an unseen word never gives probability 0)
    V     = vocabulary size

Prediction:
  score(c | x) = log P(c) + sum_w x_w * log P(w|c)
  predicted class = argmax_c score(c | x)

Everything is done in log space so the products of many small
probabilities do not underflow to 0.
"""
import numpy as np


class MultinomialNaiveBayes:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.alpha = alpha
        self.classes = None
        self.log_prior = None        # shape (n_classes,)
        self.log_likelihood = None   # shape (n_classes, V)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes = np.array(sorted(set(y)))
        n_classes, V = len(self.classes), X.shape[1]

        self.log_prior = np.zeros(n_classes)
        self.log_likelihood = np.zeros((n_classes, V))

        for k, c in enumerate(self.classes):
            X_c = X[y == c]
            # class prior
            self.log_prior[k] = np.log(X_c.shape[0] / X.shape[0])
            # feature likelihoods with Laplace smoothing
            feature_sum = X_c.sum(axis=0)
            smoothed = feature_sum + self.alpha
            self.log_likelihood[k] = np.log(smoothed / smoothed.sum())
        return self

    def predict_log_scores(self, X):
        """Unnormalized log posterior: (n_docs, n_classes)."""
        X = np.asarray(X, dtype=float)
        return X @ self.log_likelihood.T + self.log_prior

    def predict_proba(self, X):
        """Normalized posterior probabilities (softmax of the log scores)."""
        scores = self.predict_log_scores(X)
        scores = scores - scores.max(axis=1, keepdims=True)  # numerical stability
        probs = np.exp(scores)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.predict_log_scores(X), axis=1)]

    def top_k(self, X, k=3):
        """For each doc: list of (label, probability), best first."""
        probs = self.predict_proba(X)
        results = []
        for row in probs:
            idx = np.argsort(row)[::-1][:k]
            results.append([(self.classes[i], float(row[i])) for i in idx])
        return results

    def extract_symptom_terms(self, x_row, label, vocab, n=5):
        """Symptom-term extractor: which of the input's words drove the prediction.

        For each word w present in the input, its contribution is
            x_w * ( log P(w|label) - average over classes of log P(w|c) )
        i.e. how much more likely this word is under the predicted class than
        under a typical class. Positive = evidence FOR the label.
        Returns up to n (word, contribution) pairs, strongest first.
        """
        x_row = np.asarray(x_row, dtype=float).ravel()
        k = list(self.classes).index(label)
        relative = self.log_likelihood[k] - self.log_likelihood.mean(axis=0)
        contrib = x_row * relative
        inv_vocab = {i: w for w, i in vocab.items()}
        idx = [i for i in np.argsort(contrib)[::-1] if x_row[i] > 0 and contrib[i] > 0]
        return [(inv_vocab[i], round(float(contrib[i]), 3)) for i in idx[:n]]

    def top_words(self, label, vocab, n=10):
        """Most likely words for a class (useful for explaining the model)."""
        k = list(self.classes).index(label)
        inv_vocab = {i: w for w, i in vocab.items()}
        idx = np.argsort(self.log_likelihood[k])[::-1][:n]
        return [inv_vocab[i] for i in idx]
