"""
Spelling correction for MedText (NLP component).

A token that is not in the training vocabulary is replaced by the closest
vocabulary word, measured by Levenshtein edit distance (the number of single
letter insertions, deletions or substitutions needed to turn one word into the
other). Example: "fevr" -> "fever" (1 insertion).

Rules, to avoid "correcting" words into the wrong thing:
  - real English words are never corrected, even if the training data never
    used them (without this rule, testing showed "twitches" -> "itches",
    "scary" -> "scaly" and "sight" -> "night"). The English word list is
    data/english_words.txt, built from the Hunspell en_US / SCOWL dictionary.
  - words shorter than 4 letters are never corrected
  - 4-5 letter words: at most 1 edit; 6+ letters: at most 2 edits
  - ties are broken by how often the word appears in the training data
  - the NOT_ prefix from negation handling is kept: NOT_fevr -> NOT_fever
"""
import os
from collections import Counter

WORDLIST = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                        "data", "english_words.txt")


def load_english_words(path=WORDLIST):
    try:
        with open(path) as f:
            return set(f.read().split())
    except OSError:
        print(f"Warning: {path} not found; spelling correction may change real words.")
        return set()


def edit_distance(a, b):
    """Levenshtein distance, computed with dynamic programming."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,              # delete
                           cur[j - 1] + 1,           # insert
                           prev[j - 1] + (ca != cb)))  # substitute
        prev = cur
    return prev[-1]


class SpellingCorrector:
    def __init__(self):
        self.word_freq = Counter()   # base word (no NOT_) -> training frequency
        self.english = load_english_words()
        self.cache = {}

    def fit(self, token_docs):
        for doc in token_docs:
            for w in doc:
                self.word_freq[w.replace("NOT_", "")] += 1
        self.cache = {}
        return self

    @staticmethod
    def max_edits(word):
        if len(word) < 4:
            return 0
        return 1 if len(word) <= 5 else 2

    def correct_word(self, word):
        """Return the corrected base word (or the word itself if no fix)."""
        if (word in self.word_freq or word in self.english
                or self.max_edits(word) == 0):
            return word
        if word in self.cache:
            return self.cache[word]
        limit = self.max_edits(word)
        best, best_key = word, None
        for cand, freq in self.word_freq.items():
            if abs(len(cand) - len(word)) > limit:
                continue
            d = edit_distance(word, cand)
            if d <= limit:
                key = (d, -freq)         # fewer edits first, then more frequent
                if best_key is None or key < best_key:
                    best, best_key = cand, key
        self.cache[word] = best
        return best

    def correct(self, tokens):
        """Correct a token list; returns (corrected_tokens, list of (old, new))."""
        out, changes = [], []
        for t in tokens:
            neg = t.startswith("NOT_")
            base = t[4:] if neg else t
            fixed = self.correct_word(base)
            new = ("NOT_" + fixed) if neg else fixed
            if new != t:
                changes.append((t, new))
            out.append(new)
        return out, changes
