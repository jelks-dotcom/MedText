"""
NLP preprocessing for MedText.

Steps:
  1. lowercase
  2. expand contractions: "won't" -> "will not", and any other "n't" -> " not"
     (so "don't" -> "do not"). "Can't", "cannot" and "couldn't" are NOT
     negations: "I can't breathe" describes a symptom the person has.
  3. split into sentences at . ; : ! ? and line breaks
  4. keep letters only and tokenize on whitespace
  5. negation handling: after a negation word, every content word gets the
     prefix NOT_ until the negation stops, e.g. "no fever" -> NOT_fever.
     The negation covers a whole list, commas included
     ("i dont have joint pain, muscle pain and cough" denies all three), and
     stops only where the person says what they DO have:
       - the end of the sentence (. ; : ! ?)
       - "but", "just", "only", "however", ... ("no cough, just a runny nose")
       - a new subject or linking verb ("i", "my", "is", ...), so in
         "dont like to eat my fever is so high" the fever still counts
       - "have"/"has"/"got"/... used AGAIN after a negated word, so in
         "dont have fever and have muscle ache" only fever is negated
  6. remove stopwords and the negation words themselves
"""
import re

NEGATIONS = {"no", "not", "never", "without", "none", "nor", "neither",
             # contractions typed without an apostrophe (messy real-world typing)
             "dont", "wont", "didnt", "doesnt", "isnt", "arent", "wasnt",
             "werent", "havent", "hasnt", "shouldnt", "wouldnt", "aint"}
# "can't breathe", "cannot sleep", "couldn't eat" describe something the person
# is UNABLE to do, which is itself a symptom, not a denied symptom. So these are
# not negations: the words after them are kept as they are.
INABILITY = {"cant", "cannot", "couldnt", "unable"}

# A new subject or linking verb starts a new statement, so it ends a negation.
NEG_STOP = {"i", "im", "ive", "my", "me", "it", "its", "is", "am", "are",
            "was", "were"}
# "have" etc. right after the negation word belong to it ("dont HAVE fever"),
# but used again after a negated word they start what the person DOES have.
NEG_RESUME = {"have", "has", "had", "got", "get", "getting", "feel", "feels",
              "felt", "feeling", "experience", "experiencing"}

# Small built-in stopword list (no NLTK download needed).
# Negation words are NOT here, because we handle them separately.
STOPWORDS = {
    "a", "an", "the", "and", "or", "if", "then", "so", "than", "too", "very",
    "i", "im", "ive", "me", "my", "mine", "myself", "we", "our", "us", "you",
    "your", "he", "she", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "there", "here", "is", "am", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "can", "could", "will", "would", "shall", "should", "may",
    "might", "must", "of", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "once", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "own", "same", "just",
    "also", "what", "which", "who", "whom", "when", "where", "why", "how",
    "s", "t", "d", "ll", "m", "re", "ve", "lot", "really", "like", "feel",
    "feeling", "felt", "get", "got", "getting", "been", "lately", "recently",
    "because", "while", "as", "until", "even", "well", "still", "much",
    "many", "something", "thing", "things", "kind", "sort", "bit", "quite",
    # contractions typed without an apostrophe
    "theres", "thats", "whats", "youre", "theyre", "weve", "lets", "its",
}

# Negation ends at a sentence end. A comma does NOT end it: in
# "i dont have joint pain, muscle pain and cough" all three are denied.
SENTENCE_SPLIT = re.compile(r"[.;:!?\n]")
# Words that say explicitly that what follows is something the person HAS.
PRESENCE = {"but", "just", "only", "however", "although", "though", "yet",
            "except", "plus", "instead"}
NON_LETTERS = re.compile(r"[^a-z\s]")


def preprocess(text, negation=True, remove_stopwords=True):
    """Turn a raw symptom description into a list of tokens."""
    if text is None:
        return []
    text = str(text).lower().strip()
    if not text:
        return []

    text = text.replace("can't", "cant").replace("couldn't", "couldnt")
    text = text.replace("won't", "will not").replace("n't", " not")
    tokens_out = []

    for clause in SENTENCE_SPLIT.split(text):
        words = NON_LETTERS.sub(" ", clause).split()
        negating = False   # inside a negation in this clause
        negated = 0        # content words negated so far in this negation
        prev = ""
        for w in words:
            inability = w in INABILITY or (w == "not" and prev in {"can", "could"})
            prev = w
            if inability:
                continue
            if negation and w in NEGATIONS:
                negating, negated = True, 0
                continue
            if w in PRESENCE:          # "..., but a rash" / "just a runny nose"
                negating = False
                continue
            if negating and (w in NEG_STOP or (w in NEG_RESUME and negated > 0)):
                negating = False
            if remove_stopwords and w in STOPWORDS:
                continue
            if w in NEGATIONS:  # negation turned off: drop the word
                continue
            if len(w) < 2:
                continue
            if negating:
                tokens_out.append("NOT_" + w)
                negated += 1
            else:
                tokens_out.append(w)
    return tokens_out


if __name__ == "__main__":
    samples = [
        "I have a high fever and my joints hurt a lot.",
        "There's a rash on my arm but no fever.",
        "I don't have a cough, just a runny nose and sneezing.",
        "theres a rash on my arm but i dont have fever",
        "dont haev fever and muscle ache",
        "i dont have joint pain, muscke pain and couugh",
        "i dont have joint pain, muscle pain, cough, but i have a rash",
        "no fever, muscle ache",
        "dont have fever and have muscle ache",
        "i dont have a really bad high fever",
        "my body is so itchy, dont like to eat my fever is so high",
        "I can't breathe and my chest hurts",
        "",
    ]
    for s in samples:
        print(repr(s), "->", preprocess(s))
