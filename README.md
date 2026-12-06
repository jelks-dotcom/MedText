# MedText: Classifying Free-Text Symptom Descriptions with NLP and Naive Bayes

**DS 170 Final Project** · Adrienne Jill Valdez and Saint Joy A. Mandalinao

MedText reads how a person describes their symptoms in everyday words, for example
*"i have a high fevr and my joints hurt"*, and suggests the three most likely of 22
conditions. It also shows which of the person's words led to the answer.

> **For learning only. MedText is not a medical diagnosis tool.**

---

## Contents

1. [How to run it](#1-how-to-run-it)
2. [How it works](#2-how-it-works)
3. [Data](#3-data)
4. [Results](#4-results)
5. [Limitations](#5-limitations)
6. [Project files](#6-project-files)
7. [Team](#7-team)
8. [References](#8-references)

---

## 1. How to run it

### Option A: Google Colab (full evaluation and Colab interface)

1. Open the notebook in Colab: [Mandalinao_Valdez_MedText_Colab.ipynb](https://colab.research.google.com/github/jelks-dotcom/MedText/blob/main/Mandalinao_Valdez_MedText_Colab.ipynb)
   (or go to [colab.research.google.com](https://colab.research.google.com) and choose **File → Upload notebook**).
2. Choose **Runtime → Run all**.
3. Optional: upload `data/train.jsonl` and `data/test.jsonl` to Colab's Files panel first.
   If you don't, the notebook downloads the dataset itself.

The notebook runs every experiment, prints every number in the report, draws every
figure, runs the 18 functional tests, and ends with two ways to try MedText yourself:
a "How are you feeling?" input box and a Gradio web app with a shareable link.

### Option B: Desktop app (Windows)

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python desktop_app.py
```

On Windows you can instead **double-click `MedText.bat`**.

All randomness uses a fixed seed (42), so every run gives the same numbers.

---

## 2. How it works

```
 "i have a high fevr and my joints hurt"
                │
                ▼
 ┌─────────────────────────────┐
 │ NLP                         │  lowercase, split sentences, remove stopwords,
 │                             │  negation ("no fever" → NOT_fever),
 │                             │  spelling correction ("fevr" → "fever")
 └─────────────────────────────┘
                │ word counts
                ▼
 ┌─────────────────────────────┐
 │ Multinomial Naive Bayes     │  written from scratch: log priors,
 │ (core technique)            │  Laplace smoothing, log-space scoring
 └─────────────────────────────┘
                │
                ▼
   Top 3 conditions with probabilities
                │
                ▼
   Symptom terms that drove the answer   ← the classifier's word probabilities
                                           are fed back to explain the NLP output
```

| Part | Course area | File |
|---|---|---|
| Cleaning, stopwords, negation (covers a whole list until "but", "just", "i have" or the sentence end) | NLP | `src/preprocess.py` |
| Spelling correction by edit distance (never changes real English words) | NLP | `src/spelling.py` |
| Word-count features (TF-IDF kept for comparison) | NLP | `src/features.py` |
| **Multinomial Naive Bayes, from scratch** | Pattern recognition | `src/naive_bayes.py` |
| Symptom-term extractor (classifier → NLP feedback) | Integration | `src/naive_bayes.py` |
| Input validation: rejects empty or unrelated input and inputs that only deny symptoms, warns on very little information | | `src/pipeline.py` |
| Denied symptoms ("no fever") counted as evidence against conditions where they are typical | Integration | `src/pipeline.py` |
| Keyword-matching baseline | | `src/baseline.py` |

---

## 3. Data

| File | What it is |
|---|---|
| `data/train.jsonl`, `data/test.jsonl` | [Gretel Symptom-to-Diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) dataset: 853 training and 212 test descriptions, 22 conditions, Apache-2.0 license. The official split is kept. The text is synthetic. |
| `data/messy_tests.csv` | **22 messy inputs we wrote ourselves**, one per condition, typed the way people really write: typos, run-on sentences, Taglish and Bisaya |
| `data/english_words.txt` | English word list (Hunspell en_US / SCOWL) that stops spelling correction from changing real words. License in `data/english_words_LICENSE.txt` |

---

## 4. Results

**Choices made by 5-fold cross-validation on the training set only:** raw word counts
(macro-F1 0.945 vs 0.942 for TF-IDF), Laplace smoothing α = 0.0005, and 200 keywords
per condition for the baseline. Our Naive Bayes gives the same prediction as
scikit-learn's `MultinomialNB` on **100%** of test descriptions.

| Test | MedText | Keyword baseline |
|---|---|---|
| Clean test set (212) | **92.5%** (macro-F1 0.926) | 87.7% (macro-F1 0.875) |
| Test set with random typos | **92.0%** | 84.9% |
| Our 22 messy inputs | **72.7%** (correct answer in top 3: 95.5%) | 54.5% |

- **Functional tests:** 15 of 18 pass. The three failures are two inputs written mostly
  in Bisaya, and "I broke my arm", which MedText cannot reject because it only knows 22
  conditions.
- **Demo cases** (from our functional tests, not in the training data):

  | Input | MedText answer |
  |---|---|
  | "my chest is hurting or i feel a buurn after i eat and when i lie down, im alwas burping" | GERD, 97.7% |
  | "may mga red spots ako, nag vovomit, mataas ang fever" | Dengue, over 99% |
  | "My chest hurts and I cough up brown phlegm, but I have no fever" | Pneumonia, over 99% |

The `results/` folder holds the saved output of a full run of the notebook: metrics, figures,
the confusion matrix, the list of errors, the messy-input table and the functional-test results.
Running the notebook again gives the same files (seed 42).

---

## 5. Limitations

- **Synthetic data:** clean-test accuracy overstates real-world performance; on our
  messy inputs accuracy drops to 73%.
- **Filipino words:** spelling correction can turn them into unrelated English words
  ("grabe" → "grade").
- **Shared symptoms:** conditions such as peptic ulcer disease and GERD get confused.
- **Overconfidence:** Naive Bayes often gives very high probabilities even when wrong.
- **Closed set:** MedText cannot say "none of these"; anything outside the 22
  conditions still gets one of them.

---

## 6. Project files

```
MedText/
├── Mandalinao_Valdez_MedText_Colab.ipynb            whole project in one notebook (evaluation + Colab interface)
├── desktop_app.py                                   Windows desktop app
├── MedText.bat                                      double-click shortcut for the desktop app
├── src/                                             the system used by the desktop app
│   ├── preprocess.py                                  cleaning, stopwords, negation
│   ├── spelling.py                                    spelling correction
│   ├── features.py                                    word counts / TF-IDF
│   ├── naive_bayes.py                                 Naive Bayes + symptom-term extractor
│   ├── baseline.py                                    keyword baseline
│   ├── pipeline.py                                    connects everything, input validation
│   ├── data_loader.py                                 loads the dataset
│   └── gui.py, plots.py                               web result card, result figures
├── data/                                            dataset, our messy inputs, English word list
├── results/                                         saved output of a full run (figures, metrics, tables)
├── requirements.txt                                 Python packages
├── Mandalinao_Valdez_DS170_MedText_Report.pdf       project report
├── Mandalinao_Valdez_MedText_Contribution_Log.pdf   who did what
├── Valdez_AI_Use_Declaration.pdf                    AI-use declaration (Adrienne)
├── Mandalinao_AI_Use_Declaration.pdf                AI-use declaration (Saint Joy)
└── README.md                                        this file
```

---

## 7. Team

| Member | Main responsibility |
|---|---|
| Adrienne Jill Valdez | NLP pipeline, spelling correction, validation, baseline, desktop app; Naive Bayes training and the symptom-term extractor |
| Saint Joy A. Mandalinao | Word-count features, cross-validation, evaluation and figures, Colab interface; Naive Bayes prediction |

Full details are in our [contribution log](Mandalinao_Valdez_MedText_Contribution_Log.pdf). AI use is described in our
separate AI-use declarations ([Adrienne Jill](Valdez_AI_Use_Declaration.pdf), [Saint Joy](Mandalinao_AI_Use_Declaration.pdf)).

---

## 8. References

1. Gretel.ai (2023). *Symptom to Diagnosis* [Dataset]. Hugging Face.
2. McCallum, A., & Nigam, K. (1998). A comparison of event models for naive Bayes text classification. *AAAI-98 Workshop on Learning for Text Categorization*.
3. Jurafsky, D., & Martin, J. H. *Speech and Language Processing* (3rd ed., online draft, August 2026), Appendix B: Naive Bayes Classification.
4. Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions, and reversals. *Soviet Physics Doklady*, 10(8).
5. Atkinson, K. *SCOWL (Spell Checker Oriented Word Lists)*. http://wordlist.aspell.net/

The full reference list is in the project report.
