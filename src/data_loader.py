"""
Data loading for MedText.

Uses the official train/test split of the Gretel Symptom-to-Diagnosis dataset
(853 train / 212 test). The first run downloads it from Hugging Face and saves
CSV copies to data/, so later runs work offline.
"""
import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
HF_NAME = "gretelai/symptom_to_diagnosis"


def _download():
    """Download from Hugging Face and save as CSV."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "Dataset not found in data/ and the 'datasets' package is missing.\n"
            "Run: pip install datasets   (or put train.csv and test.csv in data/)"
        )
    os.makedirs(DATA_DIR, exist_ok=True)
    ds = load_dataset(HF_NAME)
    ds["train"].to_pandas()[["input_text", "output_text"]].to_csv(TRAIN_CSV, index=False)
    ds["test"].to_pandas()[["input_text", "output_text"]].to_csv(TEST_CSV, index=False)
    print(f"Downloaded {HF_NAME} and saved to {DATA_DIR}")


TRAIN_JSONL = os.path.join(DATA_DIR, "train.jsonl")
TEST_JSONL = os.path.join(DATA_DIR, "test.jsonl")


def load_data(verbose=True):
    """Return X_train, y_train, X_test, y_test as Python lists.

    Looks in data/ for train.jsonl + test.jsonl (the files on Hugging Face)
    or train.csv + test.csv; downloads them if neither pair is there.
    """
    if os.path.exists(TRAIN_JSONL) and os.path.exists(TEST_JSONL):
        train = pd.read_json(TRAIN_JSONL, lines=True).dropna()
        test = pd.read_json(TEST_JSONL, lines=True).dropna()
    else:
        if not (os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV)):
            _download()
        train = pd.read_csv(TRAIN_CSV).dropna()
        test = pd.read_csv(TEST_CSV).dropna()

    X_train = train["input_text"].astype(str).tolist()
    y_train = train["output_text"].astype(str).str.strip().tolist()
    X_test = test["input_text"].astype(str).tolist()
    y_test = test["output_text"].astype(str).str.strip().tolist()

    if verbose:
        print(f"Train records: {len(X_train)} | Test records: {len(X_test)}")
        print(f"Number of classes: {len(set(y_train))}")
    return X_train, y_train, X_test, y_test


def class_distribution(labels):
    """Count of records per class, sorted from most to least."""
    return pd.Series(labels).value_counts()
