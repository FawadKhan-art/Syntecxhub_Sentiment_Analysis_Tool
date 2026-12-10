"""
Syntecxhub - Project 2: Sentiment Analysis Tool
Author: Fawad Khan

Pipeline:  load labeled text  ->  clean + tokenize  ->  numeric features
           (CountVectorizer / TF-IDF)  ->  classifier (Naive Bayes /
           Logistic Regression)  ->  evaluate (accuracy, precision, recall, F1)
           ->  small command-line tool to predict sentiment of new text.

Usage examples:
    python sentiment_tool.py compare                 # compare all 4 combinations
    python sentiment_tool.py train                   # train + evaluate + save model
    python sentiment_tool.py predict "I loved it"    # one-off prediction
    python sentiment_tool.py chat                    # interactive mode
"""

import argparse
import html
import os
import re
import sys
from typing import List, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DEFAULT_DATA = "reviews.csv"
DEFAULT_MODEL = "sentiment_model.joblib"

# ---------------------------------------------------------------------------
# 1. Loading data
# ---------------------------------------------------------------------------
LABEL_ALIASES = {"1": "positive", "4": "positive", "pos": "positive", "positive": "positive",
                 "0": "negative", "neg": "negative", "negative": "negative"}


def load_dataset(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Load a CSV with a text column and a label column (positive/negative or 1/0)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"CSV must have columns '{text_col}' and '{label_col}'. Found: {list(df.columns)}")
    df = df[[text_col, label_col]].dropna().copy()
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(str).str.strip().str.lower().map(lambda x: LABEL_ALIASES.get(x, x))
    df = df.drop_duplicates(subset="text")
    if df["label"].nunique() < 2:
        raise ValueError("Dataset needs at least two different labels.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Preprocessing: clean + tokenize
# ---------------------------------------------------------------------------
# Small built-in stop-word list. Negation words are deliberately KEPT because
# "not good" means the opposite of "good".
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "about",
    "is", "are", "was", "were", "be", "been", "being", "am", "it", "its", "this", "that", "these",
    "those", "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them", "their",
    "so", "as", "by", "from", "up", "out", "do", "does", "did", "have", "has", "had", "will",
    "would", "just", "than", "then", "there", "here", "also", "very", "really",
}
NEGATIONS = {"not", "no", "never", "cannot", "cant", "wont", "dont", "doesnt", "didnt", "isnt",
             "wasnt", "couldnt", "wouldnt", "shouldnt", "nothing", "neither", "nor"}


def clean_text(text: str) -> str:
    """Lower-case, remove URLs / @mentions / HTML / digits / punctuation."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)       # URLs
    text = re.sub(r"@\w+", " ", text)                          # @mentions
    text = re.sub(r"<[^>]+>", " ", text)                       # html tags
    text = re.sub(r"#(\w+)", r"\1", text)                      # keep hashtag word
    text = re.sub(r"n't\b", "nt", text)                        # can't -> cant
    text = re.sub(r"[^a-z\s!?.,;]", " ", text)                 # keep letters + clause marks
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Clean, split into words, drop stop-words and mark words that follow a negation.

    "not good at all"  ->  ["not", "NOT_good", "NOT_all"]  (marking stops at punctuation)
    """
    text = clean_text(text)
    tokens: List[str] = []
    negate = 0
    for word in re.findall(r"[a-z]+|[!?.,;]", text):
        if word in "!?.,;":
            negate = 0
            continue
        if word in NEGATIONS:
            tokens.append(word)
            negate = 3                       # negate the next 3 words
            continue
        if word in STOPWORDS or len(word) < 2:
            continue
        tokens.append(f"NOT_{word}" if negate > 0 else word)
        negate = max(0, negate - 1)
    return tokens


# ---------------------------------------------------------------------------
# 3. Features + 4. Classifier
# ---------------------------------------------------------------------------
def build_pipeline(vectorizer: str = "tfidf", model: str = "lr") -> Pipeline:
    """vectorizer: 'tfidf' | 'count'     model: 'lr' (Logistic Regression) | 'nb' (Naive Bayes)"""
    vec_args = dict(tokenizer=tokenize, preprocessor=None, lowercase=False,
                    token_pattern=None, ngram_range=(1, 2), min_df=1)
    vec = TfidfVectorizer(**vec_args) if vectorizer == "tfidf" else CountVectorizer(**vec_args)
    if model == "lr":
        clf = LogisticRegression(max_iter=1000, C=3.0)
    elif model == "nb":
        clf = MultinomialNB(alpha=0.5)
    else:
        raise ValueError("model must be 'lr' or 'nb'")
    return Pipeline([("vec", vec), ("clf", clf)])


# ---------------------------------------------------------------------------
# 5. Evaluation
# ---------------------------------------------------------------------------
def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    return train_test_split(df["text"], df["label"], test_size=test_size,
                            random_state=seed, stratify=df["label"])


def evaluate(pipe: Pipeline, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred, average="macro"),
        "report": classification_report(y_test, pred, digits=3),
        "confusion": confusion_matrix(y_test, pred, labels=pipe.classes_),
        "labels": list(pipe.classes_),
    }


def compare_models(df: pd.DataFrame) -> List[Tuple[str, float, float]]:
    X_train, X_test, y_train, y_test = split_data(df)
    results = []
    for vec in ("count", "tfidf"):
        for mdl in ("nb", "lr"):
            pipe = build_pipeline(vec, mdl).fit(X_train, y_train)
            m = evaluate(pipe, X_test, y_test)
            name = f"{'CountVectorizer' if vec == 'count' else 'TF-IDF'} + " \
                   f"{'Naive Bayes' if mdl == 'nb' else 'Logistic Regression'}"
            results.append((name, m["accuracy"], m["f1"]))
    return results


def top_words(pipe: Pipeline, n: int = 8) -> dict:
    """Most positive / most negative features (works for LR and Naive Bayes)."""
    names = pipe.named_steps["vec"].get_feature_names_out()
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        score = clf.coef_[0]                          # LR: classes_[1] is positive side
        pos_class = clf.classes_[1]
    else:
        score = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        pos_class = clf.classes_[1]
    order = score.argsort()
    hi, lo = order[::-1][:n], order[:n]
    return {pos_class: [names[i] for i in hi], clf.classes_[0]: [names[i] for i in lo]}


# ---------------------------------------------------------------------------
# 6. Prediction + CLI
# ---------------------------------------------------------------------------
def predict_text(pipe: Pipeline, text: str) -> Tuple[str, float]:
    label = pipe.predict([text])[0]
    conf = float(pipe.predict_proba([text]).max())
    return label, conf


def show_prediction(pipe: Pipeline, text: str) -> None:
    if not tokenize(text):
        print("  Please type some meaningful words.")
        return
    label, conf = predict_text(pipe, text)
    icon = "😊" if label == "positive" else "😞" if label == "negative" else "😐"
    print(f"  Sentiment: {label.upper()} {icon}   (confidence {conf:.1%})")


def train_and_save(args) -> Pipeline:
    df = load_dataset(args.data)
    X_train, X_test, y_train, y_test = split_data(df)
    pipe = build_pipeline(args.vectorizer, args.model).fit(X_train, y_train)
    m = evaluate(pipe, X_test, y_test)
    print(f"Dataset: {len(df)} texts | train {len(X_train)} / test {len(X_test)}")
    print(f"Model  : {args.vectorizer} + {args.model}")
    print(f"Accuracy: {m['accuracy']:.3f}   Macro F1: {m['f1']:.3f}\n")
    print(m["report"])
    print("Confusion matrix (rows=true, cols=predicted)", m["labels"])
    print(m["confusion"])
    tw = top_words(pipe)
    for lab, words in tw.items():
        print(f"\nTop words for {lab}: {', '.join(words)}")
    pipe.fit(df["text"], df["label"])                 # final model uses all data
    joblib.dump(pipe, args.model_path)
    print(f"\nModel saved to {args.model_path}")
    return pipe


def get_model(args) -> Pipeline:
    if os.path.exists(args.model_path):
        return joblib.load(args.model_path)
    print("No saved model found - training one first...\n")
    return train_and_save(args)


def chat(pipe: Pipeline) -> None:
    print("\n=== Sentiment Analysis Tool ===")
    print("Type a sentence and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            text = input("Your text > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text:
            show_prediction(pipe, text)
    print("Goodbye!")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Sentiment Analysis Tool")
    p.add_argument("command", nargs="?", default="chat",
                   choices=["train", "compare", "predict", "chat"],
                   help="train | compare | predict | chat (default)")
    p.add_argument("text", nargs="?", help="text for the 'predict' command")
    p.add_argument("--data", default=DEFAULT_DATA, help="CSV with 'text' and 'label' columns")
    p.add_argument("--vectorizer", choices=["tfidf", "count"], default="tfidf")
    p.add_argument("--model", choices=["lr", "nb"], default="lr")
    p.add_argument("--model-path", default=DEFAULT_MODEL)
    args = p.parse_args(argv)

    try:
        if args.command == "compare":
            df = load_dataset(args.data)
            print(f"{'Model':<40}{'Accuracy':>10}{'Macro F1':>10}")
            for name, acc, f1 in compare_models(df):
                print(f"{name:<40}{acc:>10.3f}{f1:>10.3f}")
        elif args.command == "train":
            train_and_save(args)
        elif args.command == "predict":
            if not args.text:
                print('Usage: python sentiment_tool.py predict "your text here"')
                return 1
            show_prediction(get_model(args), args.text)
        else:
            chat(get_model(args))
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
