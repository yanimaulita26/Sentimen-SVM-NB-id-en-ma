"""
Reproduces Tables 2-5 of the paper on any machine.

Why a fixed vocabulary: TfidfVectorizer(max_features=1500) keeps the 1,500 most
frequent terms, but many terms share the frequency at the cut-off and the library
breaks those ties arbitrarily (the result depends on the NumPy version and CPU).
vocabulary_1500.json stores the vocabularies used in the paper.

Usage:  python reproduce_tables.py [DATA_FOLDER]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

HERE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
VOCAB = json.load(open(Path(__file__).with_name("vocabulary_1500.json"), encoding="utf8"))
LABELS = ["negative", "positive"]
read = lambda name: pd.read_csv(HERE / name)

malay = read("melayu_2class.csv")
DATA = {
    "indonesian": (pd.concat([read("indotrain_2class.csv"), read("indovalid_2class.csv")]), read("indotest_2class.csv")),
    "english": (pd.concat([read("inggristrain_2class.csv"), read("inggrisvalid_2class.csv")]), read("inggristest_2class.csv")),
    "malay": train_test_split(malay, test_size=0.2, stratify=malay.label, random_state=42),
}


def models():
    return {"SVM": SVC(random_state=42), "SVM weighted": SVC(class_weight="balanced", random_state=42), "NB": MultinomialNB()}


def predict(train, test, vocabulary):
    vec = TfidfVectorizer(vocabulary=vocabulary)
    x, xt = vec.fit_transform(train.text), vec.transform(test.text)
    return {k: m.fit(x, train.label).predict(xt) for k, m in models().items()}


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    return b, c, (binomtest(b, b + c).pvalue if b + c else 1.0)


def top_terms(texts, k=1500):
    """Top-k terms with ties broken alphabetically (deterministic)."""
    cv = CountVectorizer()
    freq = np.asarray(cv.fit_transform(texts).sum(0)).ravel()
    return sorted(cv.get_feature_names_out()[np.argsort(-freq, kind="stable")[:k]])


for lang, (train, test) in DATA.items():
    y, pred = test.label.values, predict(train, test, VOCAB[lang])
    print(f"\n== {lang}: {len(train)} train, {len(test)} test")
    for name, p in pred.items():
        pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=LABELS)
        print(f"{name:13} acc {accuracy_score(y, p):.4f}  macro-F1 {f1_score(y, p, average='macro'):.4f} | "
              f"neg P/R/F {pr[0]:.4f} {rc[0]:.4f} {f[0]:.4f} | pos P/R/F {pr[1]:.4f} {rc[1]:.4f} {f[1]:.4f}")
    ok = {k: p == y for k, p in pred.items()}
    print("McNemar SVM vs NB            b=%d c=%d p=%.4f" % mcnemar(ok["SVM"], ok["NB"]))
    print("McNemar SVM vs SVM weighted  b=%d c=%d p=%.4f" % mcnemar(ok["SVM"], ok["SVM weighted"]))

print("\n== Malay training set, 5-fold cross-validation (ties broken alphabetically in each fold)")
train, rows = DATA["malay"][0].reset_index(drop=True), []
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(train, train.label):
    tr, te = train.iloc[a], train.iloc[b]
    y = te.label.values
    for name, p in predict(tr, te, top_terms(tr.text)).items():
        rc = precision_recall_fscore_support(y, p, labels=LABELS)[1]
        rows.append((name, accuracy_score(y, p), f1_score(y, p, average="macro"), rc[0], rc[1]))
print(pd.DataFrame(rows, columns=["model", "acc", "macro_f1", "recall_neg", "recall_pos"]).groupby("model").mean().round(4).to_string())
