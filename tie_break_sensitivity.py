"""
Section 3.1: how much do results change when terms tied at the 1,500-term cut-off
are chosen at random? (200 repetitions for Indonesian and English, 60 for Malay)

Usage:  python tie_break_sensitivity.py DATA_FOLDER [MAX_REPETITIONS]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 10**6
read = lambda name: pd.read_csv(DATA / name)
malay = read("melayu_2class.csv")
sets = {
    "Indonesian": (pd.concat([read("indotrain_2class.csv"), read("indovalid_2class.csv")]), read("indotest_2class.csv"), 200),
    "English": (pd.concat([read("inggristrain_2class.csv"), read("inggrisvalid_2class.csv")]), read("inggristest_2class.csv"), 200),
    "Malay": (*train_test_split(malay, test_size=0.2, stratify=malay.label, random_state=42), 60),
}
rng, rows = np.random.default_rng(0), []
for lang, (train, test, reps) in sets.items():
    cv = CountVectorizer()
    freq = np.asarray(cv.fit_transform(train.text).sum(0)).ravel()
    terms, y = cv.get_feature_names_out(), test.label.values
    for _ in range(min(reps, LIMIT)):
        chosen = sorted(terms[np.lexsort((rng.random(len(terms)), -freq))[:1500]])
        vec = TfidfVectorizer(vocabulary=chosen)
        x, xt = vec.fit_transform(train.text), vec.transform(test.text)
        svm = SVC(random_state=42).fit(x, train.label).predict(xt) == y
        nb = MultinomialNB().fit(x, train.label).predict(xt) == y
        b, c = int((svm & ~nb).sum()), int((~svm & nb).sum())
        rows.append((lang, svm.mean(), nb.mean(), b, c, binomtest(b, b + c).pvalue))
out = pd.DataFrame(rows, columns=["language", "svm", "nb", "b", "c", "p"])
out.to_csv("tie_break_sensitivity.csv", index=False)
for lang, g in out.groupby("language", sort=False):
    print(f"{lang:11} n={len(g)} SVM {g.svm.min():.3f}-{g.svm.max():.3f} | NB {g.nb.min():.3f}-{g.nb.max():.3f} | "
          f"SVM ahead {(g.svm > g.nb).sum()} | p<0.05 {(g.p < .05).sum()} | p<0.05/3 {(g.p < .05 / 3).sum()}")
