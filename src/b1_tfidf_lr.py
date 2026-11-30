"""B1: TF-IDF (word 1-2 grams, 50k features) + logistic regression. Vocabulary/IDF fit on TRAIN ONLY."""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def fit_b1(train_df, C: float = 1.0, seed: int = 42):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True, token_pattern=r"(?u)<?\b\w[\w']*\b>?")
    X = vec.fit_transform(train_df.text)            # fit on train only
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear", random_state=seed).fit(X, train_df.label)
    return vec, clf

def b1_score(vec, clf, df) -> np.ndarray:
    return clf.predict_proba(vec.transform(df.text))[:, 1]

def top_terms(vec, clf, k=15):
    names = np.array(vec.get_feature_names_out()); w = clf.coef_[0]; o = np.argsort(w)
    return {"legit": names[o[:k]].tolist(), "phish": names[o[::-1][:k]].tolist()}

def save_vocab(vec, path="artifacts/tfidf_vocab.json"):
    json.dump(sorted(vec.vocabulary_), open(path, "w"))
