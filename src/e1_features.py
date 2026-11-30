"""Step 18, E1 (features): validation only, all arms use the same train/val rows and the 99.9th-percentile rule.
  a) text only (URL-domain tokens removed)   b) text + URL-domain tokens   c) formatting-only control
(c) uses n_urls, caps_ratio, raw length, token count - it should be near chance; if it is not, that is evidence of a source leak.
NOT implemented here: D1->D2 transfer (needs D2 data, see STEP_FILE_MAP_PART2 decision)."""
import json, re
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.data_io import load_splits
from src.metrics import evaluate_validation_rule

TOKP = r"(?u)<?\b\w[\w']*\b>?"
def strip_urls(s): return re.sub(r"url_\S+", " ", s)

def tfidf_arm(tr_text, va_text, ytr):
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True, token_pattern=TOKP)
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="liblinear", random_state=42).fit(vec.fit_transform(tr_text), ytr)
    return clf.predict_proba(vec.transform(va_text))[:, 1]

def fmt(df): return np.c_[df.n_urls, df.caps_ratio, np.log1p(df.raw_len), df.text.str.split().map(len)]

if __name__ == "__main__":
    sp = load_splits(); tr, va = sp["train"], sp["val"]
    scores = {"a_text_only": tfidf_arm(tr.text.map(strip_urls), va.text.map(strip_urls), tr.label),
              "b_text_plus_url_tokens": tfidf_arm(tr.text, va.text, tr.label),
              "c_formatting_only": HistGradientBoostingClassifier(random_state=42).fit(fmt(tr), tr.label).predict_proba(fmt(va))[:, 1]}
    out = {}
    for k, s in scores.items():
        r = evaluate_validation_rule(s, va.label, s, va.label)
        out[k] = {x: r[x] for x in ("recall", "realized_fpr", "precision", "pr_auc", "roc_auc", "threshold")}; print(k, {x: round(v, 4) for x, v in out[k].items()})
    out["note"] = "Formatting-only ROC-AUC well above 0.5 means length/caps/URL-count alone separate the classes: a style/source leak in D1."
    json.dump(out, open("results/e1_val.json", "w"), indent=2)
