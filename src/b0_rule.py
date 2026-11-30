"""B0: non-learned rule score (urgency / credential / payment terms, URL count, all-caps ratio).

Weights are fixed by hand BEFORE looking at any score (no fitting); only the decision threshold is later
set on validation through src.metrics. Operates on normalized text (lowercase, `<num>` masks) and the
raw-derived columns `n_urls` and `caps_ratio` stored in clean.parquet.
"""
import re
import numpy as np
import pandas as pd

URGENCY = ["urgent", "immediately", "act now", "right away", "final notice", "expires", "expire", "limited time",
           "last chance", "within 24 hours", "hurry", "asap", "important notice", "action required", "suspended",
           "deadline", "don't miss", "today only"]
CREDENTIAL = ["password", "verify your", "verify account", "confirm your", "login", "log in", "sign in", "account",
              "security", "username", "credentials", "update your", "unlock", "locked", "bank", "ssn", "pin"]
PAYMENT = ["payment", "credit card", "wire", "transfer", "invoice", "refund", "$", "paypal", "billing", "prize",
           "lottery", "winner", "million", "fund", "bonus", "free money", "cash", "discount", "order now", "save"]
WEIGHTS = dict(urgency=1.0, credential=1.0, payment=1.0, urls=0.5, caps=10.0)  # fixed a priori
URL_CAP = 10

def _count(text: str, terms) -> int:
    return sum(text.count(t) for t in terms)

def b0_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df.text
    return pd.DataFrame({
        "urgency": t.map(lambda x: _count(x, URGENCY)),
        "credential": t.map(lambda x: _count(x, CREDENTIAL)),
        "payment": t.map(lambda x: _count(x, PAYMENT)),
        "urls": df.n_urls.clip(upper=URL_CAP),
        "caps": df.caps_ratio})

def b0_score(df: pd.DataFrame) -> np.ndarray:
    f = b0_features(df)
    return sum(WEIGHTS[k] * f[k].to_numpy(float) for k in WEIGHTS)
