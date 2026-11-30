"""Shared helpers for the post-training stage: load frozen models, score, hash, confidence intervals.
Nothing here fits on validation/test data. B1 is fit on TRAIN only and cached to artifacts/b1.joblib."""
from __future__ import annotations
import hashlib, json, os, sys
import joblib, numpy as np, pandas as pd, torch
from statsmodels.stats.proportion import proportion_confint
from src.b0_rule import b0_score
from src.b1_tfidf_lr import fit_b1, b1_score
from src.cnn_tokenizer import Tokenizer
from src.cnn_model import TextCNN
from src.cnn_data import make_loader

MANIFEST = "results/freeze_manifest.json"
MODELS = ("B0", "B1", "B2")
B1_PATH = "artifacts/b1.joblib"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson(k: int, n: int):
    if n == 0:
        return [None, None]
    lo, hi = proportion_confint(int(k), int(n), method="wilson")
    return [round(float(lo), 4), round(float(hi), 4)]


def add_cis(res: dict) -> dict:
    res["recall_wilson95"] = wilson(res["tp"], res["n_pos"])
    res["fpr_wilson95"] = wilson(res["fp"], res["n_neg"])
    return res


def get_b1(train_df: pd.DataFrame | None = None):
    if os.path.exists(B1_PATH):
        return joblib.load(B1_PATH)
    if train_df is None:
        raise SystemExit(f"{B1_PATH} missing; run `python -m src.export_scores` first (fits B1 on train only)")
    vec, clf = fit_b1(train_df)
    joblib.dump((vec, clf), B1_PATH)
    return vec, clf


def cnn_scorer(tag: str):
    tok = Tokenizer.load(f"artifacts/{tag}_vocab.json")
    model = TextCNN(len(tok.vocab))
    model.load_state_dict(torch.load(f"artifacts/{tag}.pt", map_location="cpu"))
    model.eval(); torch.set_num_threads(2)

    def score(df):
        out = []
        with torch.no_grad():
            for x, _ in make_loader(df, tok, 256):
                out.append(torch.sigmoid(model(x)).numpy())
        return np.concatenate(out).astype(np.float64)  # float64 so CSV round-trips exactly
    return score


def get_scorers(tag: str, train_df: pd.DataFrame | None = None) -> dict:
    vec, clf = get_b1(train_df)
    return {"B0": b0_score, "B1": lambda d: b1_score(vec, clf, d), "B2": cnn_scorer(tag)}


def save_scores(path, ids, labels, scores):
    pd.DataFrame({"id": list(ids), "label": list(labels), "score": np.asarray(scores, dtype=np.float64)}).to_csv(path, index=False, float_format="%.17g")


def load_scores(model: str, split: str = "val") -> pd.DataFrame:
    return pd.read_csv(f"results/scores_{split}_{model}.csv", float_precision="round_trip")  # exact float64 round trip


def load_manifest(path: str = MANIFEST) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run `python -m src.freeze` first (the freeze gate)")
    return json.load(open(path))


def verify_manifest(m: dict):
    """Abort if any frozen file changed since the freeze."""
    bad = [f for f, h in m["sha256"].items() if not os.path.exists(f) or sha256_file(f) != h]
    if bad:
        raise SystemExit(f"FROZEN FILES CHANGED OR MISSING: {bad}. Do not evaluate; re-freeze and document why.")


def calibrator(model: str):
    return joblib.load(f"artifacts/isotonic_{model}.joblib")
