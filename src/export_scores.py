"""Step 16: save per-email VALIDATION scores for B0, B1, B2 (never the test split).
Fits B1 on train only (cached to artifacts/b1.joblib). Usage: python -m src.export_scores --tag cnn"""
import argparse, json, os
from sklearn.metrics import average_precision_score
from src.data_io import load_splits
from src.model_io import get_scorers, save_scores

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="cnn"); a = ap.parse_args()
sp = load_splits(); tr, va = sp["train"], sp["val"]
scorers = get_scorers(a.tag, tr)
for m, f in scorers.items():
    s = f(va); save_scores(f"results/scores_val_{m}.csv", va.id, va.label, s)
    print(m, "val PR-AUC", round(float(average_precision_score(va.label, s)), 5))
# sanity: the saved CNN weights should reproduce the PR-AUC logged at the end of training
p = f"results/{a.tag}_val.json"
if os.path.exists(p):
    logged = json.load(open(p))["val_at_999pct_rule"]["pr_auc"]
    mine = float(average_precision_score(va.label, scorers["B2"](va)))
    print(f"logged by training: {logged:.5f}  recomputed: {mine:.5f}", "OK" if abs(logged - mine) < 1e-3 else "MISMATCH - weights/vocab may not be the best epoch or may be from different runs")
