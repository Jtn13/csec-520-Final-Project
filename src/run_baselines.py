"""Run B0 and B1. Validation only by default: the TEST split is evaluated once, behind --final."""
import argparse, json
from src.data_io import load_splits
from src.metrics import evaluate_validation_rule, evaluate, threshold_from_validation
from src.b0_rule import b0_score
from src.b1_tfidf_lr import fit_b1, b1_score, top_terms, save_vocab

ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true", help="also score the frozen TEST split (do this once)")
a = ap.parse_args()
if a.final:
    raise SystemExit("--final is disabled: score the test split ONLY via `python -m src.final_eval` (after `python -m src.freeze`).")
sp = load_splits()
tr, va = sp["train"], sp["val"]
vec, clf = fit_b1(tr); save_vocab(vec)
models = {"B0": lambda d: b0_score(d), "B1": lambda d: b1_score(vec, clf, d)}
out = {}
for name, f in models.items():
    sv = f(va)
    r = {"val_at_999pct_rule": evaluate_validation_rule(sv, va.label, sv, va.label),
         "val_at_0.5": evaluate(sv, va.label, 0.5) if name == "B1" else None}
    if a.final:
        te = sp["test"]; thr = threshold_from_validation(sv, va.label)
        r["test_at_frozen_threshold"] = evaluate(f(te), te.label, thr)
    out[name] = r
out["B1_top_terms"] = top_terms(vec, clf)
json.dump(out, open("results/baselines_" + ("final" if a.final else "val") + ".json", "w"), indent=2)
for n in ("B0", "B1"):
    v = out[n]["val_at_999pct_rule"]; print(n, {k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in ("threshold", "recall", "realized_fpr", "precision", "pr_auc", "roc_auc", "tp", "fp", "n_val_legit")})
print(out["B1_top_terms"])
