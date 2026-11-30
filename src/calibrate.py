"""Step 19, E2: isotonic calibration (fit on VALIDATION scores only) + the three operating points on validation.
Reported validation numbers for the calibrated score are 5-fold CROSS-FITTED (not in-sample). The calibrators saved to
artifacts/isotonic_<model>.joblib are fit on all validation rows and are what the test/stress steps apply.
Isotonic is monotone, so it cannot change recall at a fixed FPR; it only changes the fixed-0.5 behaviour."""
import json, joblib, numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from src.metrics import evaluate, evaluate_validation_rule
from src.model_io import load_scores, MODELS

def ece(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y); e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins + (1e-12 if lo + 1 / bins >= 1 else 0))
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)

def crossfit(s, y, k=5, seed=42):
    out = np.zeros(len(s))
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(s, y):
        out[b] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[a], y[a]).predict(s[b])
    return out

if __name__ == "__main__":
    out = {}
    for m in MODELS:
        d = load_scores(m); s, y = d.score.to_numpy(), d.label.to_numpy()
        joblib.dump(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y), f"artifacts/isotonic_{m}.joblib")
        cal = crossfit(s, y)
        keep = ("recall", "realized_fpr", "precision", "pr_auc", "tp", "fp")
        r = {"frozen_0.1pct_fpr": {k: v for k, v in evaluate_validation_rule(s, y, s, y).items() if k in keep + ("threshold",)},
             "isotonic_crossfit_at_0.5": {k: v for k, v in evaluate(cal, y, 0.5).items() if k in keep}}
        if m != "B0":
            r["fixed_0.5"] = {k: v for k, v in evaluate(s, y, 0.5).items() if k in keep}
            r["ece_raw"], r["ece_isotonic_crossfit"] = round(ece(s, y), 4), round(ece(cal, y), 4)
        else: r["fixed_0.5"] = "n/a: B0 score is not a probability"
        out[m] = r; print(m, json.dumps(r)[:300])
    json.dump(out, open("results/e2_val.json", "w"), indent=2)
