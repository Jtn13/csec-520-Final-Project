"""Step 17: how noisy is the 99.9th-percentile threshold? Bootstrap validation rows: set the threshold on the
in-bag rows, measure recall and realized FPR on the out-of-bag rows. Validation only."""
import json, numpy as np
from src.metrics import threshold_from_validation
from src.model_io import load_scores, MODELS

def bootstrap(scores, labels, B=1000, seed=42, fpr=0.001):
    rng = np.random.default_rng(seed); n = len(labels); rows = []
    for _ in range(B):
        idx = rng.integers(0, n, n); oob = np.setdiff1d(np.arange(n), idx)
        if (labels[idx] == 0).sum() == 0: continue
        thr = threshold_from_validation(scores[idx], labels[idx], fpr)
        yo, so = labels[oob], scores[oob]
        if (yo == 1).sum() == 0 or (yo == 0).sum() == 0: continue
        rows.append((thr, (so[yo == 1] > thr).mean(), (so[yo == 0] > thr).mean()))
    r = np.array(rows); q = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 50, 97.5])]
    return {"B": len(r), "threshold_p2.5_p50_p97.5": q(r[:, 0]), "oob_recall_p2.5_p50_p97.5": q(r[:, 1]),
            "oob_realized_fpr_p2.5_p50_p97.5": q(r[:, 2]), "share_of_resamples_with_oob_fpr_above_0.002": round(float((r[:, 2] > 0.002).mean()), 4)}

if __name__ == "__main__":
    out = {}
    for m in MODELS:
        d = load_scores(m); out[m] = bootstrap(d.score.to_numpy(), d.label.to_numpy()); print(m, out[m])
    json.dump(out, open("results/threshold_robustness.json", "w"), indent=2)
