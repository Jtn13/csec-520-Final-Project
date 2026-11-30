"""Step 21: stress test on the held-out corpus (Nazario phishing + CEAS-08 legit). Models, vocab and thresholds are
FROZEN: nothing is refit and no threshold is re-set. Part A = unaltered half; Part B = phishing scaled to ~1% prevalence.
Reports recall at the frozen threshold, realized FPR, precision, PR-AUC (+ Wilson 95% intervals)."""
import argparse, json
import pandas as pd
from src.metrics import evaluate
from src.model_io import add_cis, get_scorers, load_manifest, save_scores, verify_manifest, MODELS

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="cnn"); a = ap.parse_args()
man = load_manifest(); verify_manifest(man)
if man["tag"] != a.tag: raise SystemExit(f"manifest was frozen for tag {man['tag']}, not {a.tag}")
scorers = get_scorers(a.tag); out = {"tag": a.tag, "freeze_manifest_utc": man["frozen_at_utc"], "parts": {}}
for part, path in (("A", "data/stress_A.parquet"), ("B_scaled", "data/stress_B_scaled.parquet")):
    df = pd.read_parquet(path); out["parts"][part] = {"n": len(df), "n_phish": int(df.label.sum()), "prevalence": round(float(df.label.mean()), 5), "models": {}}
    for m in MODELS:
        s = scorers[m](df); r = add_cis(evaluate(s, df.label, man["thresholds"][m])); out["parts"][part]["models"][m] = r
        save_scores(f"results/scores_stress_{part}_{m}.csv", df.id, df.label, s)
        print(part, m, {k: round(r[k], 4) for k in ("recall", "realized_fpr", "precision", "pr_auc")})
out["caveats"] = ["Part B has few phishing emails: recall intervals are wide.",
                  "Negatives are CEAS-08 legit mail (mailing-list heavy); phishing is Nazario: source/style differences may inflate or distort separation.",
                  "Threshold is the validation-derived one, unchanged."]
json.dump(out, open("results/stress_eval.json", "w"), indent=2)
