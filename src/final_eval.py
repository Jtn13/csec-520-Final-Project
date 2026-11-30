"""Step 20: score the frozen TEST split ONCE, for B0/B1/B2 at three operating points:
 frozen 0.1%-FPR threshold (from validation), fixed 0.5, isotonic-calibrated score > 0.5.
Guards: verifies the freeze manifest; refuses to run again once results/TEST_EVALUATED.lock exists.
--dry-run evaluates on VALIDATION instead (writes *_DRYRUN files, no lock) to check the plumbing.
This script replaces `run_baselines --final` (that flag is now disabled)."""
import argparse, datetime, json, os, sys
from src.data_io import load_splits
from src.metrics import evaluate
from src.model_io import add_cis, calibrator, get_scorers, load_manifest, save_scores, verify_manifest, MODELS

LOCK = "results/TEST_EVALUATED.lock"
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="cnn"); ap.add_argument("--dry-run", action="store_true"); a = ap.parse_args()
man = load_manifest(); verify_manifest(man)
if man["tag"] != a.tag: raise SystemExit(f"manifest was frozen for tag {man['tag']}, not {a.tag}")
if not a.dry_run and os.path.exists(LOCK):
    raise SystemExit(f"TEST ALREADY EVALUATED ({open(LOCK).read().strip()}). The test split is scored once; report those results.")
sp = load_splits(); df = sp["val"] if a.dry_run else sp["test"]; name = "val_DRYRUN" if a.dry_run else "test"
scorers = get_scorers(a.tag); out = {"split": name, "n": len(df), "tag": a.tag, "freeze_manifest_utc": man["frozen_at_utc"], "models": {}}
for m in MODELS:
    s = scorers[m](df); thr = man["thresholds"][m]
    r = {"frozen_0.1pct_fpr": add_cis(evaluate(s, df.label, thr)),
         "isotonic_0.5": add_cis(evaluate(calibrator(m).predict(s), df.label, 0.5)),
         "fixed_0.5": add_cis(evaluate(s, df.label, 0.5)) if m != "B0" else "n/a: B0 score is not a probability"}
    out["models"][m] = r; save_scores(f"results/scores_{name if a.dry_run else 'test'}_{m}.csv", df.id, df.label, s)
    f = r["frozen_0.1pct_fpr"]; print(m, {k: round(f[k], 4) for k in ("recall", "realized_fpr", "precision", "pr_auc")})
b = out["models"]["B2"]["frozen_0.1pct_fpr"]
out["hypothesis_B2"] = {"claim": "recall >= 0.90 at 0.1% FPR on the frozen test split, threshold from validation only", "recall": b["recall"],
                        "recall_wilson95": b["recall_wilson95"], "realized_fpr": b["realized_fpr"], "met_on_point_estimate": bool(b["recall"] >= 0.90)}
path = "results/final_test_DRYRUN.json" if a.dry_run else "results/final_test.json"
json.dump(out, open(path, "w"), indent=2)
if not a.dry_run: open(LOCK, "w").write(f"test scored {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} tag={a.tag}\n")
print("wrote", path, "| hypothesis:", out["hypothesis_B2"])
