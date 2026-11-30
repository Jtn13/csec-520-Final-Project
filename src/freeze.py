"""The freeze gate. Computes each model's threshold (99.9th percentile of VALIDATION legit scores) and records
SHA-256 of every file that defines the evaluation. final_eval / stress_eval refuse to run if any hash changed.
Usage: python -m src.freeze --tag cnn      (refuses to overwrite an existing manifest without --force)"""
import argparse, datetime, json, os
from src.metrics import threshold_from_validation
from src.model_io import MANIFEST, MODELS, load_scores, sha256_file

ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="cnn"); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
if os.path.exists(MANIFEST) and not a.force:
    raise SystemExit(f"{MANIFEST} already exists - the freeze is final. Use --force only if you document why.")
files = ["data/splits.csv", "data/clean.parquet", "data/stress_A.parquet", "data/stress_B_scaled.parquet", "artifacts/tfidf_vocab.json",
         "artifacts/b1.joblib", f"artifacts/{a.tag}.pt", f"artifacts/{a.tag}_vocab.json"] + [f"artifacts/isotonic_{m}.joblib" for m in MODELS]
missing = [f for f in files if not os.path.exists(f)]
if missing: raise SystemExit(f"cannot freeze, missing: {missing} (run export_scores, calibrate first)")
th = {}
for m in MODELS:
    d = load_scores(m); th[m] = threshold_from_validation(d.score, d.label)
man = {"tag": a.tag, "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "rule": "threshold = 99.9th percentile of validation legitimate scores; flag when score > threshold", "thresholds": th,
       "sha256": {f: sha256_file(f) for f in files}}
json.dump(man, open(MANIFEST, "w"), indent=2); print(json.dumps({"thresholds": th, "files_hashed": len(files)}, indent=2))
