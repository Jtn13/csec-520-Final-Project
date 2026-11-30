"""Consolidate every number quoted in the final report into results/metrics.json.

Reads only existing result files (no model is run, no data is touched) and copies the relevant values under stable keys,
each with the source file recorded in `_sources`. The report's appendix maps each reported number to a key path here.
Run after the post-freeze steps:  python -m src.make_metrics   (or: make metrics)
metrics.json is NOT part of the freeze manifest (it is derived)."""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
a = ap.parse_args()
R = lambda f: json.load(open(os.path.join(a.results, f)))

clean, splits, stress_rep = R("clean_report.json"), R("splits_report.json"), R("stress_report.json")
audit, leak = R("label_audit_result.json"), R("leakage_report.json")
final, stress, cnn = R("final_test.json"), R("stress_eval.json"), R("cnn_val.json")
base, e1, e2, rob = R("baselines_val.json"), R("e1_val.json"), R("e2_val.json"), R("threshold_robustness.json")
man = R("freeze_manifest.json")

out = {
    "_sources": {
        "data": "clean_report.json, splits_report.json, stress_report.json", "audit": "label_audit_result.json",
        "leakage": "leakage_report.json", "test": "final_test.json", "stress": "stress_eval.json",
        "cnn_training": "cnn_val.json", "validation": "baselines_val.json, e2_val.json", "e1": "e1_val.json",
        "robustness": "threshold_robustness.json", "freeze": "freeze_manifest.json"},
    "data": {"clean": clean, "splits": splits["counts"], "splits_sha256": splits["sha256_splits_csv"], "stress": stress_rep},
    "audit": audit,
    "leakage": {k: v for k, v in leak.items()},
    "test": final["models"], "test_n": {"n": final["n"]},
    "stress": stress["parts"],
    "cnn_training": cnn,
    "validation_baselines": base, "e1": e1, "e2": e2, "threshold_robustness": rob,
    "freeze_manifest_sha256": man.get("sha256", man.get("files", man)),
}
path = os.path.join(a.results, "metrics.json")
json.dump(out, open(path, "w"), indent=1, sort_keys=False)
print("wrote", path)
