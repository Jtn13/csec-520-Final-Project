"""Candidate stress-corpus probe -> results/stress_candidates_probe.json.
For each candidate file: raw stats and exact + near-dup (Jaccard>=0.8) overlap with D1 clean. Full files (no sampling)."""
import json, pandas as pd
from datasketch import MinHashLSH
from src.normalize import normalize_full
from src.build_clean import minhash, sha256, NUM_PERM, JACCARD

FILES = ["Nazario.csv", "CEAS_08.csv", "Nigerian_Fraud.csv", "SpamAssasin.csv"]
d1 = pd.read_parquet("data/clean.parquet", columns=["text", "sha256"])
lsh = MinHashLSH(threshold=JACCARD, num_perm=NUM_PERM)
for i, t in enumerate(d1.text): lsh.insert(str(i), minhash(t))
h1, out = set(d1.sha256), {}
lab = lambda x: {str(k): int(v) for k, v in x.value_counts().sort_index().items()}
for fn in FILES:
    s = pd.read_csv(f"data/raw/stress/{fn}")
    raw = s.subject.fillna("").astype(str) + "\n" + s.body.fillna("").astype(str)
    f = pd.DataFrame([normalize_full(x) for x in raw]); f["label"] = s.label.values
    ok = f[f.status == "ok"].copy()
    ok["ex"] = ok.text.map(sha256).isin(h1); ok["near"] = [bool(lsh.query(minhash(t))) for t in ok.text]
    out[fn] = {"raw_rows": len(s), "raw_labels": lab(s.label), "usable_rows_after_normalize": len(ok), "usable_labels": lab(ok.label),
               "exact_overlap_with_D1": int(ok.ex.sum()), "near_or_exact_overlap_with_D1": int(ok.near.sum()),
               "near_overlap_by_label": lab(ok[ok.near].label), "overlap_fraction": round(float(ok.near.mean()), 4)}
    print(fn, json.dumps(out[fn]), flush=True)
json.dump(out, open("results/stress_candidates_probe.json", "w"), indent=2)
