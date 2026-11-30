"""Leakage check (to be reviewed by two team members, per the proposal).

Checks (exit code 1 if any fails):
 1. splits.csv matches the frozen SHA-256; ids unique, complete, one of train/val/test.
 2. No cluster_id spans two splits.
 3. No exact-duplicate text (SHA-256 recomputed from text) spans two splits.
 4. INDEPENDENT near-dup check: MinHash LSH is rebuilt from text (stored cluster ids not trusted);
    no pair with estimated Jaccard >= 0.8 spans two splits.
 5. TF-IDF vocabulary and CNN vocabulary artifacts equal a refit on TRAIN ONLY, contain no token seen
    only outside train, and a negative control shows a train+val fit WOULD differ (check can fail).
 6. Stress corpus: no exact/near overlap with any D1 split; stress parts A/B share no cluster.
 7. Validation-only result files contain no test metrics.
"""
import glob, hashlib, json, os, sys
import pandas as pd
from datasketch import MinHashLSH
from sklearn.feature_extraction.text import TfidfVectorizer
from src.data_io import SPLITS, FROZEN_SPLITS_SHA256, load_splits
from src.build_clean import minhash, sha256, NUM_PERM, JACCARD
from src.cnn_tokenizer import Tokenizer, tokenize
from src.b1_tfidf_lr import fit_b1

res, failed = {}, []
def check(name, ok, detail=""):
    res[name] = {"pass": bool(ok), "detail": detail}; print(("PASS " if ok else "FAIL ") + name, detail)
    if not ok: failed.append(name)

# 1
sha = hashlib.sha256(open(SPLITS, "rb").read()).hexdigest()
check("1a_splits_csv_frozen_hash", sha == FROZEN_SPLITS_SHA256, sha[:12])
clean = pd.read_parquet("data/clean.parquet"); sp = pd.read_csv(SPLITS)
check("1b_ids_unique_and_complete", sp.id.is_unique and set(sp.id) == set(clean.id) and len(sp) == len(clean), f"{len(sp)} rows")
check("1c_split_names", set(sp.split) == {"train", "val", "test"}, str(sp.split.value_counts().to_dict()))
d = clean.merge(sp[["id", "split"]], on="id", validate="1:1")
# 2
cs = d.groupby("cluster_id").split.nunique(); check("2_no_cluster_crosses_split", (cs == 1).all(), f"{int((cs > 1).sum())} crossing of {len(cs)} clusters")
# 3
d["sha_re"] = d.text.map(sha256)
check("3a_stored_sha_matches_text", (d.sha_re == d.sha256).all())
hs = d.groupby("sha_re").split.nunique(); check("3b_no_exact_dup_crosses_split", (hs == 1).all(), f"{int((hs > 1).sum())} crossing; {int(d.sha_re.duplicated().sum())} dup hashes total")
# 4
mh = [minhash(t) for t in d.text]; lsh = MinHashLSH(threshold=JACCARD, num_perm=NUM_PERM)
for i, m in enumerate(mh): lsh.insert(str(i), m)
cross = tot = 0; spl = d.split.to_numpy()
for i, m in enumerate(mh):
    for j in lsh.query(m):
        j = int(j)
        if j > i and mh[i].jaccard(mh[j]) >= JACCARD:
            tot += 1; cross += spl[i] != spl[j]
check("4_no_near_dup_pair_crosses_split", cross == 0, f"{cross} crossing of {tot} near-dup pairs")
# 5
sps = load_splits(); tr = sps["train"]
if os.path.exists("artifacts/tfidf_vocab.json"):
    saved = set(json.load(open("artifacts/tfidf_vocab.json")))
    vec, _ = fit_b1(tr); check("5a_tfidf_vocab_equals_train_refit", saved == set(vec.vocabulary_), f"{len(saved)} terms")
    other = pd.concat([sps["val"], sps["test"]]); v2 = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True, token_pattern=r"(?u)<?\b\w[\w']*\b>?").fit(pd.concat([tr, sps["val"]]).text)
    check("5b_negative_control_trainval_fit_differs", saved != set(v2.vocabulary_), "train+val fit gives a different vocab, so the check can detect leakage")
else: check("5a_tfidf_vocab_equals_train_refit", False, "artifacts/tfidf_vocab.json missing (run src.run_baselines)")
trtok = {t for x in tr.text for t in tokenize(x)}
for f in sorted(glob.glob("artifacts/*_vocab.json")):
    if f.endswith("tfidf_vocab.json"): continue
    v = Tokenizer.load(f).vocab
    check(f"5c_{os.path.basename(f)}_tokens_subset_of_train", set(v) - {"<pad>", "<unk>"} <= trtok)
    check(f"5d_{os.path.basename(f)}_equals_train_refit", v == Tokenizer.fit(tr.text).vocab)
# 6
if os.path.exists("data/stress_clean.parquet"):
    st = pd.read_parquet("data/stress_clean.parquet", columns=["id", "text", "cluster_id", "part", "sha256"])
    check("6a_stress_no_exact_overlap_with_D1", not set(st.sha256) & set(d.sha_re))
    nn = sum(bool(lsh.query(minhash(t))) for t in st.text)
    check("6b_stress_no_near_overlap_with_D1", nn == 0, f"{nn} of {len(st)} stress rows near a D1 row")
    cp = st.groupby("cluster_id").part.nunique(); check("6c_stress_no_cluster_crosses_A_B", (cp == 1).all())
# 7
bad = [f for f in glob.glob("results/*_val.json") if "test_at_frozen" in open(f).read()]
check("7_val_result_files_have_no_test_metrics", not bad, str(bad))
res["overall_pass"] = not failed; os.makedirs("results", exist_ok=True)
json.dump(res, open("results/leakage_report.json", "w"), indent=2)
print("OVERALL", "PASS" if not failed else f"FAIL {failed}"); sys.exit(1 if failed else 0)
