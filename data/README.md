# Data

**Do not commit datasets.** `data/` is git-ignored except `README.md` and `ACCESS.md`.

Expected layout before running anything:

```
data/raw/d1/train.parquet
data/raw/d1/validation.parquet
data/raw/d1/test.parquet
data/raw/stress/Nazario.csv
data/raw/stress/CEAS_08.csv
data/raw/stress/Nigerian_Fraud.csv      # only needed by `make probe`
data/raw/stress/SpamAssasin.csv         # only needed by `make probe` (spelling is the dataset's own)
```

## 1. D1: PhishingEmailDetectionv2.0 (required)

The dataset is on Hugging Face and its parquet files are stored with Git LFS, so install `git-lfs` first if needed.

```bash
git lfs install
git clone https://huggingface.co/datasets/cybersectony/PhishingEmailDetectionv2.0
mv PhishingEmailDetectionv2.0/data/train-00000-of-00001.parquet       data/raw/d1/train.parquet
mv PhishingEmailDetectionv2.0/data/validation-00000-of-00001.parquet  data/raw/d1/validation.parquet
mv PhishingEmailDetectionv2.0/data/test-00000-of-00001.parquet        data/raw/d1/test.parquet
```

(Run these from the project root; delete or move the clone out of the project afterwards.)


## 2. Stress-test corpus (required for `make data` and `make stress-eval`)

The held-out corpus comes from "Phishing Email Curated Datasets" (Champa et al.), Zenodo record 8339691, licence CC BY 4.0. Zenodo is the authoritative source. We obtained the files from a GitHub mirror whose bytes match the md5 sums on the Zenodo record:

```bash
git clone https://github.com/rokibulroni/Phishing-Email-Dataset
mv Phishing-Email-Dataset/Nazario.csv           data/raw/stress
mv Phishing-Email-Dataset/CEAS_08.csv           data/raw/stress
mv Phishing-Email-Dataset/Nigerian_Fraud.csv    data/raw/stress
mv Phishing-Email-Dataset/SpamAssasin.csv       data/raw/stress

```

(Run these from the project root; delete or move the clone out of the project afterwards.)

If the mirror is unavailable, download the same four CSVs from https://zenodo.org/records/8339691. Ignore the mirror's README (generic template, wrong licence).

Used in the stress set: `Nazario.csv` (phishing positives) and the label-0 rows of `CEAS_08.csv` (legitimate negatives). `Nigerian_Fraud.csv` and `SpamAssasin.csv` are only probed for overlap with D1; SpamAssassin was rejected because 43% of it overlaps D1.

## 3. Everything Built

Outputs (all regenerated, seed 42):

| File | Contents |
| --- | --- |
| `clean.parquet` | Normalized, deduplicated D1 emails (labels 0/1) with cluster IDs |
| `splits.csv` | **Frozen** train/validation/test IDs (cluster-based 70/15/15, SHA-256 verified on every load) |
| `stress_clean.parquet`, `stress_A.parquet`, `stress_B_scaled.parquet`, `stress_split.csv` | Stress corpus: all, Part A (unaltered, 8.2% prevalence), Part B (scaled to 1.0%) |
| `interim/` | Intermediate files |

Never edit `splits.csv` after the freeze, and never use the stress corpus for training or threshold selection.

## Not used

- **D2** (`zefang-liu/phishing-email-dataset`): not downloaded. D1 alone passed the audit and the size floor, and the team chose to skip D2.
