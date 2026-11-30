# Submission Manifest: Project 4

Fill this in before submitting. The grading agent reads it first.

## Student
- Names: Adam Levin, Owen Carter, Cassidy Khachetoorian, Jack Nardi

## Course level
- [x] 520 (undergraduate)
- [ ] 620 (graduate)

---

## Dataset D1 in /data/raw/d1
- Name / source / version / retrieval date: PhishingEmailDetectionv2.0 (D1), Hugging Face, `cybersectony/PhishingEmailDetectionv2.0`, version 2.0, 11-11-2026.
- How to obtain it (command or steps):
```
    git clone https://huggingface.co/datasets/cybersectony/PhishingEmailDetectionv2.0
    mv PhishingEmailDetectionv2.0/data/test-00000-of-00001.parquet /data/raw/d1/test.parquet
    mv PhishingEmailDetectionv2.0/data/train-00000-of-00001.parquet /data/raw/d1/train.parquet
    mv PhishingEmailDetectionv2.0/data/validation-00000-of-00001.parquet /data/raw/d1/validation.parquet

```
- Duplicate messages: removed? how many? what effect on your results?
yes, 4,716 removed (SHA-256 of the normalized text). This was 432 legitimate (11,069 to 10,637) and 4,284 phishing (10,651 to 6,367). The 22,644 raw emails first lost 709 empty rows and 215 rows under 10 tokens, leaving 21,720. After dedup, 17,004 remain.

## Dataset Stress Corpus in /data/raw/stress
- Name / source / version / retrieval date: "Phishing Email Curated Datasets" Champa et al. curated datasets (via GitHub mirror), Zenodo record 8339691 version 1, downloaded from the GitHub mirror `rokibulroni/Phishing-Email-Dataset` (hashes matched), 11-11-2026.
- How to obtain it (command or steps):
```
    git clone https://github.com/rokibulroni/Phishing-Email-Dataset
    mv Phishing-Email-Dataset/Nazario.csv data/raw/stress
    mv Phishing-Email-Dataset/CEAS_08.csv data/raw/stress
    mv Phishing-Email-Dataset/Nigerian_Fraud.csv data/raw/stress
    mv Phishing-Email-Dataset/SpamAssasin.csv data/raw/stress

```
- Duplicate messages: removed? how many? what effect on your results?
No exact duplicates and no overlap with D1 for selected files of Nazario and CEAS-08.
SpamAssassin was rejected because 43.3% of it overlaps D1

## How to reproduce
```bash
make setup
make reproduce
```

--- 

## 1. What is included

| Item | Where |
| --- | --- |
| Final report | `report/` |
| Code | `src/`, `tests/`, `Makefile`, `requirements.txt` |
| Reproduction instructions | `README.md` (quick start), `data/README.md` (how to obtain the data) |
| Data provenance and checksums | `data/ACCESS.md` |
| Frozen split IDs | `data/splits.csv` (SHA-256 `bc079ef5d4e0325649ee5e75c4a5a83e4397771ce7d58659ebacdde2c0c62eea`) |
| Results (JSON, score CSVs, figures) | `results/`, bundled in `results_bundle.zip` |
| Freeze manifest (hashes of data, models, thresholds taken before test) | `results/freeze_manifest.json` |
| Label-audit protocol, sample and labels | `docs/label_audit_protocol.md`, `audit/` |
| Chronological project log; step-to-file maps | `docs/PROJECT_LOG.md`, `docs/STEP_FILE_MAP.md`, `docs/STEP_FILE_MAP_PART2.md` |

Raw data is not included (see `data/README.md`).

## 2. Hypothesis and outcome

**Hypothesis.** A deep neural network reaches at least 90% recall at 0.1% FPR on the frozen test split, with the threshold chosen on validation data only.

**Outcome: not supported.** Test split: 955 phishing, 1,596 legitimate emails; threshold = 99.9th percentile of validation legitimate scores.

| Model | Recall (95% CI) | Realized FPR |
| --- | --- | --- |
| B0 rule | 0.7% (0.4-1.5%) | 0.06% |
| B1 TF-IDF + LR | 53.1% (49.9-56.2%) | 0.19% |
| B2 CNN | 25.9% (23.2-28.7%) | 0.06% |

- Ranking quality is high (test ROC-AUC 0.997 for B1 and B2), and at a fixed 0.5 threshold recall is about 97% but FPR is 0.9-2.4%, well above the 0.1% budget.
- The strict threshold rests on about two validation emails and is unstable (bootstrap recall for B2: median 26%, 95% range 21-51%).
- On the held-out stress corpus the frozen thresholds catch 1-10% of phishing and the FPR rises to 0.4-0.8%.
- A formatting-only control reaches ROC-AUC 0.76, so part of the skill is source identification.

## 3. Rules followed

- Only D1 (`cybersectony/PhishingEmailDetectionv2.0`) was used for training and evaluation. D2 was not used.
- Splits are cluster-based (near-duplicates stay together), stratified, seed 42, and frozen before modelling. Every load verifies the hash.
- Vocabulary, IDF weights, thresholds and early stopping use training or validation data only.
- The freeze manifest was written before the test split was scored; the test split was scored once (`results/TEST_EVALUATED.lock`), then the stress corpus.
- Two full runs from raw data produced identical file hashes, thresholds and score files (timestamps aside).

## 4. Deviations and known limitations

1. **D2 skipped** by team decision; D1 passed the audit and size floor (17,004 emails after cleaning vs the 10,000 floor).
2. **Label audit by group** The 200-email audit (weighted error 0.76%, trigger 15%) was labelled from text only, with the auditor blind to the dataset labels.
3. **Dataset scope.** D1's "phishing" class is mostly commercial spam; claims are scoped to malicious or unsolicited mail.
4. **Stress corpus** is one phishing collection (Nazario) and one mailing-list-heavy legitimate collection (CEAS-08); the files came from a GitHub mirror whose md5 sums match the Zenodo record.
5. **Not done:** DistilBERT / pre-trained transformer stretch goal; header or sender features.

---

## 6. Contributions

| Member | Contribution |
| --- | --- |
| Adam Levin | data loader, and stress-test data preparation, the CNN, E1/E2, calibration, and stress evaluation |
| Jack Nardi | data loader, and stress-test data preparation, the CNN, E1/E2, calibration, and stress evaluation |
| Owen Carter | Data acquisition, parsing, dedup, label audit, frozen splits,  B0, B1, the metrics harness, and split-leakage check |
| Cassidy Khachetoorian | Data acquisition, parsing, dedup, label audit, frozen splits,  B0, B1, the metrics harness, and split-leakage check |


## AI-use acknowledgment
Per the syllabus policy, briefly note any substantive use of AI assistants.
See `README.md'
