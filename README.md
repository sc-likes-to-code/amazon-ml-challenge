<p align="center">
  <img src="assets/hero.svg" width="100%" alt="Business Entity Resolution for the Amazon ML Challenge 2026: 0.834 macro F0.5, 90.8% precision, 99.999% search-space reduction, 6.5 times better than a rule baseline">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Macro%20F0.5-0.834-ff9900?style=flat-square&labelColor=0b0b0c" alt="Macro F0.5 0.834">
  <img src="https://img.shields.io/badge/Precision-90.8%25-ff9900?style=flat-square&labelColor=0b0b0c" alt="Precision 90.8%">
  <img src="https://img.shields.io/badge/PR--AUC-0.985-26252a?style=flat-square&labelColor=0b0b0c" alt="PR-AUC 0.985">
  <img src="https://img.shields.io/badge/LightGBM-4.7-26252a?style=flat-square&labelColor=0b0b0c" alt="LightGBM 4.7">
  <img src="https://img.shields.io/badge/DuckDB-1.5-26252a?style=flat-square&labelColor=0b0b0c&logo=duckdb&logoColor=fff" alt="DuckDB 1.5">
  <img src="https://img.shields.io/badge/Python-3.13-26252a?style=flat-square&labelColor=0b0b0c&logo=python&logoColor=fff" alt="Python 3.13">
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#what-we-learned">What we learned</a> ·
  <a href="#repository-map">Repository map</a> ·
  <a href="#reproduce">Reproduce</a> ·
  <a href="#team">Team</a>
</p>

<br>

## The problem

Three sources describe the same businesses, but they don't share an ID and they rarely agree on spelling. *"Sharma Traders Pvt Ltd, Near SBI ATM, MG Rd"* in one source might be *"SHARMA TRADERS PRIVATE LIMITED, M.G. Road"* in another. For each record in the clean reference source (S1), the task is to find every matching record in the two noisy sources (S2 and S3), or to say confidently that there are none.

| | Training | Test |
|---|--:|--:|
| Reference entities (S1) | **2,206,821** | **1,732,544** |
| Candidate records (S2 + S3) | **10,320,219** | **9,969,589** |
| Known true links | **7,638,365** | hidden |
| Countries | US, India | US, India, **France (unseen)** |

Scoring is **macro F0.5**: an F-score per S1 entity, averaged, with precision weighted twice as heavily as recall. Merging two different businesses costs more than missing a link, and an entity with no matches only scores if you predict an empty list. The full brief is in [docs/PROBLEM_STATEMENT.md](docs/PROBLEM_STATEMENT.md).

<br>

## Results

> [!IMPORTANT]
> **0.834 macro F0.5** on 3,950 held-out entities, with **90.8% precision** and **70.3% recall**. On a second, untouched 2,976-entity holdout the shipped model scored **0.828** and a tuned challenger **0.833**, so the result holds up on data it never saw.

<p align="center">
  <img src="assets/models.svg" width="100%" alt="Model comparison by macro F0.5: LightGBM 0.833, HistGBDT 0.829, XGBoost 0.828, Random Forest 0.819, Logistic Regression 0.766, rule baseline 0.128">
</p>

| Metric | Value |
|---|--:|
| Macro F0.5 (source-specific thresholds) | **0.8339** |
| Macro precision / recall | **90.84%** / 70.29% |
| ROC-AUC / PR-AUC | 0.9993 / **0.9855** |
| F0.5 on entities with no match (singletons) | 0.882 |
| False merges in validation | **288** of 318,024 candidate pairs (0.09%) |
| Gain over a similarity-rule baseline (F0.5 0.128) | **6.5×** |
| LightGBM training time | 12.4 s |

<br>

## How it works

<p align="center">
  <img src="assets/pipeline.svg" width="100%" alt="Pipeline: data audits, DuckDB blocking, 36 pairwise features, LightGBM matching, source-specific thresholds">
</p>

### 1 · Audit the data before modelling it

Eight audits over all 12.5M training rows came first: missing values, duplicate collisions, Unicode and encoding damage, name and address representation, ground-truth integrity and cross-source consistency ([reports/data_quality](reports/data_quality)). They turned up the facts the design rests on:

- **5.58%** of reference entities have no match at all, so predicting an empty list has to be a deliberate, scored decision.
- **3.33%** of S3 addresses are empty, so name features must carry those pairs on their own.
- Names and addresses vary mostly by punctuation, spacing, abbreviations and word order, which suggested *compact* keys (lowercase, alphanumerics only) over raw strings.

### 2 · Blocking: search 0.001% of the pairs, keep 75% of the matches

Comparing every S1 entity with every S2/S3 record would mean about **2.3 × 10¹³** comparisons. Instead, each entity is paired only with records sharing at least one blocking key, built in DuckDB:

| Key | Built from | Why it's there |
|---|---|---|
| Compact name | `country + alphanumeric name` | High-precision anchor |
| Name prefix 6 + address digits | `name[:6] + street/PIN numbers` | Catches renamed businesses at the same number |
| Name prefix 4 + address prefix 6 | `name[:4] + addr[:6]` | Catches abbreviations and suffix changes |
| Address prefix 10 *(capped at 100)* | `addr[:10]` | Recovers matches whose names disagree |
| Name prefix 6 *(capped at 250)* | `name[:6]` | Broad recall net |

Each key is capped so that very common prefixes ("private", "main street") can't explode the candidate set. Together the keys reach a **75.0% recall ceiling** at about **81 candidates per entity**, a **99.999%** cut in the search space.

<p align="center">
  <img src="assets/blocking.svg" width="100%" alt="Blocking recall rises from 23% with one rule to 75% with the final rule set, at about 81 candidates per entity">
</p>

### 3 · 36 features per candidate pair

All features are computed as vectorised SQL in DuckDB, at about **39,000 pairs per second**:

- **Name (13):** exact matches on raw, normalised and compact forms; Jaro-Winkler; Levenshtein distance and ratio; prefix agreement; token Jaccard and containment; length difference and ratio
- **Address (11):** missing-value flags, exact and compact matches, Jaro-Winkler, prefix agreement, token Jaccard, and agreement of the digits (street numbers, ZIP and PIN codes)
- **Metadata (6):** source flag and field lengths
- **Provenance (6):** which blocking keys produced the pair, and how many of them agree

### 4 · Model selection on an entity-level split

The 1.62M labelled candidate pairs (3.2% positive) were split **by S1 entity** using a deterministic hash: 80% for training, 20% for validation. Every candidate of an entity stays on one side, so no entity leaks into both. Five classifiers and a rule baseline were trained on identical features, and each was scored with the competition metric, not with accuracy. **LightGBM** won, with the best F0.5, precision and recall. A five-configuration hyperparameter search was then checked against a separate holdout.

### 5 · Decision rules tuned for F0.5

Because the metric punishes false merges, the decision threshold sits well above 0.5. A grid search over per-source thresholds settled on **θ = 0.65 for S2** and **θ = 0.55 for S3**: S2 needs stricter evidence, while S3 rewards a little more recall. If no candidate clears its threshold, the entity gets an empty prediction, so singletons are handled by the model rather than by a special case.

### 6 · Inference at full scale

The test run streams 1.73M entities in 50k chunks against about 10M candidate records held in DuckDB (under 1.5 GB of RAM to load). It scores pairs in batches and writes `matching_results.tsv` and `candidate_pairs.tsv` line by line. Both files pass the official submission validator.

<br>

## What we learned

- **The real ceiling is in blocking, not the model.** The classifier's ROC-AUC is 0.9993, but 25% of true links never reach it. The next gains are in candidate generation: phonetic keys, and embedding neighbours for names that share no prefix.
- **Most false merges come from chains and branches.** 78% of the 288 false positives were the same brand at a different address in the same city, found by a single blocking key.
- **Most misses come from missing addresses.** 39% of false negatives had an empty S2/S3 address, and 19% were heavy acronyms (Jaro-Winkler below 0.70).
- **Calibrate for the metric you're scored on.** Moving from a 0.5 threshold to per-source thresholds raised precision without changing the model.

<br>

## Repository map

```
src/
├── config.py              every path and threshold, relative to the repo
├── data/                  loading and text normalisation (normalised and compact forms)
├── blocking/              key generators and the DuckDB candidate indexer
├── candidate_generation/  multi-key union, caps, provenance tracking
├── features/              the 36-feature registry, written as SQL expressions
├── modeling/              trainers, the competition's macro F0.5, decision rules, error analysis
└── evaluation/            blocking quality: recall, reduction ratio, block skew
scripts/                   one runnable script per audit, data-prep step and experiment
experiments/*/results/     raw JSON behind every number in this README
reports/data_quality/      the eight data audits
docs/                      a write-up for each phase: blocking → candidates → features → models → inference
tests/                     metric edge cases, singleton handling, inference schema
```

<br>

## Reproduce

```powershell
pip install -r requirements.txt

# Put the challenge files in data/train/ and data/test/ (or set BER_DATA_DIR), then:
python scripts/derived_data_prep.py                   # normalised parquet copy of each source
python scripts/build_ground_truth_pairs.py            # one row per true link, used for training and scoring
python -m pytest                                      # metric, singleton and submission-format checks
python scripts/modeling/run_phase6_pipeline.py --smoke-test   # quick run on 2k entities
python scripts/modeling/run_phase6_pipeline.py        # full 20k-entity benchmark; saves models/*.pkl
python scripts/modeling/run_phase7_inference.py       # writes output/matching_results.tsv and candidate_pairs.tsv
```

All paths live in [`src/config.py`](src/config.py) and are relative to the repository. The challenge data, trained models and the challenge's own submission validator aren't redistributed here. To run the validator checks, copy it to `utils/validate_submission.py`.

<br>

## Team

**Team BeyondBinary**

| | |
|---|---|
| **Anwesha Banerjee** | [@Anwesha003](https://github.com/Anwesha003) |
| **Shourjya Chakraborty** | [@sc-likes-to-code](https://github.com/sc-likes-to-code) |
| **Aishi Mukhopadhyay** | [@AM-Coder51](https://github.com/AM-Coder51) |

<br>

<p align="center">
  <sub>Built by <b>Team BeyondBinary</b> (Anwesha Banerjee, Shourjya Chakraborty and Aishi Mukhopadhyay) for the Amazon ML Challenge 2026 · Python · DuckDB · LightGBM · scikit-learn · XGBoost</sub>
</p>
