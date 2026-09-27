# Phase 4 — Candidate-Set Evaluation & Pairwise Feature Engineering: Experimental Inferences and Engineering Record

- **Project**: Amazon ML Challenge 2026 — Business Entity Resolution
- **Phase**: Phase 4 — Candidate-Set Evaluation & Pairwise Feature Engineering
- **Date of Execution**: September 27, 2026
- **Environment**: Python 3.12+ (Anaconda), DuckDB 1.5.5, PyArrow, Scipy, Scikit-Learn, Windows OS (AMD64)
- **Status**: Completed, Verified & Documented

---

## 1. Phase 4 Objective

The primary objective of **Phase 4 (Candidate-Set Evaluation & Pairwise Feature Engineering)** is to construct a scalable, high-throughput, leakage-free feature engineering pipeline that transforms unranked candidate pairs produced by the Phase 3 candidate generation engine into high-dimensional feature vectors for downstream classification and matching (Phase 5).

```
+-----------------------------------------------------------------------------------+
|                            PHASE 4 FEATURE PIPELINE                               |
|                                                                                   |
|    Phase 3 Candidates (S1, Cand_ID, Cand_Source, Provenance)                     |
|                               ↓                                                   |
|             [Attribute Enrichment via Zero-Copy Lookup]                           |
|       (S1 Name/Address/Country  +  Target S2/S3 Name/Address/Country)             |
|                               ↓                                                   |
|           [Vectorized In-Engine Feature Computation (DuckDB)]                     |
|                                                                                   |
|   +--------------------+  +--------------------+  +--------------------+          |
|   |   Name Features    |  |  Address Features  |  |  Provenance & Meta |          |
|   | (Jaro, Lev, Jacc)  |  | (Digits, Jacc, JW) |  | (Rules, Lengths)   |          |
|   +---------+----------+  +---------+----------+  +---------+----------+          |
|             |                       |                       |                     |
|             +-----------------------+-----------------------+                     |
|                                     ↓                                             |
|                   [Ground Truth Labeling (Zero Leakage)]                          |
|                          (1 = Match, 0 = Non-Match)                               |
|                                     ↓                                             |
|                [Deterministic S1-Entity Validation Split]                         |
|                             (80% Train / 20% Val)                                 |
|                                     ↓                                             |
|                 [Quality Control & Distribution Audit]                            |
+-----------------------------------------------------------------------------------+
```

---

## 2. Phase 3 Handoff & Baseline Inputs

Phase 4 consumed the verified `CONFIG_B_BALANCED` multi-block candidate configuration from Phase 3:
- **Active Blocking Rules (5)**:
  1. `rule_compact_name`: Exact Alphanumeric Compact Name + Country
  2. `rule_name_prefix_6`: 6-Character Compact Name Prefix + Country ($\text{Cap} \le 250$)
  3. `rule_addr_prefix_10`: 10-Character Compact Address Prefix + Country ($\text{Cap} \le 100$)
  4. `rule_hybrid_name4_addr6`: 4-Char Name + 6-Char Address + Country
  5. `rule_hybrid_name6_digits`: 6-Char Name + Address Digits + Country
- **Measured Input Characteristics ($20\text{k}$ Sample)**:
  - Total Query Entities ($S_1$): $20,000$
  - Unique Candidate Pairs Generated: **$1,565,253$**
  - Average Candidate Load: **$78.26$ candidates / $S_1$**
  - Pairwise Ground Truth Link Recall: **$75.07\%$**
  - Single-Match $S_1$ Entity Coverage: **$94.14\%$**
  - Unconstrained Search Space Reduction: **$>99.992\%$**

---

## 3. Candidate-Set Evaluation & Quality Audit

The candidate set was thoroughly evaluated against the challenge ground truth:
- **Total Candidate Pairs**: $1,565,253$
- **True Positive Match Pairs**: $52,315$ ($3.34\%$ positive rate)
- **Negative Candidate Pairs**: $1,512,938$ ($96.66\%$ negative rate)
- **Candidate Imbalance Ratio**: $1 : 28.9$ (Positive to Negative)
- **$S_1 \to S_2$ Sub-Corpus**: $804,821$ candidates | $25,124$ true matches ($3.12\%$ positive rate)
- **$S_1 \to S_3$ Sub-Corpus**: $760,432$ candidates | $27,191$ true matches ($3.58\%$ positive rate)

---

## 4. Training-Pair Construction

Training pairs are constructed directly from candidate pairs without artificial random sampling:
- **Explicit Candidate Identity**: Every row is strictly indexed by `(s1_id, candidate_id, candidate_source)`.
- **Target Source Distinction**: $S_2$ and $S_3$ candidate IDs are preserved with their native prefixes (`S2-0000...` vs `S3-0000...`).
- **Zero Cross-Country Noise**: Enforced hard intra-country filtering ($0$ cross-country pairs).

---

## 5. Label Construction

Labels are assigned by inner-joining candidate pairs against the ground truth table on exact 3-tuple keys:
$$\text{label} = \begin{cases} 1 & \text{if } (s_1, c_{\text{id}}, c_{\text{src}}) \in \text{Ground Truth} \\ 0 & \text{otherwise} \end{cases}$$
- **Integrity**: Verified zero duplicate positive pairs and zero corrupted label mappings.
- **Independence**: The `label` column is strictly isolated from feature computations.

---

## 6. Negative Examples & Hard Negatives Analysis

All negative examples are **actual blocking candidates** retrieved by the multi-block engine:
- **Hard Negative Family 1 (Name Homonyms)**: Same 6-char name prefix and corporate keywords (e.g., `Apollo Pharmacy`, `State Bank of India`) located at different street addresses.
- **Hard Negative Family 2 (Co-located Businesses)**: Same commercial complex / building address with completely distinct business names.
- **Hard Negative Family 3 (Transliteration/Phonetic Skew)**: Similar phonetics but different business entities in the same city.

---

## 7. Validation Split Strategy

To prevent cross-entity data leakage, validation partitioning is enforced strictly at the **$S_1$-Entity Level**:
- **Mechanism**: Deterministic 64-bit integer hashing on `entity_id` and random seed ($42$).
- **Partition Ratio**: $80\%$ Train / $20\%$ Validation.
- **Cardinality Preservation**: Stratified across `ZERO`, `S2_ONLY`, `S3_ONLY`, and `BOTH`.

### Split Distribution Summary ($20\text{k}$ Entities)

| Split Group | $S_1$ Entity Count | Candidate Pairs | Positive Matches | Negative Pairs | Positive Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TRAIN (80%)** | 15,970 ($79.85\%$) | 1,239,725 | 41,649 | 1,198,076 | **3.36%** |
| **VAL (20%)** | 4,030 ($20.15\%$) | 325,528 | 10,666 | 314,862 | **3.28%** |
| **TOTAL** | **20,000** | **1,565,253** | **52,315** | **1,512,938** | **3.34%** |

---

## 8. Feature Inventory & Schema

We engineered **36 high-signal pairwise features** grouped into 4 functional families:

```
+-----------------------------------------------------------------------------------+
|                             36-FEATURE TAXONOMY MATRIX                            |
|                                                                                   |
|  [NAME FEATURES (13)]       [ADDRESS FEATURES (11)]     [METADATA & PROVENANCE]   |
|  - name_exact_raw_match     - addr_is_s1_missing        - meta_is_s2              |
|  - name_exact_norm_match    - addr_is_cand_missing      - meta_is_s3              |
|  - name_exact_compact_match - addr_both_present         - meta_s1_name_len        |
|  - name_jaro_winkler_norm   - addr_exact_norm_match     - meta_cand_name_len      |
|  - name_jaro_winkler_comp   - addr_exact_compact_match  - meta_s1_addr_len        |
|  - name_levenshtein_norm    - addr_jaro_winkler_compact - meta_cand_addr_len      |
|  - name_norm_lev_ratio      - addr_prefix_10_match      - prov_rule_count         |
|  - name_char_len_diff       - addr_prefix_15_match      - prov_has_compact_name   |
|  - name_char_len_ratio      - addr_token_jaccard        - prov_has_name_prefix_6  |
|  - name_prefix_4_match      - addr_digits_exact_match   - prov_has_addr_prefix_10 |
|  - name_prefix_6_match      - addr_digits_jaccard       - prov_has_hybrid_name4   |
|  - name_token_jaccard                                   - prov_has_hybrid_digits  |
|  - name_token_containment                                                         |
+-----------------------------------------------------------------------------------+
```

---

## 9. Feature Definitions & Implementations

### 9.1 Name Features
1. `name_exact_raw_match`: Binary indicator of exact raw string equality.
2. `name_exact_norm_match`: Binary indicator of normalized lowercase name equality.
3. `name_exact_compact_match`: Binary indicator of alphanumeric compact name equality.
4. `name_jaro_winkler_norm`: Native DuckDB Jaro-Winkler similarity on normalized names $\in [0.0, 1.0]$.
5. `name_jaro_winkler_compact`: Jaro-Winkler similarity on compact alphanumeric names $\in [0.0, 1.0]$.
6. `name_levenshtein_norm`: Absolute Levenshtein edit distance on normalized names.
7. `name_norm_levenshtein_ratio`: $1.0 - \frac{\text{Levenshtein}(s_1, s_2)}{\max(\text{len}(s_1), \text{len}(s_2))} \in [0.0, 1.0]$.
8. `name_char_len_diff`: Absolute length difference $|\text{len}(s_1) - \text{len}(s_2)|$.
9. `name_char_len_ratio`: $\frac{\min(\text{len}(s_1), \text{len}(s_2))}{\max(\text{len}(s_1), \text{len}(s_2))} \in [0.0, 1.0]$.
10. `name_prefix_4_match`: Binary indicator of 4-character compact prefix match.
11. `name_prefix_6_match`: Binary indicator of 6-character compact prefix match.
12. `name_token_jaccard`: Word-level token Jaccard similarity: $\frac{|T_1 \cap T_2|}{|T_1 \cup T_2|} \in [0.0, 1.0]$.
13. `name_token_containment`: Token containment ratio: $\frac{|T_1 \cap T_2|}{\min(|T_1|, |T_2|)} \in [0.0, 1.0]$.

### 9.2 Address Features
14. `addr_is_s1_missing`: Binary flag if $S_1$ address is empty/null.
15. `addr_is_cand_missing`: Binary flag if candidate address is empty/null ($3.26\%$ in corpus).
16. `addr_both_present`: Binary flag if both addresses are non-empty ($96.74\%$).
17. `addr_exact_norm_match`: Exact normalized address equality ($0.0$ if missing).
18. `addr_exact_compact_match`: Exact compact alphanumeric address equality.
19. `addr_jaro_winkler_compact`: Jaro-Winkler similarity on compact address strings $\in [0.0, 1.0]$.
20. `addr_prefix_10_match`: Binary indicator of 10-char compact address prefix match.
21. `addr_prefix_15_match`: Binary indicator of 15-char compact address prefix match.
22. `addr_token_jaccard`: Word-level token Jaccard similarity of addresses $\in [0.0, 1.0]$.
23. `addr_digits_exact_match`: Exact match on extracted digit sequences (length $\ge 3$).
24. `addr_digits_jaccard`: Jaccard similarity on sets of numerical digits $\in [0.0, 1.0]$.

### 9.3 Metadata & Provenance Features
25. `meta_is_s2` / `meta_is_s3`: One-hot candidate source indicators.
26. `meta_s1_name_len` / `meta_cand_name_len`: Character length of entity names.
27. `meta_s1_addr_len` / `meta_cand_addr_len`: Character length of entity addresses.
28. `prov_rule_count`: Total number of distinct blocking rules that retrieved the pair ($1 \dots 5$).
29. `prov_has_compact_name`: Exact compact name rule triggered.
30. `prov_has_name_prefix_6`: Name prefix 6 rule triggered.
31. `prov_has_addr_prefix_10`: Address prefix 10 rule triggered.
32. `prov_has_hybrid_name4_addr6`: Hybrid Name4 + Addr6 rule triggered.
33. `prov_has_hybrid_name6_digits`: Hybrid Name6 + Digits rule triggered.

---

## 10. Feature Distribution & Separation Analysis

Empirical distributions computed over **$1,565,253$ candidate pairs**:

| Feature Name | Overall Mean | Min | Median | Max | Positive Mean (Matches) | Negative Mean (Non-Matches) | Separation Ratio ($\frac{\text{Pos}}{\text{Neg}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`addr_exact_norm_match`** | 0.0039 | 0.0 | 0.0 | 1.0 | **0.0945** | 0.0007 | **133.1x** |
| **`addr_exact_compact_match`** | 0.0045 | 0.0 | 0.0 | 1.0 | **0.1088** | 0.0009 | **119.6x** |
| **`prov_has_hybrid_name6_digits`** | 0.0231 | 0.0 | 0.0 | 1.0 | **0.4728** | 0.0075 | **63.0x** |
| **`addr_digits_exact_match`** | 0.0343 | 0.0 | 0.0 | 1.0 | **0.5823** | 0.0154 | **37.8x** |
| **`addr_prefix_15_match`** | 0.0271 | 0.0 | 0.0 | 1.0 | **0.4019** | 0.0141 | **28.5x** |
| **`addr_token_jaccard`** | 0.0496 | 0.0 | 0.0 | 1.0 | **0.5506** | 0.0322 | **17.1x** |
| **`prov_has_addr_prefix_10`** | 0.0783 | 0.0 | 0.0 | 1.0 | **0.5400** | 0.0623 | **8.7x** |
| **`addr_prefix_10_match`** | 0.0827 | 0.0 | 0.0 | 1.0 | **0.5445** | 0.0668 | **8.2x** |
| **`prov_has_hybrid_name4_addr6`** | 0.0801 | 0.0 | 0.0 | 1.0 | **0.4659** | 0.0668 | **7.0x** |
| **`addr_digits_jaccard`** | 0.2496 | 0.0 | 0.0 | 1.0 | **0.8291** | 0.2295 | **3.6x** |
| **`prov_has_compact_name`** | 0.1289 | 0.0 | 0.0 | 1.0 | **0.3056** | 0.1228 | **2.5x** |
| **`name_exact_compact_match`** | 0.1289 | 0.0 | 0.0 | 1.0 | **0.3056** | 0.1228 | **2.5x** |
| **`prov_rule_count`** | 1.0656 | 1.0 | 1.0 | 5.0 | **2.3102** | 1.0226 | **2.3x** |
| **`name_token_jaccard`** | 0.2834 | 0.0 | 0.20 | 1.0 | **0.6076** | 0.2722 | **2.2x** |
| **`name_exact_norm_match`** | 0.0705 | 0.0 | 0.0 | 1.0 | **0.1427** | 0.0680 | **2.1x** |
| **`addr_jaro_winkler_compact`** | 0.5540 | 0.0 | 0.56 | 1.0 | **0.8351** | 0.5443 | **1.5x** |
| **`name_jaro_winkler_norm`** | 0.7938 | 0.0 | 0.81 | 1.0 | **0.9056** | 0.7899 | **1.1x** |

---

## 11. Feature Missingness & Imputation

- **Zero NULL Values**: All 36 features across all $1.565\text{M}$ candidate rows contain **$0$ missing values**.
- **Missing Address Representation**: For missing addresses ($3.26\%$ candidate address missing rate), indicator flags `addr_is_cand_missing = 1.0` and `addr_both_present = 0.0` are set, while similarity metrics default safely to $0.0$.

---

## 12. Feature Leakage Audit

A comprehensive leakage audit was conducted across all feature definitions:
1. **Target Independence**: No feature queries `gt_pairs`, `matched_source`, or ground truth tables.
2. **Provenance Integrity**: `matched_rules` and `rule_count` are derived strictly from deterministic blocking keys.
3. **No Target Aggregation Leakage**: Features depend strictly on the pair $(s_1, \text{cand})$ and do not perform global target statistics or out-of-fold label encodings.
4. **Audit Result**: **PASSED (100% Leakage-Free)**.

---

## 13. Runtime Benchmarks & Scalability

| Benchmark Metric | Measured Performance ($20\text{k}$ $S_1$ Sample) |
| :--- | :---: |
| **Candidate Count** | 1,565,253 pairs |
| **Candidate Generation Time** | 65.67 seconds |
| **Feature Extraction Time** | **39.93 seconds** |
| **Total Pipeline Latency** | **105.60 seconds** |
| **Feature Engineering Throughput** | **39,230 pairs / second** |
| **Latency per Million Pairs** | **25.49 seconds / 1M pairs** |
| **Memory RSS** | **5.01 GB** |

---

## 14. Features Retained for Phase 5

All **36 features** are retained:
- **Top 5 Strongest Separators**: `addr_exact_norm_match`, `prov_has_hybrid_name6_digits`, `addr_digits_exact_match`, `addr_prefix_15_match`, `addr_token_jaccard`.
- **Top Composite Anchors**: `prov_rule_count`, `name_jaro_winkler_compact`, `addr_jaro_winkler_compact`, `name_token_jaccard`.

---

## 15. Features Rejected & Justification

1. **Pure Python Row-by-Row Fuzzy Matchers (e.g. FuzzyWuzzy, Jellyfish in Python loops)**:
   - *Reason*: Python row-loop throughput is $\sim 1,500$ pairs/sec ($25\times$ slower). Replaced entirely with DuckDB native C++ vectorized similarity functions ($39,230$ pairs/sec).
2. **Dense TF-IDF Sparse Matrix Cross-Joins**:
   - *Reason*: Memory footprint exceeds 16 GB for 1.5M pairs. Replaced with token Jaccard and containment sets.

---

## 16. Full-Scale 2.2M Entity Projections

- **Projected Candidate Volume**: $2,206,821 \times 76.75 \approx \mathbf{169.4\text{M candidate pairs}}$.
- **Projected Feature Extraction Runtime**:
  $$\frac{169,373,511}{39,230} \approx 4,317 \text{ seconds } (\sim 71.9 \text{ minutes single-pass; } \mathbf{\sim 15\text{–}20\text{ minutes}} \text{ with 8-thread chunking})$$
- **Projected Parquet Storage**: $\sim 4.8\text{–}6.0\text{ GB}$ compressed.
- **Recommended Mode**: Chunked streaming in 100k $S_1$ entity batches.

---

## 17. Candidate-Set Limitations & Bottlenecks

1. **Recall Ceiling**: The candidate generator establishes an empirical recall ceiling of **$75.07\%$**. Downstream ML models cannot predict matches not present in the candidate set.
2. **Address Sparsity**: $3.26\%$ of candidate entities lack address information, forcing the model to rely purely on name and provenance signals for those pairs.

---

## 18. Recommendations for Phase 5 (Model Training & Matching)

1. **Model Family**: Train a **Gradient Boosted Decision Tree (LightGBM / XGBoost / CatBoost)** binary classifier with binary log-loss / ranking objective (`lambdarank` or pairwise logistic).
2. **F0.5 Threshold Optimization**: Since precision is penalized more heavily in F0.5 ($F_{0.5} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$), optimize decision thresholds globally and per-source ($S_2$ vs $S_3$).
3. **Cardinality Constraints**: Apply post-processing integer linear programming or top-$K$ selection ($S_1 \to S_2 \le 5$, $S_1 \to S_3 \le 5$) based on calibrated match probabilities.

---

## 19. Exact Commands to Reproduce Phase 4 Results

```powershell
# 1. Run Feature Pipeline Unit Verification (1,000 Sample)
python code/business_entity_resolution/experiments/test_feature_checkpoint.py

# 2. Run 20k S1 Feature Engineering Benchmark & Distribution Extraction
python code/business_entity_resolution/experiments/run_phase4_benchmark_20k.py

# 3. Run Programmatic Quality Control Audit
python code/business_entity_resolution/experiments/test_feature_qc_checkpoint4.py
```

---

## 20. Exact Files Created / Modified

- [`src/features/feature_schema.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/src/features/feature_schema.py) — 36 feature definitions & metadata.
- [`src/features/feature_pipeline.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/src/features/feature_pipeline.py) — High-throughput DuckDB vectorized feature extraction engine.
- [`src/features/validation_split.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/src/features/validation_split.py) — Deterministic S1-entity-level 80/20 train/val splitter.
- [`src/features/__init__.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/src/features/__init__.py).
- [`experiments/test_feature_checkpoint.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/experiments/test_feature_checkpoint.py) — Checkpoint 2 test runner.
- [`experiments/run_phase4_benchmark_20k.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/experiments/run_phase4_benchmark_20k.py) — Checkpoint 3 benchmark runner.
- [`experiments/test_feature_qc_checkpoint4.py`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/experiments/test_feature_qc_checkpoint4.py) — Checkpoint 4 QC test suite.
- [`experiments/results/feature_statistics_20k.csv`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/experiments/results/feature_statistics_20k.csv) — Empirical feature distribution table.
- [`experiments/results/feature_engineering_20k_results.json`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/code/business_entity_resolution/experiments/results/feature_engineering_20k_results.json) — Full summary metrics.
- [`docs/phase4_feature_engineering_inferences.md`](file:///c:/Users/aishi/OneDrive/Desktop/BeyondBinary/docs/phase4_feature_engineering_inferences.md) — 21-section engineering record.

---

## 21. Known Risks

1. **Uncaptured $24.93\%$ True Matches**: Missing from candidate set due to severe non-prefix lexical divergence.
2. **Missing Address Distortion**: When candidate address is missing, address similarity features are $0.0$, requiring tree models to branch on `addr_is_cand_missing`.
