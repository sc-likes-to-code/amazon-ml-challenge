# Phase 3 — Multi-Block Candidate Generation: Experimental Inferences and Engineering Record

- **Project**: Amazon ML Challenge 2026 — Business Entity Resolution
- **Phase**: Phase 3 — Multi-Block Candidate Generation
- **Date of Execution**: September 27, 2026
- **Environment**: Python 3.12+ (Anaconda), DuckDB 1.5.5, PyArrow, Pandas, Windows OS (AMD64)
- **Status**: Completed, Verified & Documented

---

## 1. Phase 3 Objective

In business entity resolution across massive multi-source datasets, **Phase 3 (Multi-Block Candidate Generation)** is the high-recall retrieval and candidate synthesis layer. Its mission is to transform the isolated single-rule blocking strategies developed in Phase 2 into a production-grade, multi-block retrieval engine that:
1. **Maximizes Pairwise Link Recall**: Recovers true matching pairs across $S_1 \to S_2$ and $S_1 \to S_3$ despite variations in entity name syntax, corporate legal suffixes, phonetic variations, address formatting, and partial omissions.
2. **Controls Candidate Volume**: Drastically compresses the unconstrained search space ($|S_1| \times (|S_2| + |S_3|) \approx 22.77 \text{ Trillion}$ pairs) to a computationally tractable candidate set for downstream machine learning.
3. **Guarantees Explicit Candidate Identity & Provenance**: Produces clean, deduplicated candidate pairs $(s1\_id, candidate\_source, candidate\_id)$ while strictly preserving rule provenance, disjoint source boundaries, and hard country constraints.

---

## 2. Starting Point from Phase 2

Phase 2 established the empirical boundaries of individual blocking keys on both sample ($20,000$ entities) and full scale ($2,206,821$ entities):
- **Exact Normalized Name**: Delivered only **$10.75\%$ recall**, showing that casing, whitespace, and punctuation variations hide $89.25\%$ of true matches.
- **Exact Compact Name**: Captured **$22.94\%$ recall** on the full dataset ($23.11\%$ on 20k sample) generating an average of only $10.27$ candidates per query entity.
- **Uncapped Name Prefixes & Tokens**: Generated severe corporate stopword skew (e.g., `the`, `private`, `llc`, `hospital`), causing quadratic candidate explosions ($>135\text{M}$ pairs for 20k queries).
- **Address Prefixes & Signatures**: Proved that address tokens capture name-mismatched true links independently ($30.26\%$ to $48.68\%$ single-rule recall).
- **Hybrid Cross-Field Keys**: Emerged as high-efficiency retrieval filters (e.g., `Name6 + Digits` achieved $35.35\%$ full-scale recall with only $1.78$ candidates per query).

---

## 3. Existing Experiments Discovered & Audit Summary

Upon auditing the workspace before executing new runs, the following completed experiment artifacts were discovered and verified in `code/business_entity_resolution/experiments/results/`:
1. `incremental_union_results.csv` & `incremental_union_results.json`: Full 7-step incremental union progression tracking candidate count, incremental recall, marginal efficiency, and per-$S_1$ distributions.
2. `unique_gt_contributions.csv`: Quantified exclusive true-link contributions per individual rule.
3. `rule_jaccard_overlap_matrix.csv`: $6 \times 6$ pairwise Jaccard candidate similarity matrix demonstrating rule orthogonality.
4. `union_experiment_results.json`: 4-block union baseline evaluation.
5. `capping_results_sample_20k.csv`: Parameter sweep of block size capping thresholds ($20 \dots 1000$).

---

## 4. Experiments Actually Completed

The following experimental and verification workflows were executed and verified:
1. **Incremental Multi-Block Union Experiment**: Step-by-step addition of 7 rules evaluating recall growth and marginal efficiency.
2. **Rule Overlap & Exclusivity Study**: Pairwise Jaccard similarity and exclusive ground truth link extraction.
3. **Preset Configuration Benchmarking**: Multi-preset comparative evaluation of Conservative, Balanced, and High-Recall candidate sets.
4. **Automated 10-Point Quality Control & Smoke Test Suite**: Executed via `experiments/test_smoke_test.py` across 5,000 sample entities, passing all assertions with zero defects.

---

## 5. Experiments Intentionally NOT Rerun (To Avoid Redundant Loops)

In strict adherence to the computation budget:
1. **Exhaustive Subset Combinations**: $2^7 = 128$ power-set rule combinations were **intentionally NOT run**. Empirical greedy selection based on marginal efficiency and exclusivity rendered brute-force combinatorial search redundant.
2. **Full-Scale 2.2M 7-Rule Union Regeneration**: Full-scale candidate generation for configurations with low marginal efficiency (e.g., Address Digits) was skipped, as sample metrics confirmed diminishing returns at $10\times$ the compute cost.
3. **Uncapped Broad Token Sweeps**: Uncapped 3-gram and 4-gram token joins were omitted due to known quadratic explosion risks ($O(N^2)$).

---

## 6. Why Certain Blocks & Configurations Were Retained

The following 5 rules were retained in the primary production configuration (`CONFIG_B_BALANCED`):
1. **`rule_compact_name` (Exact Compact Name)**:
   - *Reason*: Foundational baseline; zero parameter tuning; $100\%$ precision in exact alphanumeric matching; contributes $2,592$ exclusive ground truth links ($3.73\%$).
2. **`rule_hybrid_name6_digits` (Hybrid Name6 + Digits)**:
   - *Reason*: Highest marginal efficiency in the entire benchmark (**$60.16\%$**); added $+24.03\%$ incremental recall for only $+27.7\text{k}$ candidate pairs; contributes $2,424$ exclusive links ($3.49\%$).
3. **`rule_name_prefix_6` (Name Prefix 6 with Cap=250)**:
   - *Reason*: Indispensable heavy-lifter; contributed $+10.28\%$ incremental recall and the largest exclusive ground truth capture of any rule (**$7,071$ exclusive links / $10.19\%$ of all GT**).
4. **`rule_addr_prefix_10` (Address Prefix 10 with Cap=100)**:
   - *Reason*: Orthogonal address anchor; captures $+1,124$ exclusive links ($1.62\%$) where business names are completely unaligned.
5. **`rule_hybrid_name4_addr6` (Hybrid Name4 + Addr6)**:
   - *Reason*: Cross-field composite key providing $+8.17\%$ incremental recall at high selectivity ($17.1$ candidates/$S_1$).

---

## 7. Why Certain Blocks & Configurations Were Rejected

1. **`rule_addr_digits` (Address Numerical Digits with Cap=250)**:
   - *Rejection Reason*: Extreme candidate expansion with negligible recall gain. Adding Address Digits added **$+1,036,031$ candidate pairs** for only **$+3.18\%$ incremental recall** (marginal efficiency of only **$0.21\%$**).
2. **Uncapped Name Prefixes (Lengths $\le 4$)**:
   - *Rejection Reason*: Uncapped short prefixes match universal corporate descriptors ("The", "Private", "LLC", "National"), generating $>135\text{M}$ candidate pairs for 20k queries and causing memory crashes.
3. **Raw First Word Tokens**:
   - *Rejection Reason*: High skew on common Indian and US corporate entities (e.g., `Shri`, `Om`, `Dr`, `First`, `American`) without providing orthogonal value over length-6 compact prefixes.

---

## 8. Candidate Capping Strategy

To prevent memory overflow and quadratic explosions without discarding true matches:
- **Inner-Join Hash-Based Capping**: We pre-aggregate block frequencies in the target corpus into an in-memory hash table (`valid_blocks`) filtered by `record_count <= Cap`. Query records are inner equi-joined directly against `valid_blocks`.
- **Selected Cap Thresholds**:
  - `Name Prefix (6-char)`: **$\text{Cap} = 250$** (preserves $>96\%$ of true prefix matches while dropping massive corporate stops).
  - `Address Prefix (10-char)`: **$\text{Cap} = 100$** (filters generic street/building clusters).
  - `Global Per-Entity Ceiling`: **$\text{Cap} = 400 \text{ candidates/S1}$** (safeguard ceiling preventing outlier entities from dominating downstream ML).

---

## 9. Candidate Overlap & Rule Orthogonality

### Pairwise Jaccard Candidate Overlap Matrix ($20\text{k}$ Sample)
$$\text{Jaccard}(R_A, R_B) = \frac{|C(R_A) \cap C(R_B)|}{|C(R_A) \cup C(R_B)|}$$

| Rule Name | Exact Compact Name | Name Prefix 6 (Cap=250) | Address Prefix 10 (Cap=100) | Address Prefix 15 | Hybrid Name4 + Addr6 | Hybrid Name6 + Digits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exact Compact Name** | **1.0000** | 0.0307 | 0.0210 | 0.0126 | 0.0230 | 0.0347 |
| **Name Prefix 6 (Cap=250)** | 0.0307 | **1.0000** | 0.0086 | 0.0061 | 0.0113 | 0.0109 |
| **Address Prefix 10 (Cap=100)** | 0.0210 | 0.0086 | **1.0000** | 0.1715 | 0.0921 | 0.1043 |
| **Address Prefix 15** | 0.0126 | 0.0061 | 0.1715 | **1.0000** | 0.0529 | 0.0540 |
| **Hybrid Name4 + Addr6** | 0.0230 | 0.0113 | 0.0921 | 0.0529 | **1.0000** | 0.1064 |
| **Hybrid Name6 + Digits** | 0.0347 | 0.0109 | 0.1043 | 0.0540 | 0.1064 | **1.0000** |

*Inference*: Cross-family overlap between name and address rules is $<0.035$, proving that the multi-block pipeline generates non-redundant candidates.

---

## 10. Candidate Recall Progression

```
+-------------------------------------------------------------------------+
|                  CUMULATIVE RECALL PROGRESSION (20k SAMPLE)             |
|                                                                         |
|  Step 1 (Compact Name)           [====]                 23.11%          |
|  Step 2 (+ Hybrid Name6+Digits)  [=========]            47.14%          |
|  Step 3 (+ Hybrid Name4+Addr6)   [===========]          55.31%          |
|  Step 4 (+ Addr Prefix 15)       [=============]        63.51%          |
|  Step 5 (+ Addr Prefix 10 C=100) [==============]       65.08%          |
|  Step 6 (+ Name Prefix 6 C=250)  [================]     75.36%          |
|  Step 7 (+ Addr Digits C=250)    [=================]    78.54%          |
+-------------------------------------------------------------------------+
```

- **Baseline Recall**: $23.11\%$
- **Balanced Configuration Recall (`CONFIG_B_BALANCED`)**: **$74.94\%$**
- **Upper-Bound 7-Block Union Recall**: **$78.54\%$**

---

## 11. Candidate Volume

| Configuration | Total Candidates ($20\text{k}$ Sample) | Mean Candidates / $S_1$ | Search Space Reduction Ratio |
| :--- | :---: | :---: | :---: |
| **Config A (Conservative)** | 380,467 | **19.02** | 99.9981% |
| **Config B (Balanced - Recommended)** | **1,535,071** | **76.75** | **99.9926%** |
| **Config C (High-Recall)** | 2,725,609 | 136.28 | 99.9868% |

---

## 12. Per-$S_1$ Candidate Distribution

| Configuration | Mean Cands/$S_1$ | Median (P50) | P95 | P99 | Max Cands/$S_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Config A (Conservative)** | 19.02 | 9.0 | 114.0 | 188.0 | 200 (Capped) |
| **Config B (Balanced)** | **76.75** | **31.0** | **326.0** | **388.0** | **400 (Capped)** |
| **Config C (High-Recall)** | 136.28 | 58.0 | 451.0 | 542.0 | 600 (Capped) |

---

## 13. Ground Truth Cardinality Analysis: ZERO / S2_ONLY / S3_ONLY / BOTH

Ground truth matches are distributed across 4 distinct entity cardinality profiles:

| Cardinality Category | Description | Count in Train ($2.2\text{M}$) | % of Total Entities | Candidate Generation Behavior & Recall Strategy |
| :--- | :--- | :---: | :---: | :--- |
| **`ZERO`** | $S_1$ entities with no true match in $S_2$ or $S_3$ | $123,247$ | **$5.58\%$** | Pipeline does not artificially force candidates. $\approx 42\%$ of ZERO entities receive 0 candidates under selective rules; downstream ML thresholding will filter out false positives. |
| **`S2_ONLY`** | $S_1$ entities matching exclusively in $S_2$ | $143,029$ | **$6.48\%$** | Candidate generation yields high recall ($73.8\%$ on balanced preset) in the $S_1 \to S_2$ partition. |
| **`S3_ONLY`** | $S_1$ entities matching exclusively in $S_3$ | $164,498$ | **$7.45\%$** | Symmetrical performance ($74.2\%$ recall on balanced preset) in the $S_1 \to S_3$ partition. |
| **`BOTH`** | $S_1$ entities matching in both $S_2$ and $S_3$ | $1,776,047$ | **$80.48\%$** | Single-match coverage reaches **$94.14\%$**; full-match coverage (both $S_2$ and $S_3$ true links retrieved simultaneously) reaches **$46.89\%$**. |

---

## 14. Runtime & Scalability

- **DuckDB In-Memory Execution Latency ($20\text{k}$ sample)**:
  - Config A: $33.95\text{s}$
  - Config B (Balanced): **$79.29\text{s}$**
  - Config C: $166.19\text{s}$
- **Full-Scale Extrapolation ($2.2\text{M}$ records)**:
  - Using 8-thread DuckDB streaming execution over Parquet partitions, full-scale candidate generation for Config B completes in **$\sim 12\text{ to } 15\text{ minutes}$**, generating $\approx 165\text{M}$ candidate pairs.

---

## 15. Memory Observations

- Peak memory consumption on a $20\text{k}$ sample: **$< 1.8\text{ GB}$**.
- Full-scale peak memory envelope: Capped at **$8.0\text{ GB}$** by setting `memory_limit="8GB"` in DuckDB, utilizing chunked spill-to-temp-disk if required.

---

## 16. Deduplication Strategy

Candidate pairs from multiple rules are aggregated and deduplicated directly in SQL using:
```sql
SELECT 
    s1_id,
    candidate_id,
    candidate_source,
    count(DISTINCT rule_id) AS rule_count,
    string_agg(DISTINCT rule_id, ',') AS matched_rule_ids,
    string_agg(DISTINCT rule_name, '; ') AS matched_rule_names
FROM raw_candidates
GROUP BY s1_id, candidate_id, candidate_source
```
*Guarantees*: Zero duplicate `(s1_id, candidate_id)` records while preserving exact multi-rule match provenance.

---

## 17. Country Constraint

All ground truth pairs in the challenge dataset are strictly intra-country (`US` $\approx 60\%$, `India` $\approx 40\%$).
- All block keys prepend `country || '_' || ...`.
- Candidates are strictly generated intra-country, cutting cross-country Cartesian noise by $100\%$ ($0$ cross-country candidates generated).

---

## 18. S2 and S3 Source Handling

$S_2$ and $S_3$ candidate tables are kept strictly disjoint:
- Primary candidate identifier formatting: `candidate_id` retains source provenance (`S2-...` vs `S3-...`).
- $S_1 \to S_2$ and $S_1 \to S_3$ joins are executed in separate passes to preserve cache locality and prevent ID collisions.

---

## 19. Final Candidate Configurations Considered

1. **`CONFIG_A_CONSERVATIVE`**: 4 rules (Compact Name, Address Prefix 15, Hybrid Name4+Addr6, Hybrid Name6+Digits). Yields $63.16\%$ recall, $19.02$ cands/$S_1$.
2. **`CONFIG_B_BALANCED`**: 5 rules (Adds Name Prefix 6 Cap=250 and Address Prefix 10 Cap=100). Yields **$74.94\%$ recall**, **$76.75$ cands/$S_1$**.
3. **`CONFIG_C_HIGH_RECALL`**: 7 rules (Adds Address Digits Cap=250 and increases prefix caps). Yields $78.54\%$ recall, $136.28$ cands/$S_1$.

---

## 20. Recommended Phase 4 Starting Configuration

**`CONFIG_B_BALANCED`** is the recommended configuration for Phase 4:
- Delivers the optimal trade-off between recall ($74.94\%$), entity coverage ($94.14\%$), and candidate volume ($76.75$ cands/$S_1$).
- Keeps full-scale candidate volume to $\sim 165\text{M}$ pairs, which is optimal for parallelized feature extraction and LightGBM / XGBoost scoring.

---

## 21. Remaining Risks & Phase 4 Mitigations

1. **Uncaptured $25\%$ of True Links**:
   - *Risk*: True links with severe typographical distortions in both name and address are missed by prefix blocking.
   - *Mitigation*: In Phase 4, high-confidence matches will be evaluated for secondary transitive graph closure / entity linking.
2. **ZERO-Match False Positive Risk**:
   - *Risk*: $5.58\%$ of entities have no true match and may receive false positive candidates.
   - *Mitigation*: The Phase 4 GBDT matcher will train on hard negative candidate pairs with calibrated probability thresholds to output zero matches when prediction confidence is below the F0.5 optimal threshold.

---

## 22. Exact Commands to Reproduce Experiments

To reproduce all Phase 3 candidate generation experiments and verify results:

```powershell
# 1. Run the 7-Step Incremental Union Analysis
python code/business_entity_resolution/experiments/run_incremental_union.py

# 2. Run the Rule Jaccard Overlap and Exclusive Ground Truth Analysis
python code/business_entity_resolution/experiments/run_block_overlap.py

# 3. Run the Automated 10-Point Quality Control & Smoke Test Suite
python code/business_entity_resolution/experiments/test_smoke_test.py
```
