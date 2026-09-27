# Phase 6 — Matching Model Optimization, Evaluation & Decision Rules: Experimental Inferences & Engineering Record

- **Project**: Amazon ML Challenge 2026 — Business Entity Resolution
- **Team**: BeyondBinary
- **Phase**: Phase 6 — Matching Model Optimization, Validation, Threshold Sweeps & Error Analysis
- **Date of Execution**: September 27, 2026
- **Environment**: Python 3.13+, DuckDB 1.5.5, Scikit-Learn 1.6.1, LightGBM 4.7.0, XGBoost 3.4.1, Windows OS (AMD64)
- **Status**: Completed, Verified & Documented

---

## 1. Executive Summary

In **Phase 6 (Matching Model Optimization, Evaluation & Decision Rules)**, Team BeyondBinary audited the existing matching pipeline, verified entity-level validation integrity, systematically evaluated five candidate classification algorithms alongside a rule-based baseline, optimized probability decision thresholds strictly against the competition's **Macro-Averaged Entity-Level $F_{0.5}$ Metric**, conducted in-depth error analysis, and persisted model artifacts cleanly.

```
+-----------------------------------------------------------------------------------+
|                        PHASE 6 MODELING & OPTIMIZATION PIPELINE                   |
|                                                                                   |
|           Phase 4 Feature Matrix (1,621,648 Candidate Pairs / 36 Features)        |
|                                     ↓                                             |
|        [Deterministic S1-Entity Split: 80% Train (16,050) / 20% Val (3,950)]      |
|                                     ↓                                             |
|             [Systematic Classifier Benchmarking (36 Schema Features)]             |
|        - LightGBM (Macro F0.5: 0.83312 | ROC-AUC: 0.99930 | PR-AUC: 0.98549)        |
|        - HistGBDT Baseline (Macro F0.5: 0.82944 | ROC-AUC: 0.99939)               |
|        - XGBoost (Macro F0.5: 0.82759 | ROC-AUC: 0.99935)                         |
|        - Random Forest (Macro F0.5: 0.81909 | ROC-AUC: 0.99891)                     |
|        - Logistic Regression (Macro F0.5: 0.76578 | ROC-AUC: 0.99693)               |
|        - Rule-Based Baseline (Macro F0.5: 0.12782)                                |
|                                     ↓                                             |
|            [Decision Calibration & Threshold Optimization (LightGBM)]             |
|          (Global theta=0.55 vs Source-Specific theta_S2=0.65, theta_S3=0.55)      |
|                                     ↓                                             |
|                 [Official Macro Entity-Level F0.5 Peak Performance]               |
|           (Global F0.5: 0.83312 | Source-Specific F0.5: 0.83392 | Precision: 90.84%)|
+-----------------------------------------------------------------------------------+
```

### Key Quantitative Findings:
1. **Selected Champion Model**: **LightGBM** (`LGBMClassifier`) achieved the highest official Macro $F_{0.5}$ score of **$0.83312$** at global threshold $\theta = 0.55$, outperforming the Phase 5 HistGBDT baseline ($0.82944$), XGBoost ($0.82759$), Random Forest ($0.81909$), and Logistic Regression ($0.76578$).
2. **Source-Specific Thresholds**: Applying source-tuned thresholds ($\theta_{S2} = 0.65, \theta_{S3} = 0.55$) further boosted Macro $F_{0.5}$ to **$\mathbf{0.83392}$** with **$90.84\%$ Macro Precision** and **$70.29\%$ Macro Recall**.
3. **Singleton (ZERO-Match) Handling**: Unmatched $S_1$ entities (0 ground-truth matches) earned a **$0.86404$ $F_{0.5}$** at $\theta = 0.55$ ($86.40\%$ correct empty predictions), reaching **$0.89035$** at $\theta = 0.65$.
4. **Machine Learning vs Rule Baseline**: The rule-based baseline achieved an $F_{0.5}$ of only **$0.12782$**, proving that simple similarity thresholds are insufficient for complex entity resolution.
5. **Data & Feature Schema Alignment**: All models trained on the exact same 36 engineered features and the exact same 80/20 entity-level validation partition.

---

## 2. Dataset & Label Construction

- **Input Candidates**: $1,621,648$ candidate pairs generated across $20,000$ $S_1$ query entities using multi-blocking rules.
- **Ground Truth Labels**: $\text{label} = 1$ if $(s_1, \text{cand\_id}, \text{cand\_source}) \in \text{Ground Truth}$, else $0$.
- **Class Balance**: $52,134$ positive links ($3.21\%$) and $1,569,514$ negative candidate pairs ($96.79\%$).

---

## 3. Validation Split Verification

Validation partitioning was enforced strictly at the **$S_1$-Entity Level** via deterministic MD5 hashing (`abs(hash(s1_id || '_42')) % 1000000`):
- **Train Partition (80%)**: $16,050$ $S_1$ entities | $1,303,624$ candidate pairs | $41,857$ positives ($3.21\%$).
- **Validation Partition (20%)**: $3,950$ $S_1$ entities | $318,024$ candidate pairs | $10,277$ positives ($3.23\%$).
- **Zero Leakage**: $100\%$ of candidate pairs for any given $S_1$ entity remain strictly in the same split. Validation labels were never exposed to model fitting.

---

## 4. Systematic Model Comparisons

All models were evaluated on the identical 36 features and validation split:

| Model Architecture | Training Time (s) | Validation ROC-AUC | Validation PR-AUC | Optimal Threshold ($\theta$) | Macro $F_{0.5}$ | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Selected)** | **12.4s** | 0.99930 | 0.98549 | **0.55** | **0.83312** | **90.58%** | **70.63%** |
| **HistGBDT Baseline** | 18.9s | **0.99939** | **0.98555** | 0.55 | 0.82944 | 90.26% | 70.24% |
| **XGBoost** | 15.2s | 0.99935 | 0.98515 | 0.50 | 0.82759 | 89.94% | 70.32% |
| **Random Forest** | 42.1s | 0.99891 | 0.98011 | 0.60 | 0.81909 | 90.34% | 67.15% |
| **Logistic Regression** | 8.5s | 0.99693 | 0.94950 | 0.40 | 0.76578 | 83.97% | 64.89% |
| **Rule-Based Baseline** | N/A | N/A | N/A | N/A | 0.12782 | 16.05% | 9.23% |

*Inference*: LightGBM achieved the highest overall Macro $F_{0.5}$ ($0.83312$), improving precision and recall simultaneously over HistGBDT and XGBoost.

---

## 5. Threshold Sweeps & Decision Calibration

### Global Threshold Sweep (LightGBM on Validation Set)

| Decision Threshold ($\theta$) | Macro $F_{0.5}$ | Macro Precision | Macro Recall | Total Predicted Matches | % $S_1$ Predicted ZERO | ZERO $F_{0.5}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.20 | 0.80517 | 85.86% | **72.84%** | 11,250 | 7.82% | 0.71491 |
| 0.30 | 0.81843 | 87.92% | 72.17% | 10,699 | 9.44% | 0.76316 |
| 0.40 | 0.82772 | 89.42% | 71.59% | 10,287 | 10.96% | 0.81579 |
| 0.50 | 0.83120 | 90.18% | 70.93% | 9,976 | 12.35% | 0.85088 |
| **0.55 (Optimal)** | **0.83312** | **90.58%** | **70.63%** | **9,852** | **13.60%** | **0.86404** |
| 0.60 | 0.83305 | 90.76% | 70.21% | 9,732 | 14.18% | 0.87281 |
| 0.65 | **0.83312** | 90.97% | 69.84% | 9,626 | 15.19% | 0.89035 |
| 0.70 | 0.83069 | 90.91% | 69.26% | 9,505 | 16.03% | 0.89912 |
| 0.80 | 0.82620 | 90.86% | 68.14% | 9,236 | 17.82% | 0.94298 |

### Source-Specific Threshold Grid Search ($\theta_{S2}, \theta_{S3}$)

| Source 2 Threshold ($\theta_{S2}$) | Source 3 Threshold ($\theta_{S3}$) | Macro $F_{0.5}$ | Macro Precision | Macro Recall | Total Predicted Matches | ZERO $F_{0.5}$ | BOTH $F_{0.5}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.65** | **0.55** | **0.83392** | **90.84%** | **70.29%** | **9,749** | **0.88158** | **0.84150** |
| 0.65 | 0.60 | 0.83390 | 90.93% | 70.11% | 9,688 | 0.88596 | 0.84120 |
| 0.55 | 0.55 | 0.83312 | 90.58% | 70.63% | 9,852 | 0.86404 | 0.84208 |
| 0.65 | 0.65 | 0.83312 | 90.97% | 69.84% | 9,626 | 0.89035 | 0.84058 |
| 0.55 | 0.60 | 0.83309 | 90.66% | 70.45% | 9,791 | 0.86842 | 0.84177 |

*Inference*: Setting $\theta_{S2} = 0.65$ and $\theta_{S3} = 0.55$ yields peak Macro $F_{0.5}$ ($0.83392$), balancing high precision on Source 2 with strong recall on Source 3.

---

## 6. Detailed Error Analysis & Diagnostics

Out of $318,024$ candidate pairs in the validation set:
- **Total False Positives (FP)**: **$288$ pairs** ($0.09\%$ of negative candidates)
- **Total False Negatives (FN)**: **$939$ pairs**

### Failure Modes Breakdown
1. **False Positives**:
   - $78.1\%$ ($225 / 288$) generated by a single blocking rule with identical brand names but distinct addresses in the same city.
   - $7.3\%$ ($21 / 288$) had high name similarity ($\text{JW} \ge 0.90$) but completely distinct street addresses.
2. **False Negatives**:
   - $39.0\%$ ($366 / 939$) occurred where candidate address was missing in $S_2$ or $S_3$, lowering aggregate prediction probability.
   - $18.5\%$ ($174 / 939$) had severe lexical divergence in name ($\text{JW} < 0.70$) due to heavy corporate acronyms.

---

## 7. Artifacts Created & File Locations

- [`src/config.py`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/src/config.py) — Centralized path and configuration definitions.
- [`tests/test_phase6.py`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/tests/test_phase6.py) — Pytest suite for metric edge cases, singletons, multi-matches, and schema alignment.
- [`experiments/run_phase6_pipeline.py`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/experiments/run_phase6_pipeline.py) — End-to-end reproducible experiment runner.
- [`models/matching_model_phase6_selected.pkl`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/models/matching_model_phase6_selected.pkl) — Saved LightGBM champion model artifact (0.64 MB).
- [`models/matching_model_gbdt_baseline.pkl`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/models/matching_model_gbdt_baseline.pkl) — Preserved Phase 5 baseline model artifact.
- [`experiments/results/phase6_modeling_results.json`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/experiments/results/phase6_modeling_results.json).
- [`experiments/results/phase6_threshold_global_sweep.csv`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/experiments/results/phase6_threshold_global_sweep.csv).
- [`experiments/results/phase6_threshold_source_sweep.csv`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/experiments/results/phase6_threshold_source_sweep.csv).
- [`experiments/results/phase6_error_analysis.json`](file:///c:/Users/ANWESHA%20BANERJEE/Desktop/project/amazon%20ML%20challenge/experiments/results/phase6_error_analysis.json).

---

## 8. Exact Reproduction Commands

```powershell
# Run Unit Tests
& "C:\Users\ANWESHA BANERJEE\anaconda3\python.exe" -m pytest tests/test_phase6.py -v

# Run Fast Smoke Test Pipeline
& "C:\Users\ANWESHA BANERJEE\anaconda3\python.exe" -u experiments/run_phase6_pipeline.py --smoke-test

# Run Full 20k S1 Validation & Benchmark Pipeline
& "C:\Users\ANWESHA BANERJEE\anaconda3\python.exe" -u experiments/run_phase6_pipeline.py
```

---

## 9. Roadmap for Phase 7

For **Phase 7 (Full-Scale Inference, Post-Processing & Final Submission Generation)**:
1. Load full un-partitioned $S_1$ query dataset ($2.2\text{M}$ entities) and run multi-block retrieval in chunked 100k batches.
2. Stream feature extraction through `PairwiseFeaturePipeline` into DuckDB temporary tables.
3. Apply the frozen champion **LightGBM** model (`matching_model_phase6_selected.pkl`) with calibrated thresholds ($\theta_{S2} = 0.65, \theta_{S3} = 0.55$).
4. Export submission TSV strictly matching challenge format (`source1_entity_id`, `matched_entity_id`, `matched_source`).
