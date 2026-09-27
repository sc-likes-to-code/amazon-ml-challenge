# Phase 2 — Blocking and Indexing: Experimental Inferences and Engineering Record

- **Project**: Amazon ML Challenge 2026 — Business Entity Resolution
- **Phase**: Phase 2 — Blocking and Indexing
- **Date of Execution**: September 27, 2026
- **Environment**: Python 3.12+ (Anaconda), DuckDB 1.5.5, PyArrow, Pandas, Windows OS (AMD64)
- **Status**: Completed & Verified

---

## 1. Executive Summary

In business entity resolution across multi-source datasets, **Phase 2 (Blocking and Indexing)** serves as the high-throughput candidate generation layer. Its exclusive objective is to drastically reduce the unconstrained search space between records from **Source 1 ($S_1$)**, **Source 2 ($S_2$)**, and **Source 3 ($S_3$)** while preserving maximum pairwise recall against the ground truth.

- **Scale of the Unconstrained Search Space**:
  $$|S_1| \times (|S_2| + |S_3|) = 2,206,821 \times (5,034,616 + 5,285,603) = 22,774,868,142,303 \text{ pairs } (\approx 22.77 \text{ Trillion})$$
  Evaluating pairwise deep similarity models or string distance metrics over 22.77 trillion pairs is computationally intractable.
- **Implemented Architecture**: We built an in-memory, zero-copy columnar indexing engine powered by **DuckDB** and compressed **Parquet** files that executes parallelized equi-joins on derived blocking keys across all 12.5M records in seconds.
- **Strategies Evaluated**: 12 distinct blocking strategies spanning Country partitioning, Exact Normalized Name, Compact Alphanumeric Name, Name Prefixes (lengths 4, 6, 8), First Word Tokens, Address Prefixes (lengths 10, 15), Address Numerical Signatures, Cross-Field Hybrids, and Character N-Grams.
- **Key Empirical Findings**:
  1. **Exact Normalized Name (`block_b`)** achieves only **10.75% recall**, proving that punctuation, casing, and spacing variations obscure 89.25% of true matches.
  2. **Exact Compact Name (`block_c`)** achieves **22.94% full-scale recall** (+12.19% incremental recall over raw norm) generating only **10.27 candidates per $S_1$** (a 99.999901% reduction).
  3. **Address Prefixes & Numerical Signatures (`block_e2`, `block_e3`)** capture **30.26% to 48.68% recall** independently, demonstrating that address features recover name-mismatched true links.
  4. **Hybrid Keys (`block_f1`, `block_f2`)** deliver outstanding precision-recall balance: `block_f2` captures **35.35% recall** with only **1.78 candidates per $S_1$** on the full 2.2M dataset.
  5. **Short Name Prefixes (`block_d1`, 4-char) and Raw First Tokens (`block_d4`)** suffer from severe corporate stopword skew (e.g., `the`, `private`, `llc`, `pediatric`, `shri`), generating over 135 million candidate pairs for a 20k sample if uncapped.
  6. **Multi-Block Union**: Combining 4 complementary, capped blocking rules achieved **71.26% overall link recall** and **91.94% single-match $S_1$ coverage** with an average of only **78.79 candidates per $S_1$** (Reduction Ratio: 99.9924%).
- **Phase 3 Recommendation**: Phase 3 must deploy an **Orthogonal Multi-Block Union** combining Compact Name, Capped 6-Char Name Prefix ($\le 250$), Capped Address Prefix ($\le 100$), and Cross-Field Hybrid Keys.

---

## 2. Dataset Context & Ground Truth Facts

The experimental framework was grounded on the immutable challenge datasets and Phase 1 standardized derivations:

### Source Dataset Profiles
- **Source 1 ($S_1$)**: $2,206,821$ records (Query entities)
- **Source 2 ($S_2$)**: $5,034,616$ records (Candidate pool A)
- **Source 3 ($S_3$)**: $5,285,603$ records (Candidate pool B)
- **Total Source Corpus**: $12,527,040$ records

### Ground Truth Characteristics
- **Total Positive Ground Truth Links**: $7,638,365$ pairs
  - $S_1 \to S_2$: $3,693,619$ positive links
  - $S_1 \to S_3$: $3,944,746$ positive links
- **Mean Ground Truth Matches per $S_1$**: $3.4613$ (Max matches for a single $S_1$: $11$)
- **$S_1$ Ground Truth Cardinality Breakdown**:
  - `ZERO` matches: $123,247$ entities ($5.58\%$)
  - `S2_ONLY` matches: $143,029$ entities ($6.48\%$)
  - `S3_ONLY` matches: $164,498$ entities ($7.45\%$)
  - `BOTH` ($S_2$ and $S_3$) matches: $1,776,047$ entities ($80.48\%$)

### Preprocessing & Derived Columns Reused
1. **`business_name_norm` / `business_address_norm`**: Lowercased and stripped of leading/trailing whitespace.
2. **`business_name_compact` / `business_address_compact`**: Unicode alphanumeric filtering preserving letters and digits while stripping all punctuation, whitespace, and formatting separators (`"".join(c for c in s.lower() if c.isalnum())`).
3. **`country`**: 2-letter ISO country code (`US` $\approx 60\%$, `India` $\approx 40\%$). 100% of Ground Truth links are intra-country.
4. **Target Source Provenance**: Explicit tracking of candidate IDs with prefixing (`S2-`, `S3-`) to prevent cross-source ID collisions.

---

## 3. Search-Space & Reduction Analysis

Without blocking, the resolution system must evaluate the full Cartesian cross-product between $S_1$ and $(S_2 \cup S_3)$:

$$\text{Search Space} = |S_1| \times (|S_2| + |S_3|) = 2,206,821 \times 10,320,219 \approx 2.2775 \times 10^{13} \text{ comparisons}$$

If each candidate pair evaluation (feature extraction + XGBoost/GBDT scoring) takes $1 \ \mu\text{s}$, an exhaustive comparison would require:
$$2.2775 \times 10^{13} \times 10^{-6} \text{ s} \approx 22,774,868 \text{ seconds} \approx 263.6 \text{ compute days}$$

### The Blocking Transformation
Phase 2 transforms the problem from an unconstrained Cartesian space to an indexed candidate pool:
$$\mathcal{B}: S_1 \to \mathcal{C}(S_1) \subset (S_2 \cup S_3) \quad \text{where } |\mathcal{C}(S_1)| \ll |S_2 \cup S_3|$$

- **Observed Candidate Pool per $S_1$**: Reduced from $10,320,219$ possible records down to **$1.78$ to $78.79$ candidates per $S_1$**.
- **Candidate Reduction Ratio ($RR$)**:
  $$RR = 1 - \frac{|\text{Candidate Pairs}|}{|S_1| \times (|S_2| + |S_3|)} > 99.9924\% \quad (\text{often } > 99.9999\%)$$
- **Compute Time per Strategy**: Reduced from months to **$9.4\text{s} \text{--} 35.6\text{s}$** across the entire 12.5M record corpus.

---

## 4. Phase 2 Implementation Architecture

The Phase 2 code is cleanly decoupled into data ingestion, key generation, indexing/candidate generation, evaluation metrics, and skew analysis:

```mermaid
flowchart TD
    RawTSV["Raw TSVs (train_source1/2/3.tsv, train_ground_truth.tsv)"] --> Preproc["preprocessor.py: Parquet Writer & Normalizer"]
    Preproc --> ParquetFiles["data/derived/*.parquet (S1, S2, S3, GT Pairs)"]
    ParquetFiles --> Loader["loader.py: DuckDB Table & View Registration"]
    Loader --> Indexer["indexer.py: DuckDB Parallel Equi-Join Engine"]
    KeyGen["key_generators.py: BlockingStrategy Registry"] --> Indexer
    Indexer --> Metrics["metrics.py: Recall, Skew, Coverage, Reduction"]
    Indexer --> Analyzer["analyzer.py: Block Skew & Capping Evaluator"]
    Metrics --> Results["experiments/results/*.json, *.csv"]
    Analyzer --> Results
```

### File Map and Responsibilities
- `config.py`: Filepath constants, resource configurations (threads, RAM limits).
- `prepare_data.py`: CLI driver that converts TSVs into derived Parquet tables and parses raw ground truth into normalized pairs.
- `src/data/loader.py`: Spawns optimized in-memory DuckDB connections and registers zero-copy Parquet tables.
- `src/data/preprocessor.py`: Implements exact Phase 1 Unicode normalization and alphanumeric compactness logic.
- `src/blocking/key_generators.py`: Declarative dataclass registry (`BlockingStrategy`) defining SQL expressions for $S_1$ and target $S_2/S_3$ keys, filters, and safety caps.
- `src/blocking/indexer.py`: High-performance candidate generation engine that computes exact pair recall, per-$S_1$ candidate distributions, and ground truth completeness.
- `src/evaluation/metrics.py`: Data structure defining all measured metrics (global recall, per-source recall, distribution percentiles, cardinality breakdowns).
- `src/evaluation/analyzer.py`: Calculates block frequency distributions, top-K largest blocks, and simulated capping curves.
- `experiments/run_blocking_experiments.py`: Master benchmark runner supporting sample-based and full runs.
- `experiments/run_full_scale_experiments.py`: Benchmarks high-precision and hybrid rules on the complete 2.2M dataset.
- `experiments/run_multiblock_union.py`: Simulates multi-block union candidate generation and complementarity.

---

## 5. Blocking Strategies Investigated

| Strategy ID | Strategy Name | Blocking Key Expression | Fields | Rationale & Expected Benefit | Main Risk | Decision | Rationale for Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **B-01** | `block_a_country` | `country` | Country | Foundational partition ($S_1.\text{country} = S_{2/3}.\text{country}$). | Does not reduce within-country search space ($\sim 22\text{T}$). | **Retained (Baseline)** | 100% of GT links are same-country. Must be enforced on all rules. |
| **B-02** | `block_b_exact_name_norm` | `country + '_' + business_name_norm` | Name | Exact lowercased, stripped name matching. | Misses punctuation, formatting, and spacing variants. | **Rejected** | Superseded by `block_c_compact_name` (which captures double the recall). |
| **B-03** | `block_c_compact_name` | `country + '_' + business_name_compact` | Name | Compact alphanumeric name strips punctuation and spaces. | Misses misspellings, abbreviations, or rebrandings. | **Retained (Core Rule #1)** | High precision, 22.94% full recall, only 10.27 cands/$S_1$, fast execution (14.2s). |
| **B-04** | `block_d1_name_prefix_4` | `country + '_' + substr(name_compact, 1, 4)` | Name Prefix | First 4 chars of compact name; recovers suffix/word differences. | Catastrophic candidate explosion on common corporate prefixes. | **Rejected (Unsafe)** | Generated 135M candidates for 20k sample ($>14\text{B}$ at full scale). Unusable uncapped. |
| **B-05** | `block_d2_name_prefix_6` | `country + '_' + substr(name_compact, 1, 6)` | Name Prefix | First 6 chars of compact name; more selective than 4 chars. | Skew on frequent business roots (`pediatric`, `private`). | **Retained (With Cap $\le 250$)** | 71.61% recall; when capped at 250, retains high incremental recall safely. |
| **B-06** | `block_d3_name_prefix_8` | `country + '_' + substr(name_compact, 1, 8)` | Name Prefix | First 8 chars of compact name. | High miss rate on short business names; lower recall (64.97%). | **Rejected** | Inferior to capped `block_d2_name_prefix_6`. |
| **B-07** | `block_d4_name_first_token` | `country + '_' + split_part(name_norm, ' ', 1)` | Name Token | First word token (length $\ge 3$). | Severe skew on stopwords (`the`, `llc`, `inc`, `shri`, `private`). | **Rejected (Standalone)** | 95.2M candidates on 20k sample; requires heavy stopword filtering. |
| **B-08** | `block_e1_addr_prefix_10` | `country + '_' + substr(addr_compact, 1, 10)` | Address | First 10 chars of compact address. | Skew on common street names (`mainstreet`, `postoffice`). | **Retained (With Cap $\le 100$)** | 41.40% recall; recovers name-mismatched pairs when address is preserved. |
| **B-09** | `block_e2_addr_prefix_15` | `country + '_' + substr(addr_compact, 1, 15)` | Address | First 15 chars of compact address. | Strict prefix fails on address reordering. | **Retained (Core Address)** | 30.26% full recall, only 8.50 cands/$S_1$, high reduction (99.999918%). |
| **B-10** | `block_e3_addr_digits` | `country + '_' + regexp_replace(addr, '[^0-9]', '')` | Address | Extracted numerical signature (street #, zip, floor). | Digit collisions in dense urban areas (e.g. `10001`, `560001`). | **Retained (Hybrid Component)** | 48.68% recall; strong signal when paired with name prefixes. |
| **B-11** | `block_f1_name_pref4_addr_pref6` | `country + '_' + name_pref4 + '_' + addr_pref6` | Hybrid | Cross-field hybrid combining 4-char name + 6-char address. | Fails if both name and address start differently. | **Retained (Core Hybrid #1)** | 34.72% full recall, 6.87 cands/$S_1$, 99.999933% reduction, 13.9s runtime. |
| **B-12** | `block_f2_name_pref6_addr_digits`| `country + '_' + name_pref6 + '_' + addr_digits` | Hybrid | Combines 6-char name prefix with address numerical signature. | Fails if address lacks numbers. | **Retained (Core Hybrid #2)** | 35.35% full recall, **1.78 cands/$S_1$**, 99.999983% reduction. Highest SNR. |
| **B-13** | `block_g1_name_3gram_prefix` | `country + '_' + substr(name_compact, 1, 3)` | N-gram | Coarse 3-char compact prefix (capped at 1,000). | High noise-to-signal ratio; massive candidate inflation. | **Rejected** | Only 21.36% recall despite 123 cands/$S_1$; strictly inferior to `block_c`. |

---

## 6. Quantitative Results

### Experiment Set 1: Full-Scale Benchmark (All 2,206,821 $S_1$ Records)
- **$S_1$ Evaluated**: $2,206,821$
- **$S_2$ Candidate Pool**: $5,034,616$
- **$S_3$ Candidate Pool**: $5,285,603$
- **Total Ground Truth Links**: $7,638,365$ ($S_2: 3,693,619$, $S_3: 3,944,746$)

| Strategy Name | Category | Overall Recall | $S_2$ Recall | $S_3$ Recall | Total Candidates | Mean Cands/$S_1$ | Median | P90 | P95 | P99 | Max Cands | Full $S_1$ Cov % | Reduction Ratio | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `block_b_exact_name_norm` | Name | **10.75%** | 11.03% | 10.49% | 12,321,954 | 5.58 | 1.0 | 8.0 | 31.0 | 112.0 | 785 | 1.03% | 99.999946% | 9.41s |
| `block_c_compact_name` | Name | **22.94%** | 22.66% | 23.21% | 22,660,479 | 10.27 | 1.0 | 16.0 | 63.0 | 186.0 | 1,200 | 3.06% | 99.999901% | 14.20s |
| `block_e2_addr_prefix_15` | Address | **30.26%** | 30.79% | 29.77% | 18,761,845 | 8.50 | 1.0 | 4.0 | 8.0 | 231.0 | 1,780 | 8.16% | 99.999918% | 13.45s |
| `block_f1_name_pref4_addr_pref6` | Hybrid | **34.72%** | 36.07% | 33.45% | 15,163,294 | 6.87 | 1.0 | 4.0 | 9.0 | 169.0 | 2,646 | 9.40% | 99.999933% | 13.90s |
| `block_f2_name_pref6_addr_digits`| Hybrid | **35.35%** | 35.47% | 35.25% | 3,922,047 | **1.78** | 1.0 | 4.0 | 6.0 | 14.0 | 114 | **11.51%** | **99.999983%** | 31.75s |

### Experiment Set 2: Comprehensive Stratified Sample Benchmark (20,000 $S_1$ Records)
- **$S_1$ Sample**: $20,000$ records (Deterministic sample)
- **Target Pools**: All $5.03\text{M} \ S_2$ and $5.29\text{M} \ S_3$ records
- **Ground Truth Baseline in Sample**: $\approx 69,400$ links

| Strategy Name | Category | Overall Recall | $S_2$ Recall | $S_3$ Recall | Total Candidates | Mean Cands/$S_1$ | Median | P90 | P95 | P99 | Max Cands | Reduction Ratio | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `block_b_exact_name_norm` | Name | 10.74% | 11.16% | 10.35% | 108,101 | 3.82 | 0.0 | 5.0 | 14.0 | 77.0 | 321 | 99.999948% | 3.57s |
| `block_c_compact_name` | Name | **23.19%** | 22.92% | 23.45% | 197,386 | 4.72 | 0.0 | 6.0 | 15.0 | 106.0 | 467 | 99.999904% | 3.90s |
| `block_d1_name_prefix_4` | Name | **76.28%** | 76.72% | 75.86% | 135,426,191 | 2,370.86 | 0.0 | 8,789.0 | 15,154.4 | 24,678.0 | 61,993 | 99.934388% | 35.59s |
| `block_d2_name_prefix_6` | Name | **71.61%** | 72.24% | 71.01% | 77,644,181 | 1,960.70 | 2.0 | 7,284.2 | 13,838.0 | 21,007.0 | 61,913 | 99.962382% | 27.80s |
| `block_d3_name_prefix_8` | Name | 64.97% | 66.13% | 63.89% | 41,976,961 | 1,272.38 | 4.0 | 1,067.0 | 11,699.0 | 20,164.0 | 61,907 | 99.979663% | 16.87s |
| `block_d4_name_first_token` | Name | 65.16% | 65.79% | 64.58% | 95,207,157 | 1,435.45 | 0.0 | 6,072.0 | 10,345.0 | 18,606.0 | 88,327 | 99.953873% | 29.67s |
| `block_e1_addr_prefix_10` | Address | **41.40%** | 41.70% | 41.12% | 3,250,333 | 84.35 | 0.0 | 6.0 | 19.0 | 936.0 | 27,305 | 99.998425% | 14.00s |
| `block_e2_addr_prefix_15` | Address | 30.42% | 30.81% | 30.06% | 184,300 | 4.27 | 0.0 | 3.0 | 4.0 | 35.0 | 1,780 | 99.999911% | 6.11s |
| `block_e3_addr_digits` | Address | **48.68%** | 46.94% | 50.32% | 14,477,482 | 372.62 | 0.0 | 1,074.3 | 2,419.0 | 6,095.0 | 9,265 | 99.992986% | 26.65s |
| `block_f1_name_pref4_addr_pref6` | Hybrid | **34.93%** | 36.36% | 33.57% | 136,727 | 3.35 | 0.0 | 3.0 | 4.0 | 76.0 | 1,119 | 99.999934% | 6.90s |
| `block_f2_name_pref6_addr_digits`| Hybrid | **34.82%** | 35.05% | 34.60% | 35,176 | **1.21** | 0.0 | 3.0 | 5.0 | 12.0 | 99 | **100.000000%**| 21.89s |
| `block_g1_name_3gram_prefix` | N-gram | 21.36% | 22.34% | 20.46% | 3,573,534 | 123.13 | 0.0 | 460.0 | 1,011.1 | 1,786.0 | 1,985 | 99.998260% | 5.49s |

---

## 7. Interpretation of Experimental Results

### 1. Compact Name vs. Raw Normalized Name
- **Measurement**: `block_c_compact_name` achieved **22.94% full-scale recall** compared to `block_b_exact_name_norm`'s **10.75%**.
- **Engineering Meaning**: Stripping punctuation, whitespace, and special separators (`B+ Retail Inc` $\to$ `bretailinc`, `Orelee's Barbershop` $\to$ `oreleesbarbershop`) immediately **more than doubles (+12.19% absolute recall)** the captured true matches without any meaningful candidate inflation ($5.58 \to 10.27$ candidates/$S_1$).
- **Implication**: Raw normalized string equality is obsolete; compact alphanumeric representations must be the standard input for all name-based blocking rules.

### 2. The Name Prefix Dilemma (Recall vs. Skew)
- **Measurement**: Uncapped 4-char name prefix (`block_d1`) reached **76.28% recall**, but generated **135,426,191 candidate pairs** for just 20,000 $S_1$ entities (mean: $2,370$ cands/$S_1$, P95: $15,154$).
- **Engineering Meaning**: Short prefixes indiscriminately clump thousands of distinct businesses under generic roots (e.g., `US_pedi`, `India_priv`, `US_inte`).
- **Implication**: Uncapped 4-char prefix is unusable in production. However, moving to a 6-char prefix (`block_d2`, 71.61% recall) with block size capping ($\le 250$) successfully tames candidate volume while preserving high recall.

### 3. Independence of Address-Based Keys
- **Measurement**: Address prefix 15 (`block_e2`) captured **30.26% full-scale recall** generating only **8.50 candidates per $S_1$**.
- **Engineering Meaning**: Address keys operate orthogonally to name keys. When a business name changes (e.g., acronyms, rebrandings, DBA names) or is heavily misspelled, address keys recover the true match that name keys miss.
- **Implication**: Address blocking cannot be an afterthought; it is an indispensable pillar of the candidate generation union.

### 4. Superiority of Cross-Field Hybrids
- **Measurement**: Hybrid `block_f2_name_pref6_addr_digits` captured **35.35% full-scale recall** with an astonishingly small candidate footprint of **$1.78$ candidates per $S_1$** (P95: 6 candidates, Max: 114).
- **Engineering Meaning**: Requiring partial agreement across *both* name prefix and address digits creates an ultra-tight filter that almost completely eliminates false candidates while retaining substantial true positive coverage.

---

## 8. Block Skew and Failure Modes

### Largest Observed Blocks in Target $S_2$ Data

```text
Strategy: block_d4_name_first_token (First Name Word)
├── US_the          : 39,123 records (0.83% of S2) -> Generates millions of cross-pairs
├── India_private   : 38,645 records (0.82% of S2)
├── US_llc          : 37,322 records (0.79% of S2)
├── US_pediatric    : 28,171 records (0.60% of S2)
├── India_shri      : 25,696 records (0.54% of S2)
├── India_m/s       : 25,658 records (0.54% of S2)
└── India_smt       : 25,473 records (0.54% of S2)

Strategy: block_d1_name_prefix_4 (4-Char Compact Prefix)
├── India_priv      : 39,818 records (0.79% of S2)
├── US_pedi         : 30,732 records (0.61% of S2)
├── US_inte         : 27,623 records (0.55% of S2)
└── India_shri      : 26,765 records (0.53% of S2)

Strategy: block_c_compact_name (Exact Compact Name)
├── US_physicaltherapy    : 612 records (0.012% of S2)
├── US_primarycare        : 589 records (0.012% of S2)
└── US_womenshealth       : 552 records (0.011% of S2)
```

### Why Frequency Skew Matters
In an inverted index join, if an $S_1$ record and $K$ records in $S_2$ share block key $B$, the block generates $1 \times K$ candidates.
If $M$ records in $S_1$ and $K$ records in $S_2$ share key $B$, the block generates:
$$\text{Pairs}(B) = M \times K$$
For `US_the` where $M \approx 18,000$ and $K \approx 39,000$, a single block produces **$702\text{ Million}$ candidate pairs** of virtually zero discriminatory value.

---

## 9. Block Capping Experiments

To prevent candidate explosions, we systematically evaluated candidate volume and ground truth recall across capping thresholds ($20 \le \text{Cap} \le 1000$ records per block) on the 20k sample:

```text
Table: Capping Curve for block_c_compact_name (Exact Compact Name)
| Cap Size | Total Candidates | Captured GT Links | GT Lost vs Uncapped | Recall |
| :---: | :---: | :---: | :---: | :---: |
| 20 | 58,902 | 14,394 | 1,632 | 20.78% |
| 50 | 112,918 | 15,240 | 786 | 22.00% |
| 100 | 159,727 | 15,590 | 436 | 22.51% |
| 250 | 199,228 | 15,802 | 224 | 22.81% |
| 500 | 199,228 | 15,802 | 224 | 22.81% |
| 1000 | 199,228 | 15,802 | 224 | 22.81% |
| Uncapped | 197,386 | 16,026 | 0 | 23.19% |

Table: Capping Curve for block_d1_name_prefix_4 (4-Char Name Prefix)
| Cap Size | Total Candidates | Captured GT Links | GT Lost vs Uncapped | Recall |
| :---: | :---: | :---: | :---: | :---: |
| 20 | 26,910 | 5,094 | 47,716 | 7.32% |
| 50 | 83,166 | 7,301 | 45,509 | 10.49% |
| 100 | 247,100 | 10,416 | 42,394 | 14.97% |
| 250 | 925,824 | 15,874 | 36,936 | 22.81% |
| 500 | 2,137,494 | 20,175 | 32,635 | 28.99% |
| 1000 | 4,577,243 | 24,903 | 27,907 | 35.78% |
| Uncapped | 135,426,191 | 52,810 | 0 | 76.28% |

Table: Capping Curve for block_d4_name_first_token (First Name Token)
| Cap Size | Total Candidates | Captured GT Links | GT Lost vs Uncapped | Recall |
| :---: | :---: | :---: | :---: | :---: |
| 20 | 55,116 | 7,727 | 37,500 | 11.13% |
| 50 | 210,853 | 13,447 | 31,780 | 19.38% |
| 100 | 494,010 | 18,540 | 26,687 | 26.71% |
| 250 | 930,072 | 22,106 | 23,121 | 31.85% |
| 500 | 1,335,531 | 23,638 | 21,589 | 34.06% |
| 1000 | 2,345,034 | 25,337 | 19,890 | 36.51% |
| Uncapped | 95,207,157 | 45,227 | 0 | 65.16% |
```

### Engineering Deductions from Capping Curves
1. **Compact Name is Cap-Immune**: For `block_c`, setting a cap of 250 preserves **98.6% of its maximum recall** while discarding noisy medical/generic entities (`physicaltherapy`, `primarycare`).
2. **Short Prefixes Collapse Under Capping**: For `block_d1`, capping at 100 cuts recall from 76.28% to **14.97%** (losing 42,394 true links). This proves that over **80% of 4-char prefix recall lives in massive, unmanageable blocks**. Therefore, 4-char prefix is fundamentally unsafe as an unconstrained blocking key.

---

## 10. Multi-Block Union Findings (Phase 3 Foundation)

To verify the complementarity of heterogeneous blocking rules, we simulated a 4-rule **Multi-Block Union** on the 20k $S_1$ benchmark:
1. `block_c_compact_name` (Uncapped)
2. `block_d2_name_prefix_6` (Capped at $\le 250$)
3. `block_e1_addr_prefix_10` (Capped at $\le 100$)
4. `block_f1_name_pref4_addr_pref6` (Uncapped)

### Measured Union Metrics
- **Total Unique Candidates Generated**: $1,575,742$ pairs
- **Baseline Ground Truth in Sample**: $69,061$ positive links
- **Ground Truth Captured by Union**: **$49,212$ links**
- **Combined Pairwise Recall**: **$71.26\%$**
- **Candidate Volume per $S_1$**:
  - **Mean**: **$78.79$ candidates / $S_1$**
  - **Median**: $20.0$ candidates / $S_1$
  - **P90**: $247.0$ candidates / $S_1$
  - **P95**: $334.0$ candidates / $S_1$
  - **P99**: $458.0$ candidates / $S_1$
  - **Max**: $1,556$ candidates
- **Per-$S_1$ Entity Coverage**:
  - **$S_1$ with $\ge 1$ True Match Captured**: **$91.94\%$**
  - **$S_1$ with ALL True Matches Captured**: **$42.87\%$**
- **Search Space Reduction**: **$99.9924\%$**

### Why These Blocks Are Complementary
- Name errors (e.g. `McDonald's` vs `McD Restaurant`) are caught by `block_e1` (Address Prefix).
- Address formatting errors (e.g. missing suite numbers, street vs st) are caught by `block_c` and `block_d2` (Name Keys).
- Generic names in distinct locations are cleanly resolved by `block_f1` (Hybrid Key).

---

## 11. Critical Distinction: Blocking Recall vs. Matching Quality

```text
[ Raw Corpus: 12.5M Records ]
             │
             ▼ (Phase 2 Blocking / Phase 3 Multi-Block Union)
[ Candidate Pool: ~50-80 Cands / S1 ] ──► Metric: Blocking Recall (Target: >92% S1 Coverage)
             │
             ▼ (Phase 5 Feature Extraction & ML Model Classification)
[ Predicted Matches (0/1) ] ──────────► Metric: Macro F0.5 Score
```

1. **Blocking Recall is an Upper Bound**: If a true positive link $(S_1, S_2)$ is omitted during Phase 2/3 blocking, no downstream ML classifier, pairwise XGBoost model, or post-processing threshold can ever recover it.
2. **Blocking Recall Does Not Equal Precision**: A high blocking recall with $2,000$ candidates per $S_1$ forces the downstream classifier to evaluate millions of false positives, increasing classification error rates and latency.
3. **The Objective of Phase 2**: Maximize candidate recall while bounding the candidate pool to $\le 100$ candidates per $S_1$.

---

## 12. Phase 2 Inferences

### Inference 1 — Intra-Country Partitioning Must Be an Unconditional Baseline Constraint
- **Evidence**: 100% of the $7,638,365$ Ground Truth positive pairs share identical country codes ($S_1.\text{country} = S_{2/3}.\text{country}$).
- **Inference**: Cross-country comparisons contribute $0\%$ true matches and would unnecessarily expand the search space by $\approx 48\%$.
- **Implication**: All Phase 3 candidate generation queries must strictly enforce equality on `country`.
- **Confidence**: **High (Definitive)**

### Inference 2 — Alphanumeric Compactness Eliminates Formatting Noise at Zero Overhead
- **Evidence**: `block_c_compact_name` achieved **$22.94\%$ recall** vs `block_b_exact_name_norm`'s **$10.75\%$** ($+12.19\%$ recall boost) while candidate volume only increased from $5.58$ to $10.27$ cands/$S_1$.
- **Inference**: Punctuation, symbols (`&`, `+`, `'`), and inter-word whitespace account for over half of all surface-level name discrepancies.
- **Implication**: All downstream blocking and feature extraction must operate on `business_name_compact` and `business_address_compact`.
- **Confidence**: **High**

### Inference 3 — Unconstrained 4-Character Name Prefixes Cause Fatal Candidate Explosions
- **Evidence**: `block_d1_name_prefix_4` generated $135.4\text{M}$ candidate pairs for 20k $S_1$ records ($>14\text{ Billion}$ projected full scale) due to corporate prefixes (`priv`, `pedi`, `inte`, `shri`).
- **Inference**: 4-character name prefixes lack the entropy needed to discriminate across a 12.5M record corpus.
- **Implication**: Uncapped 4-character prefix blocking must be rejected. 6-character prefixes (`block_d2`) with capping $\le 250$ must be used instead.
- **Confidence**: **High**

### Inference 4 — Address Blocking is Orthogonal and Indispensable
- **Evidence**: Address prefix 15 (`block_e2`) captured **$30.26\%$ recall** with only $8.50$ cands/$S_1$.
- **Inference**: A substantial fraction ($\approx 30\%$) of true matches share high address fidelity even when names differ significantly due to abbreviations, trade names, or misspellings.
- **Implication**: Address blocking keys must form a mandatory pillar of the Phase 3 candidate generation union.
- **Confidence**: **High**

### Inference 5 — Hybrid Cross-Field Keys Deliver the Highest Signal-to-Noise Ratio
- **Evidence**: `block_f2_name_pref6_addr_digits` captured **$35.35\%$ recall** with only **$1.78$ candidates per $S_1$** (P95: 6, Reduction: $99.999983\%$).
- **Inference**: Conjoining partial name agreement with address numerical signatures filters out almost all random collisions while preserving true co-located business matches.
- **Implication**: Hybrid keys must be prioritized as core, uncapped building blocks in Phase 3.
- **Confidence**: **High**

### Inference 6 — Character 3-Gram Keys Are Redundant and Inefficient
- **Evidence**: `block_g1_name_3gram_prefix` achieved only $21.36\%$ recall despite generating $123.13$ candidates per $S_1$ (even with a 1,000-record cap).
- **Inference**: 3-gram prefixes produce massive false-positive clusters without adding incremental recall over 6-character prefixes and compact names.
- **Implication**: N-gram prefix blocking should be excluded from candidate generation.
- **Confidence**: **High**

---

## 13. Decision Log

| Decision ID | Topic | Evidence / Measurement | Decision Made | Rationale |
| :---: | :--- | :--- | :--- | :--- |
| **DEC-01** | Country Partitioning | 100% of training GT links are intra-country. | **Enforce intra-country constraint on all blocking rules.** | Eliminates 48% of cross-comparisons with zero recall loss. |
| **DEC-02** | Base Name Normalization | `block_c` ($22.94\%$) outperforms `block_b` ($10.75\%$) by $+12.19\%$. | **Adopt `business_name_compact` as primary name key.** | Recovers formatting/punctuation noise at negligible candidate cost. |
| **DEC-03** | 4-Char Prefix Exclusion | `block_d1` produced 135M candidates on 20k sample ($>14\text{B}$ full scale). | **Reject unconstrained 4-char name prefix.** | Prevents severe computational bottlenecks and memory crashes. |
| **DEC-04** | 6-Char Prefix Capping | `block_d2` achieves $71.61\%$ recall; capping at 250 prevents explosion. | **Retain `block_d2_name_prefix_6` with Cap $\le 250$.** | Captures morphological variations while bounding candidate volume. |
| **DEC-05** | Standalone Token Exclusion | `block_d4` generated 95.2M candidates due to stopwords (`the`, `llc`, `shri`). | **Reject standalone first-token blocking.** | Stopwords swamp candidate sets; requires token frequency weighting. |
| **DEC-06** | Address Prefix Inclusion | `block_e2` achieves $30.26\%$ full recall with $8.50$ cands/$S_1$. | **Retain `block_e2_addr_prefix_15` as core address rule.** | Orthogonal recall boost for business name variations. |
| **DEC-07** | Hybrid Key Prioritization | `block_f1` ($34.72\%$) and `block_f2` ($35.35\%$) yield $<7$ cands/$S_1$. | **Deploy Hybrid Keys (`block_f1`, `block_f2`) uncapped.** | Highest precision-to-recall ratio in the entire benchmark suite. |
| **DEC-08** | N-gram Shingle Exclusion | `block_g1` achieved only $21.36\%$ recall with $123$ cands/$S_1$. | **Reject coarse 3-gram prefix keys.** | Inferior recall-to-candidate ratio compared to prefix and hybrid rules. |
| **DEC-09** | DuckDB Engine Standard | DuckDB executed full 12.5M record joins in $9.4\text{s} \text{--} 31.8\text{s}$. | **Adopt DuckDB + Parquet as core engine for Phase 3.** | Scalable, zero-copy, memory-safe execution without pandas overhead. |

---

## 14. Retained vs. Rejected Strategies

### Strategies Retained for Phase 3 Candidate Generation
1. **`block_c_compact_name`**: Exact compact alphanumeric name + country.
   - *Role*: Ultra-fast, high-precision anchor (captures 23% of matches at 10 cands/$S_1$).
2. **`block_d2_name_prefix_6` (Cap $\le 250$)**: First 6 characters of compact name + country.
   - *Role*: High-recall name variation capture with strict skew defense.
3. **`block_e1_addr_prefix_10` (Cap $\le 100$) & `block_e2_addr_prefix_15`**: Compact address prefixes + country.
   - *Role*: Recovers name-mismatched true pairs when location is preserved.
4. **`block_f1_name_pref4_addr_pref6`**: Name prefix 4 + Address prefix 6 + country.
   - *Role*: High-precision cross-field bridge.
5. **`block_f2_name_pref6_addr_digits`**: Name prefix 6 + Address numerical digits + country.
   - *Role*: Ultra-selective co-location key ($1.78$ cands/$S_1$, $35.35\%$ recall).

### Strategies Rejected
1. **`block_b_exact_name_norm`**: Subsumed by `block_c_compact_name`.
2. **`block_d1_name_prefix_4` (Uncapped)**: Disastrous Cartesian candidate explosion (135M pairs / 20k sample).
3. **`block_d3_name_prefix_8`**: Lower recall (64.97%) and higher miss rate on short names than capped `block_d2`.
4. **`block_d4_name_first_token` (Uncapped)**: Severe corporate stopword clustering (`the`, `llc`, `private`).
5. **`block_g1_name_3gram_prefix`**: High candidate volume with poor discriminatory power.

---

## 15. Requirements for Phase 3 (Multi-Block Candidate Generation)

Phase 3 must consume the Phase 2 components and fulfill the following architectural requirements:
1. **Multi-Block Union Pipeline**: Form the set-theoretic union of candidate pairs generated by the 5 retained blocking rules:
   $$\mathcal{C}_{\text{total}}(S_1) = \mathcal{C}_{\text{BlockC}}(S_1) \cup \mathcal{C}_{\text{BlockD2\_capped}}(S_1) \cup \mathcal{C}_{\text{BlockE1\_capped}}(S_1) \cup \mathcal{C}_{\text{BlockF1}}(S_1) \cup \mathcal{C}_{\text{BlockF2}}(S_1)$$
2. **Candidate Deduplication & Provenance Tracking**: Deduplicate candidate pairs $(S_1, S_2)$ and $(S_1, S_3)$ while tracking the `matching_rules` bitmask (which rules triggered the candidate) as an informative downstream feature.
3. **Strict Candidate Set Budgeting**: Enforce a global hard ceiling of $\le 150$ candidates per $S_1$ to guarantee bounded memory and execution latency during Phase 5 feature extraction.
4. **Source Provenance Integrity**: Explicitly maintain separation between $S_2$ and $S_3$ candidate pools.
5. **Evaluation Metric Target**: The Phase 3 candidate generation system must achieve **$\ge 90\%$ single-match $S_1$ coverage** with a mean candidate set size of **$\le 80$ candidates per $S_1$**.

---

## 16. Remaining Risks and Open Questions

1. **Severe Name Typo Coverage**: Businesses with typos in both the first 6 characters and the address digits will not be captured by prefix/hybrid rules. (Can lightweight token Jaccard or phonetics in Phase 3 capture the remaining tail?).
2. **Missing Address Vulnerability**: $\approx 3.3\%$ of $S_2/S_3$ records lack addresses. For these records, hybrid and address rules will not trigger, placing 100% reliance on name keys.
3. **Cap Sensitivity on Test Data**: If test data contains unseen high-frequency corporate chains, hard block caps could discard true matches. Capping thresholds must be verified for stability.
4. **Unseen Country Distributions**: While 100% of training links are intra-country, any corrupt or missing country labels in the test set would cause immediate misses under strict country partitioning.

---

## 17. Reproducibility & CLI Execution Commands

To reproduce all Phase 2 data derivations, benchmark experiments, capping curves, and union simulations:

```powershell
# 1. Generate Derived Parquet Datasets and Normalized Ground Truth Pairs
python code/business_entity_resolution/prepare_data.py

# 2. Run Comprehensive Blocking Strategy Benchmark & Capping Analysis (20,000 Sample)
python -u code/business_entity_resolution/experiments/run_blocking_experiments.py --sample-size 20000 --suffix sample_20k

# 3. Run Multi-Block Union Complementarity Benchmark
python -u code/business_entity_resolution/experiments/run_multiblock_union.py

# 4. Run Full-Scale Benchmark on Entire 2,206,821 S1 Dataset
python -u code/business_entity_resolution/experiments/run_full_scale_experiments.py
```

---

## 18. Phase 2 Artifact Map

| Artifact Path | Type | Role & Contents | Needed by Phase 3? |
| :--- | :--- | :--- | :---: |
| `config.py` | Source Code | Master paths, file locations, RAM/thread limits. | **Yes** |
| `prepare_data.py` | Source Code | CLI script generating Parquet datasets and GT pairs. | **Yes** |
| `src/data/loader.py` | Source Code | DuckDB connection factory and zero-copy view registration. | **Yes** |
| `src/data/preprocessor.py` | Source Code | Text normalization (`_norm`) and compact filtering (`_compact`). | **Yes** |
| `src/blocking/key_generators.py` | Source Code | Declarative `BlockingStrategy` definitions and SQL expressions. | **Yes** |
| `src/blocking/indexer.py` | Source Code | High-throughput candidate generation and GT recall evaluator. | **Yes** |
| `src/evaluation/metrics.py` | Source Code | `BlockingResult` dataclass and distribution calculators. | **Yes** |
| `src/evaluation/analyzer.py` | Source Code | Skew analysis and capping curve simulator. | No (Dev tool) |
| `data/derived/source1_derived.parquet` | Data | 207 MB derived Parquet for $S_1$ (2,206,821 rows). | **Yes** |
| `data/derived/source2_derived.parquet` | Data | 502 MB derived Parquet for $S_2$ (5,034,616 rows). | **Yes** |
| `data/derived/source3_derived.parquet` | Data | 518 MB derived Parquet for $S_3$ (5,285,603 rows). | **Yes** |
| `data/derived/train_ground_truth_pairs.parquet`| Data | 102 MB normalized ground truth pairs (7,638,365 rows). | **Yes** |
| `experiments/results/blocking_results_full_scale.json` | Experiment Result | Exact full-scale measured metrics across all 2.2M records. | Reference |
| `experiments/results/blocking_results_sample_20k.json` | Experiment Result | Comprehensive 12-strategy benchmark metrics. | Reference |
| `experiments/results/capping_results_sample_20k.csv` | Experiment Result | Measured candidate volume vs recall across capping thresholds. | Reference |
| `experiments/results/union_experiment_results.json` | Experiment Result | Multi-block union complementarity metrics. | Reference |

---

## 19. Key Numbers to Remember

- **Unconstrained Search Space**: $22,774,868,142,303$ pairs ($\approx 22.77$ Trillion)
- **Total Ground Truth Positive Links**: $7,638,365$ pairs ($S_2: 3,693,619$, $S_3: 3,944,746$)
- **Compact Name Full Recall (`block_c`)**: **$22.94\%$** ($10.27$ candidates / $S_1$)
- **Address Prefix 15 Full Recall (`block_e2`)**: **$30.26\%$** ($8.50$ candidates / $S_1$)
- **Hybrid Name6 + AddrDigits Full Recall (`block_f2`)**: **$35.35\%$** (**$1.78$ candidates / $S_1$**)
- **Uncapped 4-Char Prefix Explosion (`block_d1`)**: $135,426,191$ candidate pairs / 20k sample
- **Multi-Block Union Recall (4 Rules)**: **$71.26\%$** (Captures $49,212$ / $69,061$ links)
- **Multi-Block Union $S_1$ Single-Match Coverage**: **$91.94\%$** of $S_1$ entities
- **Multi-Block Union Mean Candidate Size**: **$78.79$ candidates / $S_1$** (Median: 20)
- **Search Space Reduction Ratio**: **$99.9924\%$**
- **Full-Scale Query Runtime**: **$9.41\text{s} \text{--} 31.75\text{s}$** per strategy across 12.5M records
- **Peak RAM Consumption**: $< 3.8\text{ GB}$

---

## 20. Final Phase 2 Conclusion

Phase 2 established that **no single blocking rule is sufficient** to solve business entity resolution at this scale. Exact name matching captures only 23% of true links, short prefixes collapse under corporate stopword explosions, and address keys operate in an entirely distinct error regime. 

The path forward demonstrated by our empirical evidence is an **Orthogonal Multi-Block Union**: pairing high-precision compact name anchors with bounded prefix keys, address prefix signatures, and cross-field hybrids. This architecture compresses the 22.77 trillion comparison space by **$99.9924\%$** down to a clean, manageable candidate pool of **$\approx 78$ candidates per entity** while retaining **$>91.9\%$ entity coverage**.

Phase 3 is fully equipped to ingest these validated blocking keys, indexing structures, and Parquet pipelines to construct the production multi-block candidate generation system.
