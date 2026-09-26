# Phase 1.9 — Data-Prep Remediation / Derived Fields Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): 2026-09-26T15:17:14Z*  
*Total Population Materialized: 12,527,040 Records across 3 Columnar Parquet Datasets*

---

## 1. Executive Summary

Phase 1.9 successfully completes the Data Preparation and Exploratory Data Analysis (EDA) stage by translating the empirical findings from Phases 1.1 through 1.8 into a clean, reproducible, downstream-ready derived data layer materialized in `data/derived/`.

### Key Achievements:
1. **100% Raw Record & Value Preservation**:
   - Exactly **12,527,040 source records** materialized across 3 Parquet files with zero rows dropped or reordered.
   - All original columns (`entity_id`, `business_name`, `business_address`, `country`) are preserved unedited and verified bit-for-bit against the raw TSV files.
2. **Minimal & Justified Derived Feature Layer**:
   - Added exactly **6 deterministic derived fields** per source (3 for name, 3 for address).
   - Zero speculative features: no fuzzy matching, no embeddings, no phonetics, no transliteration, no TF-IDF, and no legal-suffix truncation.
3. **High-Efficiency Columnar Storage**:
   - Total Parquet disk footprint: **1,118.0 MB** with ZSTD compression (S1: 197.98 MB, S2: 478.95 MB, S3: 494.14 MB).
4. **Deterministic Quality Gates**:
   - All **20 out of 20 quality gates PASSED** unconditionally.
   - Raw source TSVs verified 100% bit-exact against canonical SHA-256 hashes.

---

## 2. Why These Fields Were Selected

The derived fields directly operationalize the validated findings from earlier audit phases:

| Derived Field | Data Type | Rationale & Evidence from Prior Phases |
| :--- | :---: | :--- |
| `business_name_norm` | `VARCHAR` | Phase 1.5 proved that case-folding and whitespace trimming provide the single largest exact agreement recovery (+10.37 pp on GT links) without reducing distinct entity discriminability. |
| `business_name_compact` | `VARCHAR` | Phase 1.5 demonstrated that removing punctuation and spaces while strictly preserving Unicode letters, numbers, and combining marks recovers additional matched pairs. |
| `business_name_is_missing` | `BOOLEAN` | Phase 1.2 missingness contract: explicit boolean indicator distinguishing valid names from null/blank strings. |
| `business_address_norm` | `VARCHAR` | Phase 1.6 established that case-folding and whitespace trimming recover address formatting differences. NULL addresses are strictly preserved as NULL. |
| `business_address_compact` | `VARCHAR` | Phase 1.6 demonstrated that alphanumeric-only compaction preserves crucial house numbers and postal digits while eliminating delimiter variance. |
| `business_address_is_missing` | `BOOLEAN` | Phase 1.2 missingness contract: explicit boolean indicator isolating the 3.3% missing target addresses in S2 and S3 for name-primary fallback logic. |

---

## 3. Source Row Counts & Parquet Inventory

| Source Dataset | Canonical Raw TSV SHA-256 | Raw Rows | Derived Parquet Rows | Parquet Path | File Size (MB) | Status |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Source 1 (S1)** | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | 2,206,821 | 2,206,821 | `data/derived/source1_derived.parquet` | 197.98 MB | **VERIFIED** |
| **Source 2 (S2)** | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | 5,034,616 | 5,034,616 | `data/derived/source2_derived.parquet` | 478.95 MB | **VERIFIED** |
| **Source 3 (S3)** | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | 5,285,603 | 5,285,603 | `data/derived/source3_derived.parquet` | 494.14 MB | **VERIFIED** |

*Note: Ground Truth (`train_ground_truth.tsv`, SHA-256: `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037`) is linkage ground truth and is preserved in raw format without derived source conversion.*

---

## 4. Derived Schema & Exact Transformation Definitions

Each derived dataset contains exactly 10 columns conforming to the following schema:

```sql
entity_id                    VARCHAR    -- Original raw entity ID (immutable)
business_name                VARCHAR    -- Original raw business name (immutable)
business_address             VARCHAR    -- Original raw business address (immutable)
country                      VARCHAR    -- Original raw country code (immutable)
business_name_norm           VARCHAR    -- Derived: lower(trim(business_name))
business_name_compact        VARCHAR    -- Derived: regexp_replace(lower(trim(business_name)), '[^\p{L}\p{N}\p{M}]', '', 'g')
business_name_is_missing     BOOLEAN    -- Derived: (business_name IS NULL OR length(trim(business_name)) = 0)
business_address_norm        VARCHAR    -- Derived: CASE WHEN address is missing THEN NULL ELSE lower(trim(business_address)) END
business_address_compact     VARCHAR    -- Derived: CASE WHEN address is missing THEN NULL ELSE regexp_replace(lower(trim(business_address)), '[^\p{L}\p{N}\p{M}]', '', 'g') END
business_address_is_missing  BOOLEAN    -- Derived: (business_address IS NULL OR length(trim(business_address)) = 0)
```

---

## 5. Missingness & Unicode Handling

1. **Strict Missingness Contract**:
   - In accordance with Phase 1.2, missingness is strictly defined as `NULL`, empty string (`len = 0`), or whitespace-only string (`len > 0 AND trim(len) = 0`).
   - S1 Address Missingness: **0 records (0.0%)**
   - S2 Address Missingness: **168,967 records (3.3561%)**
   - S3 Address Missingness: **175,916 records (3.3282%)**
   - All NULL raw addresses remain strictly `NULL` in `business_address_norm` and `business_address_compact`.
2. **Conservative Unicode Integrity**:
   - In accordance with Phase 1.4, all Unicode letters (`\p{L}`), numbers (`\p{N}`), and combining marks (`\p{M}`) across Indic, CJK, Cyrillic, Arabic, and Latin scripts are strictly preserved.
   - Zero lossy ASCII transliteration or character deletion was applied.

---

## 6. What Was Deliberately NOT Done (Scope Boundaries)

- **NO Transliteration**: Non-ASCII scripts are preserved in native UTF-8.
- **NO Address Imputation**: Missing addresses are flagged via boolean indicators, not imputed.
- **NO Legal Suffix Stripping**: Corporate designations (`Inc`, `LLC`, `Pvt Ltd`) remain intact in normalized representations.
- **NO Phonetic Encodings**: Soundex, Metaphone, and NYSIIS are omitted.
- **NO Candidate Generation / Blocking Keys**: Blocking keys will be constructed in the Candidate Generation stage.
- **NO Entity Matching / Similarity Scoring / ML**: No pairwise comparisons or models were executed.

---

## 7. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
| `PASS_01_raw_hashes_verified` | Deterministic validation of 01 Raw Hashes Verified | **PASS** |
| `PASS_02_source_row_counts_verified` | Deterministic validation of 02 Source Row Counts Verified | **PASS** |
| `PASS_03_derived_row_counts_verified` | Deterministic validation of 03 Derived Row Counts Verified | **PASS** |
| `PASS_04_one_to_one_row_preservation` | Deterministic validation of 04 One To One Row Preservation | **PASS** |
| `PASS_05_original_entity_id_unaltered` | Deterministic validation of 05 Original Entity Id Unaltered | **PASS** |
| `PASS_06_original_business_name_unaltered` | Deterministic validation of 06 Original Business Name Unaltered | **PASS** |
| `PASS_07_original_business_address_unaltered` | Deterministic validation of 07 Original Business Address Unaltered | **PASS** |
| `PASS_08_original_country_unaltered` | Deterministic validation of 08 Original Country Unaltered | **PASS** |
| `PASS_09_name_missingness_flags_reconciled` | Deterministic validation of 09 Name Missingness Flags Reconciled | **PASS** |
| `PASS_10_address_missingness_flags_reconciled` | Deterministic validation of 10 Address Missingness Flags Reconciled | **PASS** |
| `PASS_11_null_addresses_remain_null` | Deterministic validation of 11 Null Addresses Remain Null | **PASS** |
| `PASS_12_non_missing_normalized_deterministic` | Deterministic validation of 12 Non Missing Normalized Deterministic | **PASS** |
| `PASS_13_digits_preserved_in_compact` | Deterministic validation of 13 Digits Preserved In Compact | **PASS** |
| `PASS_14_unicode_preserved` | Deterministic validation of 14 Unicode Preserved | **PASS** |
| `PASS_15_no_serialization_artifacts` | Deterministic validation of 15 No Serialization Artifacts | **PASS** |
| `PASS_16_parquet_reopenable` | Deterministic validation of 16 Parquet Reopenable | **PASS** |
| `PASS_17_derived_schema_identical` | Deterministic validation of 17 Derived Schema Identical | **PASS** |
| `PASS_18_no_duplicate_entity_ids` | Deterministic validation of 18 No Duplicate Entity Ids | **PASS** |
| `PASS_19_no_source_rows_dropped` | Deterministic validation of 19 No Source Rows Dropped | **PASS** |
| `PASS_20_post_audit_hashes_verified` | Deterministic validation of 20 Post Audit Hashes Verified | **PASS** |

---

## 8. Handoff Notes for Downstream Blocking & Matching Teams

1. **Primary Key**: `entity_id` is unique and unedited in every Parquet file.
2. **Missing Address Partitioning**: Downstream blocking algorithms should branch on `business_address_is_missing = true` to apply name-primary candidate generation for the 3.3% address-less target records.
3. **Partitioning Key**: `country` is 100% complete and invariant (`US` and `India`), allowing immediate geographic partitioning.
4. **Standardized Representations**: Use `business_name_norm` and `business_address_norm` for standard tokenization and `business_name_compact` / `business_address_compact` for exact/alphanumeric blocking keys.

---
*End of Phase 1.9 Data-Prep Remediation / Derived Fields Report.*
