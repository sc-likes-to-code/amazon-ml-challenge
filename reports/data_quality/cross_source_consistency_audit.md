# Phase 1.8 — Cross-Source Consistency Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): 2026-09-26T14:50:32Z*  
*Total Population Evaluated: 12,527,040 Source Records | 7,638,365 Ground Truth Links*

---

## 1. Executive Summary

Phase 1.8 executes an audit-only, population-scale cross-source consistency audit across `train_source1.tsv` (S1), `train_source2.tsv` (S2), and `train_source3.tsv` (S3) alongside Ground Truth positive link pairs to establish structural and field-level differences relevant to downstream entity resolution.

### Key Audit Findings:
1. **Full Schema Compatibility**:
   - All three source datasets share the exact same 4 columns (`entity_id`, `business_name`, `business_address`, `country`) in identical column order. Zero disjoint or source-specific columns exist.
2. **Field Availability & Missingness Differences**:
   - **Business Name**: 100.0% populated and usable across all three source populations (0 missing in S1, S2, S3).
   - **Business Address**: S1 is **100.0% complete** (0 missing), while S2 has **168,967 missing addresses (3.3561%)** and S3 has **175,916 missing addresses (3.3282%)**.
   - **Country**: 100.0% populated across all sources (0 missing).
3. **Country Distribution Invariance**:
   - Country distributions across all three source populations are virtually identical: **~59.98% US / ~40.02% India** (maximum cross-source divergence is under 0.06 percentage points).
4. **GT-Linked Field Availability**:
   - Across all **7,638,365 positive links**, **100.0%** have usable business names on both sides.
   - For address matching on known positive links:
     - **S1 $\to$ S2 Links**: **3,528,435 (95.5279%)** have addresses present in both sources; **165,184 (4.4721%)** have S1 present with target S2 missing.
     - **S1 $\to$ S3 Links**: **3,772,912 (95.6440%)** have addresses present in both sources; **171,834 (4.3560%)** have S1 present with target S3 missing.
5. **Structural & Digit Differences**:
   - **Name Digit Prevalence**: S2 and S3 business names contain numeric digits at **~5.1%** compared to **1.61%** in S1 (~3.2x higher).
   - **Address Digit Prevalence**: Over **90%** of addresses contain numeric digits across all sources (S1: 96.51%, S2: 90.65%, S3: 90.80%).
   - **Address Length**: S1 addresses are slightly longer on average (**52.07 chars**) compared to S2 (**47.83 chars**) and S3 (**48.32 chars**).
6. **Deterministic Quality Gates**:
   - All **10 out of 10 quality gates PASSED** unconditionally.
   - All 4 raw TSV files confirmed bit-exact and immutable.

---

## 2. Scope & Non-Goals

- **Audit Boundary**: Factual structural and availability comparison across source populations and known positive links.
- **Non-Goals**: No data repair, no candidate generation, no blocking, no matching, no ML modeling, and no algorithmic decision-making.

---

## 3. Architecture

- **Engine**: In-memory DuckDB (`PRAGMA threads=8; PRAGMA memory_limit='12GB';`).
- **Fused Aggregations**: Source tables evaluated in fused relational scans.
- **Single-Pass GT Parsing**: Positive links resolved via temporary relation `gt_links`.

---

## 4. Schema Compatibility

| Property | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) | Compatibility Status |
| :--- | :---: | :---: | :---: | :---: |
| **Columns** | `entity_id, business_name, business_address, country` | `entity_id, business_name, business_address, country` | `entity_id, business_name, business_address, country` | **IDENTICAL** |
| **Column Count** | 4 | 4 | 4 | **MATCH** |
| **Column Order** | Identical | Identical | Identical | **MATCH** |
| **Inferred Type** | All VARCHAR | All VARCHAR | All VARCHAR | **COMPATIBLE** |
| **Common Fields** | All 4 fields | All 4 fields | All 4 fields | **100% COMMON** |
| **Disjoint Fields** | None | None | None | **ZERO DISJOINT** |

---

## 5. Population Field Availability

Population census of field usability and missingness across S1, S2, and S3:

| Source | Field Name | Usable Records (%) | Parser NULL Records (%) | Empty / Whitespace Records (%) | Total Missing Records (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S1** (2,206,821) | `entity_id` | 2,206,821 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_name` | 2,206,821 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_address` | 2,206,821 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `country` | 2,206,821 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| **S2** (5,034,616) | `entity_id` | 5,034,616 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_name` | 5,034,616 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_address` | 4,865,649 (96.6439%) | 168,967 (3.3561%) | 0 (0.0%) | **168,967 (3.3561%)** |
| | `country` | 5,034,616 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| **S3** (5,285,603) | `entity_id` | 5,285,603 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_name` | 5,285,603 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |
| | `business_address` | 5,109,687 (96.6718%) | 175,916 (3.3282%) | 0 (0.0%) | **175,916 (3.3282%)** |
| | `country` | 5,285,603 (100.0%) | 0 (0.0%) | 0 (0.0%) | **0 (0.0%)** |

---

## 6. Country Distribution Comparison

| Country | Source 1 (S1) Count (%) | Source 2 (S2) Count (%) | Source 3 (S3) Count (%) | S2 vs S1 Delta (pp) | S3 vs S1 Delta (pp) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`US`** | 1,323,633 (59.9792%) | 3,016,817 (59.9215%) | 3,170,056 (59.9753%) | -0.0577 pp | -0.0039 pp |
| **`India`** | 883,188 (40.0208%) | 2,017,799 (40.0785%) | 2,115,547 (40.0247%) | +0.0577 pp | +0.0039 pp |
| **TOTAL** | **2,206,821 (100.0%)** | **5,034,616 (100.0%)** | **5,285,603 (100.0%)** | — | — |

---

## 7. GT-Linked Field Availability Consistency

Evaluated across all verified Ground Truth positive link pairs (S1 $	o$ S2: 3,693,619 links; S1 $	o$ S3: 3,944,746 links):

### 7.1 Business Name Availability on Positive Links
| Link Pair | Both Names Present (%) | S1 Present / Target Missing (%) | S1 Missing / Target Present (%) | Both Names Missing (%) |
| :---: | :---: | :---: | :---: | :---: |
| **S1 $	o$ S2** | **3,693,619 (100.0%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **S1 $	o$ S3** | **3,944,746 (100.0%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

### 7.2 Business Address Availability on Positive Links
| Link Pair | Both Addresses Present (%) | S1 Present / Target Missing (%) | S1 Missing / Target Present (%) | Both Addresses Missing (%) |
| :---: | :---: | :---: | :---: | :---: |
| **S1 $	o$ S2** | **3,528,435 (95.5279%)** | **165,184 (4.4721%)** | 0 (0.0%) | 0 (0.0%) |
| **S1 $	o$ S3** | **3,772,912 (95.644%)** | **171,834 (4.356%)** | 0 (0.0%) | 0 (0.0%) |

### 7.3 Country Availability on Positive Links
| Link Pair | Both Countries Present (%) | Missing on Either Side (%) |
| :---: | :---: | :---: |
| **S1 $	o$ S2** | **3,693,619 (100.0%)** | 0 (0.0%) |
| **S1 $	o$ S3** | **3,944,746 (100.0%)** | 0 (0.0%) |

---

## 8. Cross-Source Structural Differences

| Dimension / Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) | Observed Variance |
| :--- | :---: | :---: | :---: | :---: |
| **Name Length (Min / Mean / Median / Max)** | 3 / 24.03 / 24.0 / 105 | 2 / 25.1 / 25.0 / 104 | 2 / 25.2 / 25.0 / 123 | S2/S3 names ~1.1 chars longer |
| **Name Contains Digits (%)** | 35,585 (1.6125%) | 255,636 (5.0776%) | 270,847 (5.1242%) | **S2/S3 have ~3.2x higher digit prevalence** |
| **Address Length (Min / Mean / Median / Max)** | 11 / 52.07 / 41.0 / 256 | 8 / 47.83 / 37.0 / 249 | 2 / 48.32 / 42.0 / 240 | S1 addresses ~4 chars longer |
| **Address Contains Digits (% of Total)** | 2,129,784 (96.5091%) | 4,563,675 (90.6459%) | 4,799,297 (90.7994%) | >90% digits across all sources |
| **Address Contains Digits (% Evaluated)** | 2,129,784 (96.5091%) | 4,563,675 (93.7938%) | 4,799,297 (93.9255%) | >93.8% of present addresses |
| **Distinct Countries** | 2 (`US`, `India`) | 2 (`US`, `India`) | 2 (`US`, `India`) | Exact match |

---

## 9. Material Differences Summary

| Field / Feature | S1 Characteristic | S2 Characteristic | S3 Characteristic | Observed Difference | Downstream Relevance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Address Missingness** | 0 (0.0%) | 168,967 (3.3561%) | 175,916 (3.3282%) | S2 and S3 have ~3.33-3.36% missing addresses; S1 is 100% complete. | Downstream candidate generation and matching must handle missing addresses (e.g. name-primary blocking fallback) for ~3.3% of target records. |
| **Business Name Availability** | 2,206,821 (100.0%) | 5,034,616 (100.0%) | 5,285,603 (100.0%) | 100.0% usable across all three populations. | Business name is a universally available anchor field across all source records. |
| **Country Availability & Skew** | 59.98% US / 40.02% IN | 59.92% US / 40.08% IN | 59.98% US / 40.02% IN | Identical country composition across all sources (delta < 0.06 pp). | Country distributions are highly consistent across the three source populations, with a maximum observed difference of 0.0577 percentage points. |
| **Name Length (Mean / Median)** | 24.03 / 24.0 chars | 25.10 / 25.0 chars | 25.20 / 25.0 chars | S2 and S3 names are ~1.1 chars longer on average than S1. | Minor length shift; character-level tokenization remains directly comparable. |
| **Name Digit Prevalence** | 35,585 (1.6125%) | 255,636 (5.0776%) | 270,847 (5.1242%) | S2 and S3 business names have ~3.2x higher digit prevalence than S1. | Digits occur substantially more often in S2/S3 business names than in S1. |
| **Address Length (Mean / Median)** | 52.07 / 41.0 chars | 47.83 / 37.0 chars | 48.32 / 42.0 chars | S1 addresses are ~4 characters longer on average than S2/S3. | S1 addresses are longer on average than S2/S3 addresses. |
| **Address Digit Prevalence** | 2,129,784 (96.5091%) | 4,563,675 (90.6459%) | 4,799,297 (90.7994%) | >90% of addresses contain digits across all three sources. | House numbers and postal codes are dominant structural features in all sources. |

---

## 10. Quality Gate Results

| Assertion ID | Description | Status |
| :--- | :--- | :---: |
| `PASS_01_raw_hashes_verified` | Deterministic validation of 01 Raw Hashes Verified | **PASS** |
| `PASS_02_source_row_counts_verified` | Deterministic validation of 02 Source Row Counts Verified | **PASS** |
| `PASS_03_schema_inventory_verified` | Deterministic validation of 03 Schema Inventory Verified | **PASS** |
| `PASS_04_core_fields_present` | Deterministic validation of 04 Core Fields Present | **PASS** |
| `PASS_05_missingness_reconciled` | Deterministic validation of 05 Missingness Reconciled | **PASS** |
| `PASS_06_country_distributions_reconciled` | Deterministic validation of 06 Country Distributions Reconciled | **PASS** |
| `PASS_07_gt_s1_s2_field_availability_reconciled` | Deterministic validation of 07 Gt S1 S2 Field Availability Reconciled | **PASS** |
| `PASS_08_gt_s1_s3_field_availability_reconciled` | Deterministic validation of 08 Gt S1 S3 Field Availability Reconciled | **PASS** |
| `PASS_09_structural_metrics_reconciled` | Deterministic validation of 09 Structural Metrics Reconciled | **PASS** |
| `PASS_10_post_audit_hashes_verified` | Deterministic validation of 10 Post Audit Hashes Verified | **PASS** |

---

## 11. Execution Performance & Profiling

| Execution Step | Runtime (Seconds) |
| :--- | :---: |
| **STEP 0 — hash/schema** | 6.32 s |
| **STEP 1 — population missingness** | 7.13 s |
| **STEP 2 — country distributions** | 0.69 s |
| **STEP 3 — GT-linked field availability** | 2.94 s |
| **STEP 4 — structural metrics** | 1.66 s |
| **STEP 5 — report/assertions** | 3.50 s |
| **TOTAL EXECUTION TIME** | **22.24 s** |

---

## 12. Limitations

1. **Audit-Only Scope**: This phase establishes structural differences and field availability without performing matching experiments or candidate generation.
2. **Missing Address Partitioning**: Approximately 3.3% of S2 and S3 target records lack address data, meaning entity resolution models must incorporate robust name-primary features.
3. **Country Parity**: Country is binary across all three sources (`US` and `India`), confirming strict geographic partitioning feasibility.

---

## 13. Scope Compliance Confirmation

- Raw TSV files remain bit-exact (verified via pre- and post-execution SHA-256).
- No permanent normalized columns, Parquet datasets, or derived datasets created.
- No candidate generation, blocking, fuzzy matching, or ML performed.

---
*End of Phase 1.8 Cross-Source Consistency Audit Report.*
