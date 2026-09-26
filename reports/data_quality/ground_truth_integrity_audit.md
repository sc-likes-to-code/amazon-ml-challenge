# Phase 1.7 — Ground Truth Integrity & Cardinality Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): 2026-09-26T14:34:07Z*  
*Total Population Evaluated: 12,527,040 Source Records | 2,206,821 GT Rows | 7,638,365 Positive Entity Links*

---

## 1. Executive Summary

Phase 1.7 conducts an exhaustive, high-performance, population-scale structural and referential integrity audit of the Ground Truth dataset (`train_ground_truth.tsv`) against all source entities across `train_source1.tsv` (S1), `train_source2.tsv` (S2), and `train_source3.tsv` (S3).

### Key Audit Findings:
1. **Flawless Structural Integrity**:
   - Exactly **2,206,821** Ground Truth rows evaluated.
   - Every Ground Truth row contains exactly one unique `source1_entity_id` corresponding to the complete S1 entity population (0 duplicate S1 IDs, 0 null/empty IDs, 0 malformed IDs).
2. **Perfect 100% Referential Integrity**:
   - **0** missing or unresolvable entity IDs across all sources (0 missing S1, 0 missing S2, 0 missing S3).
   - Every single one of the **7,638,365** positive link targets points to an existing, valid entity in S2 or S3.
3. **Zero Duplicate Positive Pairs**:
   - Exactly **0 duplicate entity link pairs** (0 excess rows, max link frequency = 1).
4. **Exact Cardinality & Link Decomposition**:
   - Total Positive Links: **7,638,365** (S1 $\to$ S2 Links = **3,693,619**; S1 $\to$ S3 Links = **3,944,746**).
   - Mean Cardinality per S1 Entity: **3.4613 links**.
   - Entity Decomposition:
     - **ZERO** (0 links in S2 and S3): **123,247 entities** (5.5848%)
     - **S2_ONLY** (>0 links in S2, 0 in S3): **143,029 entities** (6.4812%)
     - **S3_ONLY** (0 links in S2, >0 in S3): **164,498 entities** (7.4541%)
     - **BOTH** (>0 links in S2 and >0 in S3): **1,776,047 entities** (80.4799%)
5. **Absolute Country Consistency**:
   - **7,638,365 out of 7,638,365 links (100.0%)** connect entities sharing the exact same country code. Exactly **0 cross-country links** and **0 missing country links** exist.
6. **Deterministic Quality Gates**:
   - All **22 out of 22 quality assertions PASSED** unconditionally.
   - Raw TSV files verified 100% bit-exact and immutable.

---

## 2. Scope & Non-Goals

- **Strict Audit Boundaries**: This phase verifies referential integrity, cardinality structure, link counts, and country consistency of the raw Ground Truth dataset.
- **Non-Goals**: No ground-truth modification or imputation, no candidate generation, no blocking, no fuzzy matching, and no ML modeling.

---

## 3. Raw Data Integrity & Hash Verification

All raw TSV files were verified via SHA-256 pre- and post-audit:

| Raw TSV File | File Size (MB) | Total Rows | SHA-256 Pre-Check | SHA-256 Post-Check | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train_source1.tsv` | 200.34 MB | 2,206,821 | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **IMMUTABLE PASS** |
| `train_source2.tsv` | 466.63 MB | 5,034,616 | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **IMMUTABLE PASS** |
| `train_source3.tsv` | 480.37 MB | 5,285,603 | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **IMMUTABLE PASS** |
| `train_ground_truth.tsv` | 121.13 MB | 2,206,821 | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **IMMUTABLE PASS** |

---

## 4. Ground Truth Structural Integrity

| Metric | Measured Value | Expected Value | Status |
| :--- | :---: | :---: | :---: |
| **Total GT Rows** | **2,206,821** | 2,206,821 | **EXACT MATCH** |
| **Distinct `source1_entity_id`** | **2,206,821** | 2,206,821 | **EXACT MATCH** |
| **Duplicate `source1_entity_id` Rows** | **0** | 0 | **ZERO DUPLICATES** |
| **NULL / Empty `source1_entity_id`** | **0** | 0 | **CLEAN** |
| **Malformed `source1_entity_id` Patterns** | **0** | 0 | **CLEAN** |

---

## 5. Referential Integrity & Source Uniqueness

| Source Population | Total Source Records | Distinct Source Entity IDs | GT IDs Missing in Source | Referential Status |
| :--- | :---: | :---: | :---: | :---: |
| **Source 1 (`train_source1.tsv`)** | 2,206,821 | 2,206,821 | 0 | **100% VALID** |
| **Source 2 (`train_source2.tsv`)** | 5,034,616 | 5,034,616 | 0 | **100% VALID** |
| **Source 3 (`train_source3.tsv`)** | 5,285,603 | 5,285,603 | 0 | **100% VALID** |

---

## 6. Ground Truth Positive Link Inventory

| Target Source | Total Positive Links | Percentage of Links | Distinct Target Entities Linked | Average Links per Linked S1 |
| :--- | :---: | :---: | :---: | :---: |
| **Source 2 (S1 $\to$ S2)** | **3,693,619** | 48.3561% | 3,693,619 | 1.7727 |
| **Source 3 (S1 $\to$ S3)** | **3,944,746** | 51.6439% | 3,944,746 | 1.8933 |
| **TOTAL GT LINKS** | **7,638,365** | **100.0%** | **7,638,365** | **3.666** |

---

## 7. Cardinality Distribution

Exact distribution of total positive links per S1 entity:

| Match Cardinality (Links per S1 Entity) | S1 Entity Count | Percentage of S1 Population | Link Contribution | Cumulative S1 Entities (%) |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 123,247 | 5.5848% | 0 | 123,247 (5.5848%) |
| **1** | 119,157 | 5.3995% | 119,157 | 242,404 (10.9843%) |
| **2** | 375,212 | 17.0024% | 750,424 | 617,616 (27.9867%) |
| **3** | 530,841 | 24.0546% | 1,592,523 | 1,148,457 (52.0412%) |
| **4** | 484,115 | 21.9372% | 1,936,460 | 1,632,572 (73.9785%) |
| **5** | 321,957 | 14.5892% | 1,609,785 | 1,954,529 (88.5676%) |
| **6** | 164,868 | 7.4708% | 989,208 | 2,119,397 (96.0385%) |
| **7** | 63,968 | 2.8986% | 447,776 | 2,183,365 (98.9371%) |
| **8** | 18,680 | 0.8465% | 149,440 | 2,202,045 (99.7836%) |
| **9** | 4,205 | 0.1905% | 37,845 | 2,206,250 (99.9741%) |
| **10** | 534 | 0.0242% | 5,340 | 2,206,784 (99.9983%) |
| **11** | 37 | 0.0017% | 407 | 2,206,821 (100.0%) |
| **12+** | 0 | 0.0% | 0 | 2,206,821 (100.0%) |
| **TOTAL** | **2,206,821** | **100.0%** | **7,638,365** | — |

---

## 8. S2 / S3 Linkage Decomposition

| Linkage Category | Definition | S1 Entity Count | Percentage of Population |
| :--- | :--- | :---: | :---: |
| **`ZERO`** | No links in S2 and no links in S3 (`s2_count = 0 AND s3_count = 0`) | **123,247** | **5.5848%** |
| **`S2_ONLY`** | Links in S2 only (`s2_count > 0 AND s3_count = 0`) | **143,029** | **6.4812%** |
| **`S3_ONLY`** | Links in S3 only (`s2_count = 0 AND s3_count > 0`) | **164,498** | **7.4541%** |
| **`BOTH`** | Links in both S2 and S3 (`s2_count > 0 AND s3_count > 0`) | **1,776,047** | **80.4799%** |
| **TOTAL** | All S1 Entities (`ZERO + S2_ONLY + S3_ONLY + BOTH`) | **2,206,821** | **100.0%** |

---

## 9. Duplicate Positive Pair Audit

| Metric | Measured Value | Expected Value | Status |
| :--- | :---: | :---: | :---: |
| **Duplicate Positive Pair Groups** | **0** | 0 | **CLEAN** |
| **Excess Duplicate Link Rows** | **0** | 0 | **CLEAN** |
| **Maximum Duplicate Frequency** | **1** | 1 | **CLEAN** |

---

## 10. Country Consistency Audit

| Dimension | Link Count | Percentage of Evaluated Links | Status |
| :--- | :---: | :---: | :---: |
| **Same-Country Positive Links** | **7,638,365** | **100.0%** | **100% CONSISTENT** |
| **Cross-Country Positive Links** | **0** | **0.0%** | **ZERO ANOMALIES** |
| **Missing Country Code Links** | **0** | **0.0%** | **ZERO MISSING** |
| **TOTAL EVALUATED POSITIVE LINKS** | **7,638,365** | **100.0%** | **PASS** |

---

## 11. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
| `PASS_01_raw_hashes` | Deterministic validation of 01 Raw Hashes | **PASS** |
| `PASS_02_source_row_counts` | Deterministic validation of 02 Source Row Counts | **PASS** |
| `PASS_03_gt_row_count` | Deterministic validation of 03 Gt Row Count | **PASS** |
| `PASS_05_s1_source_uniqueness` | Deterministic validation of 05 S1 Source Uniqueness | **PASS** |
| `PASS_06_s2_source_uniqueness` | Deterministic validation of 06 S2 Source Uniqueness | **PASS** |
| `PASS_07_s3_source_uniqueness` | Deterministic validation of 07 S3 Source Uniqueness | **PASS** |
| `PASS_04_gt_s1_uniqueness` | Deterministic validation of 04 Gt S1 Uniqueness | **PASS** |
| `PASS_09_s2_link_count` | Deterministic validation of 09 S2 Link Count | **PASS** |
| `PASS_10_s3_link_count` | Deterministic validation of 10 S3 Link Count | **PASS** |
| `PASS_11_total_link_count` | Deterministic validation of 11 Total Link Count | **PASS** |
| `PASS_08_gt_s1_referential_integrity` | Deterministic validation of 08 Gt S1 Referential Integrity | **PASS** |
| `PASS_12_s2_referential_integrity` | Deterministic validation of 12 S2 Referential Integrity | **PASS** |
| `PASS_13_s3_referential_integrity` | Deterministic validation of 13 S3 Referential Integrity | **PASS** |
| `PASS_15_cardinality_distribution` | Deterministic validation of 15 Cardinality Distribution | **PASS** |
| `PASS_16_weighted_cardinality` | Deterministic validation of 16 Weighted Cardinality | **PASS** |
| `PASS_17_zero_count` | Deterministic validation of 17 Zero Count | **PASS** |
| `PASS_18_s2_only_count` | Deterministic validation of 18 S2 Only Count | **PASS** |
| `PASS_19_s3_only_count` | Deterministic validation of 19 S3 Only Count | **PASS** |
| `PASS_20_both_count` | Deterministic validation of 20 Both Count | **PASS** |
| `PASS_14_duplicate_pair_integrity` | Deterministic validation of 14 Duplicate Pair Integrity | **PASS** |
| `PASS_21_country_consistency` | Deterministic validation of 21 Country Consistency | **PASS** |
| `PASS_22_post_audit_hashes` | Deterministic validation of 22 Post Audit Hashes | **PASS** |

---

## 12. Execution Performance & Profiling

| Execution Step | Runtime (Seconds) |
| :--- | :---: |
| **STEP 0 — hash/schema** | 2.81 s |
| **STEP 1 — source projections** | 2.17 s |
| **STEP 2 — GT parsing** | 1.35 s |
| **STEP 3 — referential integrity** | 0.76 s |
| **STEP 4 — cardinality/decomposition** | 0.59 s |
| **STEP 5 — duplicate pairs** | 0.42 s |
| **STEP 6 — country consistency** | 0.72 s |
| **STEP 7 — assertions/report** | 1.39 s |
| **TOTAL EXECUTION TIME** | **10.21 s** |

---

## 13. Scope Compliance Confirmation

- Raw TSV files remain bit-exact (verified via pre- and post-execution SHA-256).
- Ground Truth parsed in a single temporary DuckDB relation (`gt_links`) with zero permanent files created.
- No ground-truth modification, no candidate generation, no blocking, no fuzzy matching, and no ML performed.

---
*End of Phase 1.7 Ground Truth Integrity & Cardinality Audit Report.*
