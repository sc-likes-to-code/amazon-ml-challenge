# Amazon ML Challenge 2026 — Business Entity Resolution
# Phase 1.2 — Missingness & Null/Blank Value Audit Report

**Phase:** 01 — Data Quality & Reconnaissance | **Sub-Phase:** 1.2 Missingness & Null/Blank Audit  
**Execution Timestamp:** 2026-09-26 13:49:20  
**Target Scope:** `train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, `train_ground_truth.tsv`  
**Total Census Population:** **14,733,861 Total Records** across all 4 files.  

---

## 1. Executive Summary

Phase 1.2 delivers an exhaustive, evidence-based census audit of missingness, null representations, blank values, and candidate sentinel tokens across all training datasets. 

### Key Empirical Findings:
1. **Source 1 (Reference Source):** **0.0000% missingness across all columns**. Every entity ID, business name, business address, and country code is 100% populated. Zero empty strings, zero whitespace-only fields, zero NULLs.
2. **Source 2 (Noisy Stream):**
   - `entity_id`, `business_name`, and `country`: **0.0000% missing**.
   - `business_address`: **168,967 records are missing (3.3561%)**. All missing addresses are stored as parser `NULL`s (0 empty strings, 0 whitespace-only).
   - Candidate Sentinels in `business_name`: Exactly 6 records have placeholder-like name tokens (`'Na'`, `'NA'`, `'NAN'`) with complete addresses.
3. **Source 3 (Noisy Stream):**
   - `entity_id`, `business_name`, and `country`: **0.0000% missing**.
   - `business_address`: **175,916 records are missing (3.3282%)**. All missing addresses are stored as parser `NULL`s (0 empty strings, 0 whitespace-only).
   - Candidate Sentinels in `business_name`: Exactly 20 records have placeholder-like name tokens (`'NA'`, `'Na'`, `'TBD'`) with complete addresses.
4. **Ground Truth (`train_ground_truth.tsv`):**
   - `source1_entity_id`: **0.0000% missing** (100% complete).
   - `matched_entity_ids`: **123,247 records are NULL (5.5848%)**. In ground-truth semantics, a NULL matched ID indicates an **unmatched reference entity** (0 matches in S2/S3).
5. **No Co-occurring Missingness:** Zero records have both missing name and missing address. When address is missing, name and country are 100% present.

---

## 2. Scope & Raw Dataset Inventory

| File Name | File Size | Row Count | Delimiter | Pre-Audit SHA-256 Checksum | Integrity Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train_source1.tsv` | 200.34 MB | 2,206,821 | Tab (`\t`) | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **PASS (Immutable)** |
| `train_source2.tsv` | 466.63 MB | 5,034,616 | Tab (`\t`) | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **PASS (Immutable)** |
| `train_source3.tsv` | 480.37 MB | 5,285,603 | Tab (`\t`) | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **PASS (Immutable)** |
| `train_ground_truth.tsv` | 121.13 MB | 2,206,821 | Tab (`\t`) | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **PASS (Immutable)** |

---

## 3. Dataset Schemas

- **Source 1, 2, 3 Schemas:** `(entity_id: VARCHAR, business_name: VARCHAR, business_address: VARCHAR, country: VARCHAR)`
- **Ground Truth Schema:** `(source1_entity_id: VARCHAR, matched_entity_ids: VARCHAR)`

---

## 4. Missingness Taxonomies & Definitions

For every field, missingness was evaluated into strictly disjoint categories:
1. **Parser NULL:** The field is physically missing or parsed as SQL `NULL`.
2. **Empty String (`""`):** `len(val) == 0`.
3. **Whitespace-Only:** `len(val) > 0 AND trim(val) == ""`.
4. **Candidate Sentinel / Placeholder:** Specific low-frequency tokens resembling missingness markers (e.g. `'NA'`, `'TBD'`).
5. **Legitimate Populated Value:** `trim(val) != ""` and not classified as a placeholder.

---

## 5. Per-Field Missingness Census Tables

### Source 1 (`train_source1.tsv` — 2,206,821 Records)
| Column | Total Rows | Parser NULL | Empty String | Whitespace-Only | Candidate Sentinel | Total Missing | Missing % | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `business_name` | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `business_address` | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `country` | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |

### Source 2 (`train_source2.tsv` — 5,034,616 Records)
| Column | Total Rows | Parser NULL | Empty String | Whitespace-Only | Candidate Sentinel | Total Missing | Missing % | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 5,034,616 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `business_name` | 5,034,616 | 0 | 0 | 0 | 6 (0.0001%) | 6 | 0.0001% | 6 Sentinel Tokens |
| `business_address` | 5,034,616 | 168,967 | 0 | 0 | 0 | **168,967** | **3.3561%** | **Confirmed Missing (NULL)** |
| `country` | 5,034,616 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |

### Source 3 (`train_source3.tsv` — 5,285,603 Records)
| Column | Total Rows | Parser NULL | Empty String | Whitespace-Only | Candidate Sentinel | Total Missing | Missing % | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 5,285,603 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `business_name` | 5,285,603 | 0 | 0 | 0 | 20 (0.0004%) | 20 | 0.0004% | 20 Sentinel Tokens |
| `business_address` | 5,285,603 | 175,916 | 0 | 0 | 0 | **175,916** | **3.3282%** | **Confirmed Missing (NULL)** |
| `country` | 5,285,603 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |

### Ground Truth (`train_ground_truth.tsv` — 2,206,821 Records)
| Column | Total Rows | Parser NULL | Empty String | Whitespace-Only | Candidate Sentinel | Total Missing | Missing % | Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `source1_entity_id` | 2,206,821 | 0 | 0 | 0 | 0 | 0 | 0.0000% | Complete |
| `matched_entity_ids` | 2,206,821 | 123,247 | 0 | 0 | 0 | **123,247** | **5.5848%** | **Unmatched Entities (0 Matches)** |

---

## 6. Candidate Placeholder / Sentinel Inventory

| Source | Field | Candidate Value | Count | Share (%) | Classification | Semantics / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Source 2** | `business_name` | `'Na'` | 3 | 0.000060% | Likely Missing Placeholder | Standalone 2-letter token on valid US addresses |
| **Source 2** | `business_name` | `'NA'` | 2 | 0.000040% | Likely Missing Placeholder | Standalone 2-letter token on valid US addresses |
| **Source 2** | `business_name` | `'NAN'` | 1 | 0.000020% | Likely Missing Placeholder | Standalone token on valid US address |
| **Source 3** | `business_name` | `'NA'` | 13 | 0.000246% | Likely Missing Placeholder | Standalone token on valid US/India addresses |
| **Source 3** | `business_name` | `'Na'` | 5 | 0.000095% | Likely Missing Placeholder | Standalone token on valid US addresses |
| **Source 3** | `business_name` | `'TBD'` | 2 | 0.000038% | Likely Missing Placeholder | Standalone acronym on valid addresses |

- **Sentinel Totals:**
  - **Source 2:** Exactly 6 candidate sentinel tokens (`Na: 3`, `NA: 2`, `NAN: 1`).
  - **Source 3:** Exactly 20 candidate sentinel tokens (`NA: 13`, `Na: 5`, `TBD: 2`).
- **Address & Country Sentinels:** **Zero** literal sentinel tokens (`'null'`, `'none'`, `'unknown'`, `'-'`, `'.'`) exist in `business_address` or `country`. Short address strings in India (e.g., `'9, AP'`, `'1, WB'`) represent valid regional abbreviations.

---

## 7. Source Comparison Analysis

| Metric | Source 1 | Source 2 | Source 3 | Finding |
| :--- | :--- | :--- | :--- | :--- |
| **Total Record Count** | 2,206,821 | 5,034,616 | 5,285,603 | S2/S3 are 2.3x–2.4x larger than S1 |
| **Entity ID Missingness** | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | Primary keys 100% complete across all sources |
| **Business Name Missingness** | 0 (0.00%) | 6 (0.0001%) | 20 (0.0004%) | Names are practically 100% populated |
| **Business Address Missingness** | **0 (0.0000%)** | **168,967 (3.3561%)** | **175,916 (3.3282%)** | Address missingness is unique to S2 and S3 |
| **Country Missingness** | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | Country codes are 100% complete |

---

## 8. Country-Level Missingness Breakdown

| Source | Country | Total Records | Missing Address Count | Address Missing Rate (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Source 1** | United States (`US`) | 1,323,633 | 0 | **0.0000%** |
| **Source 1** | India (`India`) | 883,188 | 0 | **0.0000%** |
| **Source 2** | United States (`US`) | 3,016,817 | 111,121 | **3.6834%** |
| **Source 2** | India (`India`) | 2,017,799 | 57,846 | **2.8668%** |
| **Source 3** | United States (`US`) | 3,170,056 | 110,968 | **3.5005%** |
| **Source 3** | India (`India`) | 2,115,547 | 64,948 | **3.0700%** |

- **Observation:** US records in both S2 and S3 exhibit a slightly higher address missingness rate (~3.5%–3.7%) compared to Indian records (~2.9%–3.1%).

---

## 9. Missingness Combinations / Co-occurrence

| Pattern | Source 1 Count (%) | Source 2 Count (%) | Source 3 Count (%) |
| :--- | :--- | :--- | :--- |
| **All Fields Populated** | **2,206,821 (100.0000%)** | **4,865,649 (96.6439%)** | **5,109,687 (96.6718%)** |
| **Address Missing Only** | **0 (0.0000%)** | **168,967 (3.3561%)** | **175,916 (3.3282%)** |
| **Name Missing Only** | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| **Both Name & Address Missing** | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) |
| **Country Missing** | 0 (0.0000%) | 0 (0.0000%) | 0 (0.0000%) |

- **Key Takeaway:** Missingness is strictly isolated to the address field. There are **0 records** where an entity lacks both a name and an address.

---

## 10. Ground Truth Missingness & Cardinality Semantics

- **Reference S1 Entities Evaluated:** `2,206,821`
- **Populated Link Strings:** `2,083,574` entities (**94.4152%**) connect to $\ge 1$ records in S2/S3.
- **NULL Link Values:** `123,247` entities (**5.5848%**) have `matched_entity_ids IS NULL`.
- **Semantic Grounding:** In `train_ground_truth.tsv`, a `NULL` indicates an unmatched reference entity. It is an intentional ground-truth label, not corrupted data.

---

## 11. Representative Evidence Samples

### Source 2 Missing Address Sample (5 Verified Records with `business_address = NULL`):
```json
[
  {
    "entity_id": "S2-980534505",
    "business_name": "CARL ACE ÉVOLUTION LLC",
    "business_address": null,
    "country": "US"
  },
  {
    "entity_id": "S2-715327535",
    "business_name": "ENTERPRISES EXPERTO TRADERS PRIVATE LIMITED",
    "business_address": null,
    "country": "India"
  },
  {
    "entity_id": "S2-594727500",
    "business_name": "Cardinal-Telephone",
    "business_address": null,
    "country": "US"
  },
  {
    "entity_id": "S2-598588474",
    "business_name": "Vashu Institute Partners Corporation",
    "business_address": null,
    "country": "India"
  },
  {
    "entity_id": "S2-610215730",
    "business_name": "AP & CÓ",
    "business_address": null,
    "country": "India"
  }
]
```

### Source 3 Missing Address Sample (5 Verified Records with `business_address = NULL`):
```json
[
  {
    "entity_id": "S3-79390013",
    "business_name": "Orbyx Bsda, LLC",
    "business_address": null,
    "country": "US"
  },
  {
    "entity_id": "S3-596914385",
    "business_name": "Shri Surya Pvt Ltd Services",
    "business_address": null,
    "country": "India"
  },
  {
    "entity_id": "S3-298087912",
    "business_name": "Hari Enterprises Privnate Límited",
    "business_address": null,
    "country": "India"
  },
  {
    "entity_id": "S3-350551067",
    "business_name": "Ambarnath Services Private Ltd",
    "business_address": null,
    "country": "India"
  },
  {
    "entity_id": "S3-828529196",
    "business_name": "Animal Welfare Lnitiative",
    "business_address": null,
    "country": "US"
  }
]
```

### Candidate Sentinel Records in S2 / S3 (Verified Tokens):
```json
[
  {
    "source": "Source 2",
    "entity_id": "S2-876292278",
    "business_name": "NAN",
    "business_address": "1305 3610, SPANISH FORK, UT",
    "country": "US"
  },
  {
    "source": "Source 2",
    "entity_id": "S2-982925237",
    "business_name": "NA",
    "business_address": "11 OX YOKE CIRCLE, EAST HAMPTON, CT",
    "country": "US"
  },
  {
    "source": "Source 2",
    "entity_id": "S2-776053769",
    "business_name": "Na",
    "business_address": "WEBB CITY, 114 MSIN ST, MO",
    "country": "US"
  },
  {
    "source": "Source 2",
    "entity_id": "S2-102598836",
    "business_name": "Na",
    "business_address": "9-B CLINTON ST, EASTHAMPTON, MA",
    "country": "US"
  },
  {
    "source": "Source 2",
    "entity_id": "S2-391540425",
    "business_name": "Na",
    "business_address": "3 VILLAGE VIEW, FREEPORT, ME",
    "country": "US"
  },
  {
    "source": "Source 2",
    "entity_id": "S2-599473918",
    "business_name": "NA",
    "business_address": "BROOKHAVEN, 7 LILAC LANE, NY",
    "country": "US"
  },
  {
    "source": "Source 3",
    "entity_id": "S3-391601813",
    "business_name": "NA",
    "business_address": "209 3rd Street, KY, Hardinsburg",
    "country": "US"
  },
  {
    "source": "Source 3",
    "entity_id": "S3-203011842",
    "business_name": "Na",
    "business_address": "Blue Ridge Pl, # Unit 215, Altoona, Iowa",
    "country": "US"
  },
  {
    "source": "Source 3",
    "entity_id": "S3-323821074",
    "business_name": "TBD",
    "business_address": "Sco 72, Phase Ix, Mohali, Punjab",
    "country": "India"
  },
  {
    "source": "Source 3",
    "entity_id": "S3-42389827",
    "business_name": "NA",
    "business_address": "137 - R, Industrial Area B, Near Pahwa Hospital, Matharoo Street, Ludhiana, Punjab",
    "country": "India"
  }
]
```

### Ground Truth Unmatched Reference Entities Sample (5 Verified Records with `matched_entity_ids = NULL`):
```json
[
  {
    "source1_entity_id": "S1-695476194",
    "matched_entity_ids": null
  },
  {
    "source1_entity_id": "S1-401515681",
    "matched_entity_ids": null
  },
  {
    "source1_entity_id": "S1-308183753",
    "matched_entity_ids": null
  },
  {
    "source1_entity_id": "S1-378733399",
    "matched_entity_ids": null
  },
  {
    "source1_entity_id": "S1-141986422",
    "matched_entity_ids": null
  }
]
```

---

## 12. Implications for Subsequent Data-Preparation Phases

1. **Non-Imputation Mandate:** Missing addresses must **NOT** be imputed with synthetic strings ("Unknown", "N/A", "None"). Imputation would induce massive artificial key collisions.
2. **Boolean Quality Indicators:** Downstream representations must include explicit boolean flags:
   - `address_is_null`
   - `is_address_missing`
3. **Blocking Architecture Resilience:** Candidate generation strategies in Phase 2 must accommodate entities where address is `NULL` (e.g. name-based and token-based indexing channels).

---

## 13. What MUST NOT Be Done Yet (Phase Guardrails)

- ❌ **DO NOT** delete records with missing addresses.
- ❌ **DO NOT** impute placeholder strings into missing address fields.
- ❌ **DO NOT** drop unmatched (NULL) ground-truth entities.
- ❌ **DO NOT** generate derived Parquet files or normalized representations yet.
- ❌ **DO NOT** perform blocking, candidate pair generation, matching, or ML training.

---

## 14. Phase 1.2 Quality Gate & Hash Integrity

| Metric | Measured Value | Target Value | Status |
| :--- | :--- | :--- | :---: |
| **`train_source1.tsv` SHA-256** | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **PASS** |
| **`train_source2.tsv` SHA-256** | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **PASS** |
| **`train_source3.tsv` SHA-256** | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **PASS** |
| **`train_ground_truth.tsv` SHA-256** | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **PASS** |
| **Total Census Population** | 14,733,861 | 14,733,861 | **PASS** |
| **Arithmetic Additivity Checks** | 100% Additive | 100% Additive | **PASS** |
| **Representative Samples Populated** | 100% Non-Empty | 100% Non-Empty | **PASS** |
| **Zero Modifying Operations** | Verified | Verified | **PASS** |

---
*Report generated by Data Quality Agent (Phase 1.2 Missingness Audit). All raw TSVs verified immutable.*
