# Phase 1.1 — Final Micro-Verification & Quality Gate Report

**Project:** Amazon ML Challenge 2026 — Business Entity Resolution  
**Phase:** 1.1 Data Quality & Distribution Audit (Micro-Verification Gate)  
**Execution Timestamp:** 2026-09-26  
**Status:** **100% RECONCILED — ALL CHECKS PASSED**

---

## 1. S1 Unique Raw `business_name` Verification

### Measured vs. Historical Counts:
- **Reconnaissance Baseline:** `1,539,229`
- **Current Audit Stored Value:** `1,539,229` (stored in `distribution_audit.json` across `missingness_audit`, `frequency_analysis`, and `derived_representation_validation`)
- **Independently Recomputed Census Value:** **`1,539,229`**

### Methodology & Validation Across Multiple Independent Parsers:
1. **Python `csv.DictReader`:** `1,539,229` distinct string values across `2,206,821` rows.
2. **Direct TSV Line-Splitting (`parts[1]`):** `1,539,229` distinct raw values.
3. **DuckDB In-Process Engine (`COUNT(DISTINCT business_name)`):** `1,539,229` distinct values.
4. **Pandas Parser (`pd.read_csv(..., keep_default_na=False)`):** `1,539,229` unique values.
5. **Pandas Parser (`pd.read_csv(..., dropna=False)`):** `1,539,229` unique values.

### Null & Empty Value Audit:
- **Null values in S1 `business_name`:** `0` (0.0000%)
- **Empty strings in S1 `business_name`:** `0` (0.0000%)
- **Whitespace-only strings in S1 `business_name`:** `0` (0.0000%)
- **Total Non-Empty Valid Names:** `2,206,821`

### Root Cause of the 1-Value Discrepancy Mention (`1,539,228` vs `1,539,229`):
- The raw dataset on disk strictly and deterministically contains **`1,539,229`** distinct raw name strings.
- The `1,539,228` count originated from a transient text-summary transcription typo in an intermediate scratch explanation note. The underlying raw data, the Python CSV parsers, DuckDB, and `reports/data_quality/distribution_audit.json` all produce and store **`1,539,229`**.
- **Final Accepted Value:** **`1,539,229`** (100% verified across all methods).

---

## 2. Compact-Name Terminology Verification

### Evaluated Transformation Rule:
```sql
regexp_replace(lower(business_name), '[^a-z0-9\u0080-\uFFFF]', '')
```

### Character Retention & Class Behavior Analysis:
1. **Characters Retained:**
   - ASCII lowercase alphanumeric: `a-z` and `0-9`
   - Unicode code-point block: `\u0080` to `\uFFFF` (includes Latin-1 Supplement, Latin Extended, Devanagari, Bengali, Cyrillic, Greek, Arabic, CJK, etc.)
2. **Characters Removed:**
   - ASCII punctuation characters: `! " # $ % & ' ( ) * + , - . / : ; < = > ? @ [ \ ] ^ _ ` { | } ~`
   - ASCII whitespace and control characters: `\t`, `\n`, `\r`, space (` `)
3. **Imprecision in Previous Terminology:**
   - Calling this transformation strictly "alphanumeric" is technically imprecise because the code-point range `\u0080-\uFFFF` retains non-ASCII characters broadly (including any non-ASCII symbols or punctuation in that block) rather than strictly filtering on Unicode category classes `\p{L}\p{N}`.
4. **Final Adopted Terminology:**
   - **"Unicode-preserving compact representation"** (`unicode_preserving_compact_name` / `business_name_unicode_compact`).
   - This terminology is technically exact, fully describes the preservation of multilingual scripts, and avoids false claims regarding strict alphanumeric-only filtering.
5. **Documentation & Reports Updated:**
   - `scripts/distribution_audit.py`
   - `reports/data_quality/distribution_audit.md`
   - `reports/data_quality/remediation_plan.md`
   - `reports/data_quality/final_micro_verification.md`

---

## 3. Raw SHA-256 Checksums (Before & After Verification)

| Raw Dataset File | Target / Expected SHA-256 Hash | Measured SHA-256 Hash | Integrity Status |
| :--- | :--- | :--- | :---: |
| `train_source1.tsv` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **PASS (Untouched)** |
| `train_source2.tsv` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **PASS (Untouched)** |
| `train_source3.tsv` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **PASS (Untouched)** |
| `train_ground_truth.tsv` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **PASS (Untouched)** |

---

## 4. Final Quality Gate Status

```text
==========================================
PHASE 1.1 MICRO-VERIFICATION
==========================================
S1 unique raw names       : PASS (1,539,229)
Compact-name terminology  : PASS (Unicode-preserving compact)
Raw hashes unchanged      : PASS (100% Match)
Overall                   : PASS
==========================================
```

**Phase 1.1 Exit Gate Verdict:** **READY TO COMMIT** (Awaiting user authorization before commit).
