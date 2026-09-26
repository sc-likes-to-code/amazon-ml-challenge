# Phase 1.6 — Address Representation Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): 2026-09-26T13:20:34Z*  
*Total Population Evaluated: 12,527,040 Source Records | 7,638,365 Ground Truth Links*

---

## 1. Executive Summary

Phase 1.6 performs an exhaustive, population-scale, audit-only analysis of `business_address` representation variability across `train_source1.tsv` (S1), `train_source2.tsv` (S2), and `train_source3.tsv` (S3), alongside empirical agreement measurement on known Ground Truth positive links.

### Key Measured Insights:
1. **Raw Baseline Agreement**:
   - Exact raw string agreement (R0) on known GT positive links is **0.0001%** for S1 $\to$ S2 (5 / 3,693,619 links) and **4.3113%** for S1 $\to$ S3 (170,069 / 3,944,746 links).
   - Raw addresses contain significant formatting, casing, punctuation, and separator variations across data sources.
2. **Representation Ladder Recovery**:
   - **R5 (Trim + Lowercase)** increases agreement by **+10.3664 pp** on S1 $\to$ S2 (reaching 10.3665%) and **+0.0079 pp** on S1 $\to$ S3 (reaching 4.3192%).
   - **R13 (Separator-Normalized)** achieves **11.4561%** agreement on S1 $\to$ S2 (+11.456 pp vs R0) and **4.3197%** on S1 $\to$ S3 (+0.0084 pp vs R0).
   - **R10 (Compact: Alphanumeric Only with Digits Preserved)** achieves **12.5795%** agreement on S1 $\to$ S2 (+12.5794 pp vs R0) and **4.3209%** on S1 $\to$ S3 (+0.0096 pp vs R0).
3. **Numeric Information Integrity**:
   - Over **96.5091%** of S1, **90.6459%** of S2, and **90.7994%** of S3 addresses contain numeric digits (house numbers, suite/unit numbers, postal codes). Digits are preserved across all representations to prevent false entity collisions.
4. **Missingness on Ground Truth Links**:
   - On S1 $\to$ S2, **95.5279%** of positive pairs have complete addresses in both sources, while **4.472%** have at least one missing address.
5. **Quality Gate**: All 20 deterministic quality assertions **PASSED** completely. Raw files are confirmed 100% bit-exact and immutable.

---

## 2. Scope & Non-Goals

- **Strict Audit Only**: This phase measures representation differences, empirical agreement, and collision statistics on raw addresses.
- **Non-Goals**: No permanent normalized address fields, no candidate generation, no geocoding, no address imputation, no fuzzy matching, and no ML modeling.

---

## 3. Dataset / Schema / Hash Verification

The raw TSV files are strictly read-only and were verified via SHA-256 before and after execution:

| Raw File | Size (MB) | SHA-256 Pre-Check | SHA-256 Post-Check | Status |
| :--- | :---: | :---: | :---: | :---: |
| `train_source1.tsv` | 200.34 MB | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **IMMUTABLE PASS** |
| `train_source2.tsv` | 466.63 MB | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **IMMUTABLE PASS** |
| `train_source3.tsv` | 480.37 MB | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **IMMUTABLE PASS** |
| `train_ground_truth.tsv` | 121.13 MB | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **IMMUTABLE PASS** |

---

## 4. Raw Address Baseline

Population census of `business_address` across all three source datasets:

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Total Records** | 2,206,821 | 5,034,616 | 5,285,603 |
| **Non-Missing Records** | 2,206,821 (100.0%) | 4,865,649 (96.6439%) | 5,109,687 (96.6718%) |
| **Total Missing Records** | 0 (0.0%) | 168,967 (3.3561%) | 175,916 (3.3282%) |
| **Distinct Raw Addresses** | 2,130,606 | 4,337,261 | 4,632,764 |
| **Singleton Addresses (Freq = 1)** | 2,090,517 | 3,915,789 | 4,249,874 |
| **Repeated Addresses (Freq > 1)** | 40,089 | 421,472 | 382,890 |
| **Maximum Raw Frequency** | 14 | 18 | 29 |
| **Char Length (Min / Mean / Median)** | 11 / 52.07 / 41.0 | 8 / 47.83 / 37.0 | 2 / 48.32 / 42.0 |
| **Char Length (P90 / P95 / P99 / Max)** | 90.0 / 103.0 / 124.0 / 256 | 84.0 / 97.0 / 118.0 / 249 | 78.0 / 92.0 / 116.0 / 240 |

---

## 5. Address Missingness Breakdown

| Missingness Category | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Parser NULL** | 0 (0.0%) | 168,967 (3.3561%) | 175,916 (3.3282%) |
| **Empty String (`len = 0`)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Whitespace-Only (`len > 0`)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Total Missing Addresses** | **0 (0.0%)** | **168,967 (3.3561%)** | **175,916 (3.3282%)** |

---

## 6. Structural Characteristics

| Dimension | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :--- | :---: | :---: | :---: |
| **ASCII-Only Content** | 2,206,267 (99.9749%) | 4,387,196 (87.1406%) | 4,633,099 (87.6551%) |
| **Non-ASCII Content** | 554 (0.0251%) | 478,453 (9.5033%) | 476,588 (9.0167%) |
| **Contains Letters** | 2,206,821 (100.0%) | 4,865,649 (96.6439%) | 5,109,687 (96.6718%) |
| **Contains Digits** | 2,129,784 (96.5091%) | 4,563,675 (90.6459%) | 4,799,297 (90.7994%) |
| **Alphanumeric (Letters + Digits)** | 2,129,784 (96.5091%) | 4,563,675 (90.6459%) | 4,799,297 (90.7994%) |
| **Contains Punctuation** | 2,206,821 (100.0%) | 4,865,649 (96.6439%) | 5,109,686 (96.6718%) |

### Key Punctuation Marks in Addresses:
| Mark | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :---: | :---: | :---: | :---: |
| `,` | 2,206,821 (100.0%) | 4,865,649 (96.6439%) | 5,109,686 (96.6718%) |
| `.` | 325,257 (14.7387%) | 781,126 (15.5151%) | 763,693 (14.4486%) |
| `-` | 355,662 (16.1165%) | 1,066,839 (21.1901%) | 1,051,317 (19.8902%) |
| `/` | 303,305 (13.744%) | 806,978 (16.0286%) | 809,924 (15.3232%) |
| `#` | 16,641 (0.7541%) | 381,737 (7.5822%) | 543,041 (10.274%) |
| `(` | 47,165 (2.1372%) | 93,190 (1.851%) | 86,221 (1.6312%) |
| `)` | 46,897 (2.1251%) | 92,710 (1.8415%) | 85,816 (1.6236%) |
| `'` | 5,365 (0.2431%) | 10,884 (0.2162%) | 9,676 (0.1831%) |
| `&` | 19,414 (0.8797%) | 40,662 (0.8076%) | 36,643 (0.6933%) |
| `;` | 792 (0.0359%) | 1,646 (0.0327%) | 1,629 (0.0308%) |
| `:` | 13,804 (0.6255%) | 29,396 (0.5839%) | 28,248 (0.5344%) |

---

## 7. Numeric Structure & Diagnostic Patterns

| Numeric Metric / Pattern | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Contains Digits** | 2,129,784 (96.5091%) | 4,563,675 (90.6459%) | 4,799,297 (90.7994%) |
| **Average Digit Count** | 4.04 digits | 4.02 digits | 4.03 digits |
| **Average Digit Ratio** | 0.0938 | 0.0971 | 0.0917 |
| **Leading House Number Pattern** | 1,180,807 (53.5071%) | 2,032,204 (40.3646%) | 2,146,993 (40.6196%) |
| **Unit / Suite / Apt Pattern** | 542,556 (24.5854%) | 993,397 (19.7313%) | 1,289,217 (24.3911%) |
| **Postal Code Pattern** | 147,257 (6.6728%) | 369,140 (7.332%) | 385,727 (7.2977%) |
| **Hyphenated Numeric (`12-34`)** | 67,975 (3.0802%) | 274,965 (5.4615%) | 277,039 (5.2414%) |
| **Slash Numeric (`12/4`)** | 186,235 (8.4391%) | 496,479 (9.8613%) | 496,991 (9.4027%) |

---

## 8. Diagnostic Representation Definitions

The 14 formal diagnostic representations evaluated in the address ladder:

| Rep Key | Name | Transformation Definition |
| :---: | :--- | :--- |
| **R0** | `RAW` | `business_address` (exact unedited string) |
| **R1** | `TRIM` | `trim(business_address)` |
| **R2** | `CASEFOLD` | `lower(business_address)` |
| **R3** | `NFC` | `unicodedata.normalize('NFC', business_address)` |
| **R4** | `NFKC` | `unicodedata.normalize('NFKC', business_address)` |
| **R5** | `TRIM + CASEFOLD` | `lower(trim(business_address))` |
| **R6** | `R5 + NFC` | `nfc(lower(trim(business_address)))` |
| **R7** | `R5 + NFKC` | `nfkc(lower(trim(business_address)))` |
| **R8** | `R5 + WS COLLAPSE` | `regexp_replace(lower(trim(business_address)), '\s+', ' ', 'g')` |
| **R9** | `PUNCTUATION-INSENSITIVE` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[^\p{L}\p{N}\p{M}\s]', '', 'g'), '\s+', ' ', 'g')` |
| **R10** | `COMPACT` | `regexp_replace(lower(business_address), '[^\p{L}\p{N}\p{M}]', '', 'g')` |
| **R11** | `DIACRITIC DIAGNOSTIC` | `strip_combining_marks(nfd(business_address))` |
| **R12** | `SEPARATOR-CANONICAL` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[,;/\\|]+', ', ', 'g'), '\s+', ' ', 'g')` |
| **R13** | `SEPARATOR-NORMALIZED` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[-–—/,.]+', ' ', 'g'), '\s+', ' ', 'g')` |

*Note on R10 (COMPACT): applies lowercase normalization, then removes whitespace and punctuation while preserving Unicode letters, Unicode numbers, and Unicode combining marks; digits are preserved.*

---

## 9. Representation Effects on Source Populations

### 9.1 Source 2 (S2) Representation Statistics (5,034,616 records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0 (0.0%) | 4,337,261 | -0.0% | 3,915,789 (90.2825%) | 18 | 2.0 | 3.0 |
| **R1** (TRIM) | 0 (0.0%) | 4,337,261 | -0.0% | 3,915,789 (90.2825%) | 18 | 2.0 | 3.0 |
| **R2** (CASEFOLD) | 4,865,649 (96.6439%) | 4,300,742 | -0.842% | 3,853,187 (89.5935%) | 19 | 2.0 | 3.0 |
| **R3** (NFC) | 0 (0.0%) | 4,337,261 | -0.0% | 3,915,789 (90.2825%) | 18 | 2.0 | 3.0 |
| **R4** (NFKC) | 27 (0.0005%) | 4,337,261 | -0.0% | 3,915,789 (90.2825%) | 18 | 2.0 | 3.0 |
| **R5** (TRIM + CASEFOLD) | 4,865,649 (96.6439%) | 4,300,742 | -0.842% | 3,853,187 (89.5935%) | 19 | 2.0 | 3.0 |
| **R6** (R5 + NFC) | 4,865,649 (96.6439%) | 4,300,742 | -0.842% | 3,853,187 (89.5935%) | 19 | 2.0 | 3.0 |
| **R7** (R5 + NFKC) | 4,865,649 (96.6439%) | 4,300,742 | -0.842% | 3,853,187 (89.5935%) | 19 | 2.0 | 3.0 |
| **R8** (R5 + WHITESPACE COLLAPSE) | 4,865,649 (96.6439%) | 4,300,098 | -0.8568% | 3,852,305 (89.5864%) | 19 | 2.0 | 3.0 |
| **R9** (PUNCTUATION-INSENSITIVE) | 4,865,649 (96.6439%) | 4,286,675 | -1.1663% | 3,829,855 (89.3433%) | 19 | 2.0 | 3.0 |
| **R10** (COMPACT) | 4,865,649 (96.6439%) | 4,284,097 | -1.2258% | 3,825,587 (89.2974%) | 19 | 2.0 | 3.0 |
| **R11** (DIACRITIC DIAGNOSTIC) | 430,453 (8.5499%) | 4,337,252 | -0.0002% | 3,915,774 (90.2824%) | 18 | 2.0 | 3.0 |
| **R12** (SEPARATOR-CANONICAL) | 4,865,649 (96.6439%) | 4,300,069 | -0.8575% | 3,852,252 (89.5858%) | 19 | 2.0 | 3.0 |
| **R13** (SEPARATOR-NORMALIZED) | 4,865,649 (96.6439%) | 4,295,010 | -0.9741% | 3,843,884 (89.4965%) | 19 | 2.0 | 3.0 |

### 9.2 Source 3 (S3) Representation Statistics (5,285,603 records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0 (0.0%) | 4,632,764 | -0.0% | 4,249,874 (91.7352%) | 29 | 2.0 | 3.0 |
| **R1** (TRIM) | 0 (0.0%) | 4,632,764 | -0.0% | 4,249,874 (91.7352%) | 29 | 2.0 | 3.0 |
| **R2** (CASEFOLD) | 5,109,592 (96.67%) | 4,632,184 | -0.0125% | 4,248,877 (91.7251%) | 29 | 2.0 | 3.0 |
| **R3** (NFC) | 0 (0.0%) | 4,632,764 | -0.0% | 4,249,874 (91.7352%) | 29 | 2.0 | 3.0 |
| **R4** (NFKC) | 18 (0.0003%) | 4,632,764 | -0.0% | 4,249,874 (91.7352%) | 29 | 2.0 | 3.0 |
| **R5** (TRIM + CASEFOLD) | 5,109,592 (96.67%) | 4,632,184 | -0.0125% | 4,248,877 (91.7251%) | 29 | 2.0 | 3.0 |
| **R6** (R5 + NFC) | 5,109,592 (96.67%) | 4,632,184 | -0.0125% | 4,248,877 (91.7251%) | 29 | 2.0 | 3.0 |
| **R7** (R5 + NFKC) | 5,109,592 (96.67%) | 4,632,184 | -0.0125% | 4,248,877 (91.7251%) | 29 | 2.0 | 3.0 |
| **R8** (R5 + WHITESPACE COLLAPSE) | 5,109,592 (96.67%) | 4,631,187 | -0.034% | 4,247,182 (91.7083%) | 29 | 2.0 | 3.0 |
| **R9** (PUNCTUATION-INSENSITIVE) | 5,109,687 (96.6718%) | 4,616,962 | -0.3411% | 4,224,877 (91.5077%) | 34 | 2.0 | 3.0 |
| **R10** (COMPACT) | 5,109,687 (96.6718%) | 4,612,778 | -0.4314% | 4,218,596 (91.4546%) | 35 | 2.0 | 3.0 |
| **R11** (DIACRITIC DIAGNOSTIC) | 429,054 (8.1174%) | 4,632,756 | -0.0002% | 4,249,867 (91.7352%) | 29 | 2.0 | 3.0 |
| **R12** (SEPARATOR-CANONICAL) | 5,109,617 (96.6705%) | 4,631,183 | -0.0341% | 4,247,176 (91.7082%) | 29 | 2.0 | 3.0 |
| **R13** (SEPARATOR-NORMALIZED) | 5,109,687 (96.6718%) | 4,624,769 | -0.1726% | 4,237,044 (91.6163%) | 31 | 2.0 | 3.0 |

---

## 10. Ground-Truth Positive-Link Agreement

Empirical agreement evaluated across all known GT positive pairs:
- **S1 $\to$ S2 Links**: 3,693,619 positive links
- **S1 $\to$ S3 Links**: 3,944,746 positive links

*Note: This measures address agreement among known positive entity links. It is NOT address-only entity resolution recall.*

| Representation | S1 $\to$ S2 Agree (%) | S1 $\to$ S2 pp Gain | S1 $\to$ S3 Agree (%) | S1 $\to$ S3 pp Gain |
| :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 5 (0.0001%) | +-0.0 pp | 170,069 (4.3113%) | +0.0 pp |
| **R1** (TRIM) | 5 (0.0001%) | +-0.0 pp | 170,069 (4.3113%) | +0.0 pp |
| **R2** (CASEFOLD) | 382,899 (10.3665%) | +10.3664 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R3** (NFC) | 5 (0.0001%) | +-0.0 pp | 170,069 (4.3113%) | +0.0 pp |
| **R4** (NFKC) | 5 (0.0001%) | +-0.0 pp | 170,069 (4.3113%) | +0.0 pp |
| **R5** (TRIM + CASEFOLD) | 382,899 (10.3665%) | +10.3664 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R6** (R5 + NFC) | 382,899 (10.3665%) | +10.3664 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R7** (R5 + NFKC) | 382,899 (10.3665%) | +10.3664 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R8** (R5 + WHITESPACE COLLAPSE) | 395,877 (10.7179%) | +10.7178 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R9** (PUNCTUATION-INSENSITIVE) | 462,682 (12.5265%) | +12.5264 pp | 170,443 (4.3208%) | +0.0095 pp |
| **R10** (COMPACT) | 464,639 (12.5795%) | +12.5794 pp | 170,449 (4.3209%) | +0.0096 pp |
| **R11** (DIACRITIC DIAGNOSTIC) | 5 (0.0001%) | +-0.0 pp | 170,069 (4.3113%) | +0.0 pp |
| **R12** (SEPARATOR-CANONICAL) | 395,903 (10.7186%) | +10.7185 pp | 170,383 (4.3192%) | +0.0079 pp |
| **R13** (SEPARATOR-NORMALIZED) | 423,145 (11.4561%) | +11.456 pp | 170,402 (4.3197%) | +0.0084 pp |

---

## 11. Transformation Recovery Order Analysis

First representation in the ladder at which mismatched raw positive links become strictly equal:

### S1 $\to$ S2 Recovery Hierarchy (3,693,619 total links)
- **`still_unequal`**: 3,063,796 links (82.9483%)
- **`R2_casefold`**: 382,894 links (10.3664%)
- **`missing_address`**: 165,184 links (4.4721%)
- **`R9_punctuation_insensitive`**: 40,539 links (1.0975%)
- **`R13_separator_normalized`**: 27,247 links (0.7377%)
- **`R8_whitespace_collapse`**: 12,978 links (0.3514%)
- **`R10_compact`**: 950 links (0.0257%)
- **`R12_separator_canonical`**: 26 links (0.0007%)
- **`R0_raw_equal`**: 5 links (0.0001%)

### S1 $\to$ S3 Recovery Hierarchy (3,944,746 total links)
- **`still_unequal`**: 3,602,463 links (91.3231%)
- **`missing_address`**: 171,834 links (4.356%)
- **`R0_raw_equal`**: 170,069 links (4.3113%)
- **`R2_casefold`**: 314 links (0.008%)
- **`R9_punctuation_insensitive`**: 41 links (0.001%)
- **`R13_separator_normalized`**: 19 links (0.0005%)
- **`R10_compact`**: 6 links (0.0002%)

---

## 12. Missing-Address Ground Truth Analysis

| Missingness State on GT Links | S1 $\to$ S2 Links (%) | S1 $\to$ S3 Links (%) |
| :--- | :---: | :---: |
| **Both Addresses Present** | 3,528,435 (95.5279%) | 3,772,912 (95.644%) |
| **S1 Present / Target Missing** | 165,184 (4.4721%) | 171,834 (4.356%) |
| **S1 Missing / Target Present** | 0 (0.0%) | 0 (0.0%) |
| **Both Addresses Missing** | 0 (0.0%) | 0 (0.0%) |

---

## 13. Country Breakdown Analysis

| Source Pair | Country | Total Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `US` | 2,213,074 | 5 (0.0002%) | 241,928 (10.9318%) | 253,444 (11.4521%) | 271,024 (12.2465%) | 294,854 (13.3233%) |
| **S1_to_S2** | `India` | 1,480,545 | 0 (0.0%) | 140,971 (9.5216%) | 142,433 (9.6203%) | 152,121 (10.2747%) | 169,785 (11.4677%) |
| **S1_to_S3** | `US` | 2,365,448 | 104,692 (4.4259%) | 104,692 (4.4259%) | 104,692 (4.4259%) | 104,692 (4.4259%) | 104,692 (4.4259%) |
| **S1_to_S3** | `India` | 1,579,298 | 65,377 (4.1396%) | 65,691 (4.1595%) | 65,691 (4.1595%) | 65,710 (4.1607%) | 65,757 (4.1637%) |

---

## 14. Unicode / Script Breakdown

| Source Pair | Script | Total Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `Latin` | 3,693,619 | 5 (0.0001%) | 382,899 (10.3665%) | 395,877 (10.7179%) | 423,145 (11.4561%) | 464,639 (12.5795%) |
| **S1_to_S3** | `Latin` | 3,944,746 | 170,069 (4.3113%) | 170,383 (4.3192%) | 170,383 (4.3192%) | 170,402 (4.3197%) | 170,449 (4.3209%) |

---

## 15. Address Length vs Agreement Analysis

| Source Pair | Length Bucket | Positive Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `11-20` chars | 20,411 | 4 (0.0196%) | 5,420 (26.5543%) | 5,695 (27.9016%) | 6,081 (29.7928%) | 6,552 (32.1003%) |
| **S1_to_S2** | `21-30` chars | 540,026 | 1 (0.0002%) | 76,175 (14.1058%) | 79,714 (14.7611%) | 85,253 (15.7868%) | 93,209 (17.2601%) |
| **S1_to_S2** | `31-50` chars | 1,710,538 | 0 (0.0%) | 177,905 (10.4005%) | 185,829 (10.8638%) | 198,639 (11.6127%) | 216,356 (12.6484%) |
| **S1_to_S2** | `51-75` chars | 679,438 | 0 (0.0%) | 69,297 (10.1992%) | 70,078 (10.3141%) | 74,926 (11.0276%) | 83,841 (12.3398%) |
| **S1_to_S2** | `76-100` chars | 534,720 | 0 (0.0%) | 41,858 (7.828%) | 42,229 (7.8974%) | 45,117 (8.4375%) | 50,068 (9.3634%) |
| **S1_to_S2** | `101-150` chars | 205,090 | 0 (0.0%) | 12,083 (5.8916%) | 12,169 (5.9335%) | 12,954 (6.3163%) | 14,425 (7.0335%) |
| **S1_to_S2** | `151+` chars | 3,396 | 0 (0.0%) | 161 (4.7409%) | 163 (4.7998%) | 175 (5.1531%) | 188 (5.5359%) |
| **S1_to_S3** | `11-20` chars | 21,755 | 994 (4.5691%) | 994 (4.5691%) | 994 (4.5691%) | 994 (4.5691%) | 994 (4.5691%) |
| **S1_to_S3** | `21-30` chars | 576,659 | 25,691 (4.4551%) | 25,691 (4.4551%) | 25,691 (4.4551%) | 25,691 (4.4551%) | 25,691 (4.4551%) |
| **S1_to_S3** | `31-50` chars | 1,828,722 | 80,822 (4.4196%) | 80,847 (4.421%) | 80,847 (4.421%) | 80,847 (4.421%) | 80,848 (4.421%) |
| **S1_to_S3** | `51-75` chars | 724,759 | 30,605 (4.2228%) | 30,777 (4.2465%) | 30,777 (4.2465%) | 30,788 (4.248%) | 30,817 (4.252%) |
| **S1_to_S3** | `76-100` chars | 569,750 | 23,018 (4.04%) | 23,106 (4.0555%) | 23,106 (4.0555%) | 23,113 (4.0567%) | 23,125 (4.0588%) |
| **S1_to_S3** | `101-150` chars | 219,515 | 8,807 (4.012%) | 8,836 (4.0252%) | 8,836 (4.0252%) | 8,837 (4.0257%) | 8,842 (4.028%) |
| **S1_to_S3** | `151+` chars | 3,586 | 132 (3.681%) | 132 (3.681%) | 132 (3.681%) | 132 (3.681%) | 132 (3.681%) |

---

## 16. Token & Structural Characteristics

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Average Token Count** | 8.03 tokens | 7.56 tokens | 7.42 tokens |
| **Median Token Count** | 7.0 tokens | 6.0 tokens | 6.0 tokens |
| **P90 Token Count** | 13.0 tokens | 13.0 tokens | 12.0 tokens |
| **P99 Token Count** | 19.0 tokens | 18.0 tokens | 18.0 tokens |
| **Max Token Count** | 43 tokens | 46 tokens | 43 tokens |

---

## 17. Collision & High-Frequency Address Analysis

### Top 5 High-Frequency Addresses in S2:
- `1948 WEAVER FOREST WAY, MORRISVILLE, NC`: **18 occurrences** (Countries: `US`)
- `842 38, CALEDONAI TOWNSHIP, WI`: **18 occurrences** (Countries: `US`)
- `66 FRANK EDGE, ALTO, TX`: **17 occurrences** (Countries: `US`)
- `##1105 M, NULL, BIRMINGHAM, AL`: **16 occurrences** (Countries: `US`)
- `55 500, SALT LAKE CITY, UT`: **16 occurrences** (Countries: `US`)

---

## 18. Cross-Source Address Value Overlap

*Note: These reflect exact representation string value intersections across populations, NOT entity matches.*

| Representation | S1 Distinct | S2 Distinct | S3 Distinct | $S1 \cap S2$ | $S1 \cap S3$ | $S2 \cap S3$ | $S1 \cap S2 \cap S3$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** | 2,130,606 | 4,337,261 | 4,632,764 | 4 | 170,701 | 0 | 0 |
| **R2** | 2,130,606 | 4,300,742 | 4,632,184 | 294,681 | 170,896 | 44,744 | 31,279 |
| **R8** | 2,130,606 | 4,300,098 | 4,631,187 | 304,792 | 170,896 | 46,092 | 32,363 |
| **R9** | 2,130,101 | 4,286,675 | 4,616,962 | 355,259 | 170,951 | 54,977 | 37,628 |
| **R10** | 2,128,444 | 4,284,097 | 4,612,778 | 356,868 | 170,995 | 55,543 | 37,843 |
| **R13** | 2,130,199 | 4,295,010 | 4,624,769 | 325,499 | 170,917 | 49,609 | 34,530 |

---

## 19. Disagreement Taxonomy (Bounded Diagnostic Sample)

### Category A: Case Variations
- S1: `Jodhars Chouraha, Gauravpath Ajmerrd Suwana, Bhilwara, Rajasthan` $\leftrightarrow$ S2: `JODHARS CHOURAHA, GAURAVPATH AJMERRD SUWANA, BHILWARA, Rajasthan` (Country: `India`)
- S1: `Jodhars Chouraha, Gauravpath Ajmerrd Suwana, Bhilwara, Rajasthan` $\leftrightarrow$ S2: `JODHARS CHOURAHA, GAURAVPATH AJMERRD SUWANA, BHILWARA, Rajasthan` (Country: `India`)
- S1: `19310 18th Avenue, Arlington, WA` $\leftrightarrow$ S2: `19310 18TH AVENUE, ARLINGTON, WA` (Country: `US`)
- S1: `Plot No.-8 (Khasra No.38) Gokul Restaurant, Chatikra Byepass Road, Mathura, Uttar Pradesh` $\leftrightarrow$ S2: `PLOT NO.-8 (KHASRA NO.38) GOKUL RESTAURANT, CHATIKRA BYEPASS ROAD, MATHURA, Uttar Pradesh` (Country: `India`)
- S1: `9386 5, Ripley, NY` $\leftrightarrow$ S2: `9386 5, RIPLEY, NY` (Country: `US`)

### Category E: Separator Variations
- S1: `5660 13600, Garland, UT` $\leftrightarrow$ S2: `5660. 13600, GARLAND, UT` (Country: `US`)
- S1: `5660 13600, Garland, UT` $\leftrightarrow$ S2: `5660. 13600, GARLAND, UT` (Country: `US`)
- S1: `1789 Hemphill Road, Waynesville, NC` $\leftrightarrow$ S2: `1789- HEMPHILL ROAD, WAYNESVILLE, NC` (Country: `US`)
- S1: `2492 Donegal Court, West Linn, OR` $\leftrightarrow$ S2: `2492- DONEGAL COURT, WEST LINN, OR` (Country: `US`)
- S1: `12698 Hamner Acres Road, Northport, AL` $\leftrightarrow$ S2: `12698- Hamner Acres Road, NORTHPORT, AL` (Country: `US`)

### Category I: Persistent Substantive Address Disagreements
- S1: `Jodhars Chouraha, Gauravpath Ajmerrd Suwana, Bhilwara, Rajasthan` $\leftrightarrow$ S2: `Rajasthan, JODHARS CHOURAHA, BHILWARA, GAURAVPATH AJMERRD SUWANA, BHILWARA` (Country: `India`)
- S1: `C/O Kanija Bano, Faizabad Khandasa, Milkipur, Faizabad, Uttar Pradesh` $\leftrightarrow$ S2: `C/O KANIJA BANO, FAIZABAD KHANDASA, MILKIPUR, Uttar Pradesh` (Country: `India`)
- S1: `C/O Kanija Bano, Faizabad Khandasa, Milkipur, Faizabad, Uttar Pradesh` $\leftrightarrow$ S2: `C/O KANIJA BANO, FAIZABAD KHANDASA, MILKIPUR, Uttar Pradesh` (Country: `India`)
- S1: `C/O Kanija Bano, Faizabad Khandasa, Milkipur, Faizabad, Uttar Pradesh` $\leftrightarrow$ S2: `C/O KANIJA BANO, FAIZABAD KHANDASA, MILKIPUR, Uttar Pradesh` (Country: `India`)
- S1: `19310 18th Avenue, Arlington, WA` $\leftrightarrow$ S2: `19310 18TH AVENUE, WA, ARLINGTON` (Country: `US`)

---

## 20. Representation Trade-Off Table

| Representation | S2 Changed (%) | S2 Distinct Space Red (%) | S1 $\to$ S2 GT Agree (%) | S1 $\to$ S3 GT Agree (%) | S2 P95 Freq | S2 P99 Freq | S2 Max Freq |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0.0% | -0.0% | 0.0001% | 4.3113% | 2.0 | 3.0 | 18 |
| **R1** (TRIM) | 0.0% | -0.0% | 0.0001% | 4.3113% | 2.0 | 3.0 | 18 |
| **R2** (CASEFOLD) | 96.6439% | -0.842% | 10.3665% | 4.3192% | 2.0 | 3.0 | 19 |
| **R3** (NFC) | 0.0% | -0.0% | 0.0001% | 4.3113% | 2.0 | 3.0 | 18 |
| **R4** (NFKC) | 0.0005% | -0.0% | 0.0001% | 4.3113% | 2.0 | 3.0 | 18 |
| **R5** (TRIM + CASEFOLD) | 96.6439% | -0.842% | 10.3665% | 4.3192% | 2.0 | 3.0 | 19 |
| **R6** (R5 + NFC) | 96.6439% | -0.842% | 10.3665% | 4.3192% | 2.0 | 3.0 | 19 |
| **R7** (R5 + NFKC) | 96.6439% | -0.842% | 10.3665% | 4.3192% | 2.0 | 3.0 | 19 |
| **R8** (R5 + WHITESPACE COLLAPSE) | 96.6439% | -0.8568% | 10.7179% | 4.3192% | 2.0 | 3.0 | 19 |
| **R9** (PUNCTUATION-INSENSITIVE) | 96.6439% | -1.1663% | 12.5265% | 4.3208% | 2.0 | 3.0 | 19 |
| **R10** (COMPACT) | 96.6439% | -1.2258% | 12.5795% | 4.3209% | 2.0 | 3.0 | 19 |
| **R11** (DIACRITIC DIAGNOSTIC) | 8.5499% | -0.0002% | 0.0001% | 4.3113% | 2.0 | 3.0 | 18 |
| **R12** (SEPARATOR-CANONICAL) | 96.6439% | -0.8575% | 10.7186% | 4.3192% | 2.0 | 3.0 | 19 |
| **R13** (SEPARATOR-NORMALIZED) | 96.6439% | -0.9741% | 11.4561% | 4.3197% | 2.0 | 3.0 | 19 |

---

## 21. Limitations

1. **Exact Character Matching Only**: Addresses possess complex hierarchical components (street, suite, city, state, postal code) where exact character matching captures only a fraction of semantically equivalent addresses.
2. **Missing Addresses**: Exactly 0 S1 (0.0%), 168,967 S2 (3.3561%), and 175,916 S3 (3.3282%) records lack address data entirely and require alternative entity resolution features.
3. **No Imputation**: No external geocoding or address repair was performed in adherence to audit boundaries.

---

## 22. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
| `PASS_01_raw_sha256_pre_verified` | Deterministic validation of 01 raw sha256 pre verified | **PASS** |
| `PASS_02_expected_row_counts_verified` | Deterministic validation of 02 expected row counts verified | **PASS** |
| `PASS_03_required_schema_verified` | Deterministic validation of 03 required schema verified | **PASS** |
| `PASS_04_address_missingness_reconciled` | Deterministic validation of 04 address missingness reconciled | **PASS** |
| `PASS_05_raw_distinct_accounting_reconciled` | Deterministic validation of 05 raw distinct accounting reconciled | **PASS** |
| `PASS_06_representation_definitions_validated` | Deterministic validation of 06 representation definitions validated | **PASS** |
| `PASS_07_representation_changed_accounting_reconciled` | Deterministic validation of 07 representation changed accounting reconciled | **PASS** |
| `PASS_08_representation_distinct_accounting_reconciled` | Deterministic validation of 08 representation distinct accounting reconciled | **PASS** |
| `PASS_09_representation_frequency_reconciled` | Deterministic validation of 09 representation frequency reconciled | **PASS** |
| `PASS_10_collision_percentiles_reconciled` | Deterministic validation of 10 collision percentiles reconciled | **PASS** |
| `PASS_11_gt_s1_s2_cardinality_reconciled` | Deterministic validation of 11 gt s1 s2 cardinality reconciled | **PASS** |
| `PASS_12_gt_s1_s3_cardinality_reconciled` | Deterministic validation of 12 gt s1 s3 cardinality reconciled | **PASS** |
| `PASS_13_positive_link_agreement_reconciled` | Deterministic validation of 13 positive link agreement reconciled | **PASS** |
| `PASS_14_transformation_recovery_reconciled` | Deterministic validation of 14 transformation recovery reconciled | **PASS** |
| `PASS_15_missing_address_gt_reconciled` | Deterministic validation of 15 missing address gt reconciled | **PASS** |
| `PASS_16_country_breakdown_reconciled` | Deterministic validation of 16 country breakdown reconciled | **PASS** |
| `PASS_17_unicode_script_breakdown_reconciled` | Deterministic validation of 17 unicode script breakdown reconciled | **PASS** |
| `PASS_18_cross_source_overlap_reconciled` | Deterministic validation of 18 cross source overlap reconciled | **PASS** |
| `PASS_19_representative_examples_valid` | Deterministic validation of 19 representative examples valid | **PASS** |
| `PASS_20_raw_sha256_post_verified` | Deterministic validation of 20 raw sha256 post verified | **PASS** |

---

## 23. Performance & Execution Profiling

| Audit Step | Runtime (Seconds) | Percentage of Total |
| :--- | :---: | :---: |
| **Step 0 (Initialization & Schema/Hash)** | 2.19 s | 0.4% |
| **Step 1 (Raw Address Baseline)** | 7.80 s | 1.4% |
| **Step 2 (Structural Audit)** | 19.53 s | 3.6% |
| **Step 3 (Numeric Structure)** | 15.23 s | 2.8% |
| **Step 4 (Representation Ladder / Effects)** | 132.73 s | 24.3% |
| **Step 5 (GT Agreement)** | 118.53 s | 21.7% |
| **Step 6 (Recovery Order)** | 57.63 s | 10.5% |
| **Step 7 (Missing-Address GT)** | 3.22 s | 0.6% |
| **Step 8 (Country Breakdown)** | 9.42 s | 1.7% |
| **Step 9 (Unicode / Script)** | 33.11 s | 6.1% |
| **Step 10 (Length / Structure)** | 10.17 s | 1.9% |
| **Step 11 (Cross-Source Overlap)** | 68.74 s | 12.6% |
| **Step 12 (Collision / High Frequency)** | 17.29 s | 3.2% |
| **Step 13 (Disagreement Taxonomy)** | 47.87 s | 8.7% |
| **Step 14 (Figures)** | 1.69 s | 0.3% |
| **Step 15 (Quality Gates)** | 2.03 s | 0.4% |
| **TOTAL EXECUTION TIME** | **547.20 s** | **100.0%** |

---

## 24. Scope Compliance Confirmation

- Raw TSV files remain bit-exact (verified via pre- and post-execution SHA-256).
- No permanent normalized columns, Parquet datasets, or derived datasets created.
- No candidate generation, blocking, fuzzy matching, or ML performed.

---
*End of Phase 1.6 Address Representation Audit Report.*
