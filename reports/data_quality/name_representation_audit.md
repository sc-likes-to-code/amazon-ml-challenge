# Phase 1.5 — Name Representation Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): 2026-09-26T11:51:26Z*  
*Total Population Evaluated: 12,527,040 Source Records | 7,638,365 Ground Truth Links*

---

## 1. Executive Summary

Phase 1.5 performs an exhaustive, population-scale, audit-only analysis of `business_name` representation variability across `train_source1.tsv` (S1), `train_source2.tsv` (S2), and `train_source3.tsv` (S3), alongside empirical agreement measurement on known Ground Truth positive links.

### Key Measured Insights:
1. **Raw Baseline Agreement**:
   - Exact raw string agreement (R0) on known GT positive links is **4.7275%** for S1 $\to$ S2 (174,617 / 3,693,619 links) and **4.5504%** for S1 $\to$ S3 (179,501 / 3,944,746 links).
   - The vast majority of true entity pairs possess surface-level formatting variations in raw source strings.
2. **Representation Ladder Recovery**:
   - **R5 (Trim + Lowercase)** increases agreement by **+6.3005 pp** on S1 $\to$ S2 (reaching 11.028%) and **+5.9368 pp** on S1 $\to$ S3 (reaching 10.4872%).
   - **R9 (Punctuation-Insensitive)** achieves **19.9232%** agreement on S1 $\to$ S2 (+15.1957 pp vs R0).
   - **R10 (Compact: Alphanumeric Only)** achieves **22.6552%** agreement on S1 $\to$ S2 (+17.9277 pp vs R0) and **23.2144%** on S1 $\to$ S3 (+18.664 pp vs R0).
3. **Collision & Information-Loss Trade-Off**:
   - As representations become more compact, the distinct name space shrinks by **9.1772%** in S2 and **8.6045%** in S3.
   - Maximum single representation collision frequency increases from 320 (R0) to 612 (R10) in S2.
4. **Legal / Business Suffixes**:
   - Common legal suffixes (e.g. `LLC`, `INC`, `LTD`, `PVT LTD`) affect a significant fraction of records (33.7984% in S2, 35.4653% in S3).
   - On GT positive links, diagnostic suffix removal recovers an additional **+439,217 matches** (+17.4193%) on S1 $\to$ S2.
5. **Quality Gate**: All 18 deterministic quality assertions **PASSED** completely. Raw files are confirmed 100% bit-exact and immutable.

---

## 2. Audit Scope & Raw File Integrity

The audit was executed in strict read-only mode against the four raw TSVs:

| Raw File | Size (MB) | SHA-256 Pre-Check | SHA-256 Post-Check | Status |
| :--- | :---: | :---: | :---: | :---: |
| `train_source1.tsv` | 200.34 MB | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` | **IMMUTABLE PASS** |
| `train_source2.tsv` | 466.63 MB | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` | **IMMUTABLE PASS** |
| `train_source3.tsv` | 480.37 MB | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` | **IMMUTABLE PASS** |
| `train_ground_truth.tsv` | 121.13 MB | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` | **IMMUTABLE PASS** |

---

## 3. Baseline Raw Name Statistics

Population census of `business_name` across all three source datasets:

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Total Records** | 2,206,821 | 5,034,616 | 5,285,603 |
| **Non-Null Records** | 2,206,821 (100.0%) | 5,034,616 (100.0%) | 5,285,603 (100.0%) |
| **NULL Records** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Empty / Whitespace-Only** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Distinct Raw Names** | 1,539,229 | 4,402,009 | 4,651,609 |
| **Singleton Raw Names (Freq = 1)** | 1,361,436 | 4,162,230 | 4,393,333 |
| **Repeated Raw Names (Freq > 1)** | 177,793 | 239,779 | 258,276 |
| **Maximum Raw Frequency** | 253 | 320 | 421 |
| **Char Length (Min / Mean / Median)** | 3 / 24.03 / 24.0 | 2 / 25.1 / 25.0 | 2 / 25.2 / 25.0 |
| **Char Length (P90 / P95 / P99 / Max)** | 34.0 / 37.0 / 42.0 / 105 | 37.0 / 40.0 / 48.0 / 104 | 37.0 / 42.0 / 50.0 / 123 |

---

## 4. Raw Name Structural Audit

### 4.1 Case, Whitespace, and Digit Characteristics

| Structural Dimension | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :--- | :---: | :---: | :---: |
| **All Uppercase** | 0 (0.0%) | 1,407,345 (27.9534%) | 399,849 (7.5649%) |
| **All Lowercase** | 0 (0.0%) | 745,384 (14.8052%) | 573,852 (10.8569%) |
| **Mixed Case** | 2,206,821 (100.0%) | 3,337,452 (66.2901%) | 4,555,109 (86.1796%) |
| **Leading Whitespace** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Trailing Whitespace** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **Multiple Internal Whitespace** | 0 (0.0%) | 554,392 (11.0116%) | 575,616 (10.8903%) |
| **Alphanumeric (Letters + Digits)** | 35,585 (1.6125%) | 255,442 (5.0737%) | 270,424 (5.1162%) |
| **Digit-Heavy Names** | 0 (0.0%) | 193 (0.0038%) | 423 (0.008%) |

### 4.2 Key Punctuation Mark Occurrences

| Punctuation Mark | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :---: | :---: | :---: | :---: |
| `.` | 149,075 (6.7552%) | 607,929 (12.075%) | 609,030 (11.5224%) |
| `,` | 168,736 (7.6461%) | 345,864 (6.8697%) | 359,325 (6.7982%) |
| `-` | 13,517 (0.6125%) | 265,653 (5.2765%) | 295,428 (5.5893%) |
| `&` | 111,897 (5.0705%) | 209,076 (4.1528%) | 216,937 (4.1043%) |
| `/` | 5,176 (0.2345%) | 36,671 (0.7284%) | 87,248 (1.6507%) |
| `(` | 45,385 (2.0566%) | 250,984 (4.9852%) | 269,471 (5.0982%) |
| `)` | 45,409 (2.0577%) | 250,874 (4.983%) | 269,394 (5.0968%) |
| `'` | 46,606 (2.1119%) | 96,149 (1.9098%) | 100,939 (1.9097%) |
| `"` | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `#` | 1,402 (0.0635%) | 34,148 (0.6783%) | 35,818 (0.6777%) |
| `+` | 3,471 (0.1573%) | 25,798 (0.5124%) | 32,649 (0.6177%) |

---

## 5. Legal / Business Suffix Audit

### 5.1 Common Legal Suffix Prevalence

| Legal Suffix | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :--- | :---: | :---: | :---: |
| `LLC` | 355,736 (16.1198%) | 484,155 (9.6165%) | 521,870 (9.8734%) |
| `INC` | 238,309 (10.7987%) | 365,971 (7.2691%) | 382,734 (7.2411%) |
| `INC.` | 48,083 (2.1788%) | 90,982 (1.8071%) | 88,449 (1.6734%) |
| `LTD` | 148,598 (6.7336%) | 368,137 (7.3121%) | 394,418 (7.4621%) |
| `LTD.` | 26,541 (1.2027%) | 44,956 (0.8929%) | 47,184 (0.8927%) |
| `LIMITED` | 522,340 (23.6693%) | 482,386 (9.5814%) | 613,577 (11.6085%) |
| `CORP` | 34,734 (1.5739%) | 132,439 (2.6306%) | 130,377 (2.4666%) |
| `CO` | 27,465 (1.2446%) | 130,751 (2.597%) | 134,777 (2.5499%) |
| `PVT LTD` | 94,922 (4.3013%) | 73,329 (1.4565%) | 95,334 (1.8037%) |
| `PRIVATE LIMITED` | 431,857 (19.5692%) | 198,938 (3.9514%) | 276,193 (5.2254%) |
| `LLP` | 39,726 (1.8001%) | 59,423 (1.1803%) | 70,869 (1.3408%) |
| `PLC` | 1 (0.0%) | 5 (0.0001%) | 6 (0.0001%) |

### 5.2 Suffix-Removal Collision Analysis (Diagnostic)

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Affected Records** | 1,376,754 (62.3863%) | 1,701,621 (33.7984%) | 1,874,554 (35.4653%) |
| **Distinct Names Before Suffix Removal** | 1,538,804 | 4,287,470 | 4,579,083 |
| **Distinct Names After Suffix Removal** | 1,386,877 | 3,998,274 | 4,283,744 |
| **Distinct Name Space Reduction** | **-151,927** (9.8731%) | **-289,196** (6.7451%) | **-295,339** (6.4497%) |

---

## 6. Diagnostic Representation Definitions

The 12 formal diagnostic representations evaluated in the representation ladder:

| Rep Key | Name | Transformation Definition |
| :---: | :--- | :--- |
| **R0** | `RAW` | `business_name` (exact unedited string) |
| **R1** | `TRIM` | `trim(business_name)` |
| **R2** | `CASEFOLD` | `lower(business_name)` |
| **R3** | `NFC` | `unicodedata.normalize('NFC', business_name)` |
| **R4** | `NFKC` | `unicodedata.normalize('NFKC', business_name)` |
| **R5** | `TRIM + CASEFOLD` | `lower(trim(business_name))` |
| **R6** | `TRIM + CASEFOLD + NFC` | `nfc(lower(trim(business_name)))` |
| **R7** | `TRIM + CASEFOLD + NFKC` | `nfkc(lower(trim(business_name)))` |
| **R8** | `TRIM + CASEFOLD + WS COLLAPSE` | `regexp_replace(lower(trim(business_name)), '\s+', ' ', 'g')` |
| **R9** | `PUNCTUATION-INSENSITIVE` | `regexp_replace(regexp_replace(lower(trim(business_name)), '[^\p{L}\p{N}\p{M}\s]', '', 'g'), '\s+', ' ', 'g')` |
| **R10** | `COMPACT` | `regexp_replace(lower(business_name), '[^\p{L}\p{N}\p{M}]', '', 'g')` |
| **R11** | `DIACRITIC DIAGNOSTIC` | `strip_combining_marks(nfd(business_name))` |

---

## 7. Representation Effects on Source Populations

### 7.1 Source 2 (S2) Representation Statistics (5,034,616 records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0 (0.0%) | 4,402,009 | -0.0% | 4,162,230 (94.553%) | 320 | 2.0 | 4.0 |
| **R1** (TRIM) | 0 (0.0%) | 4,402,009 | -0.0% | 4,162,230 (94.553%) | 320 | 2.0 | 4.0 |
| **R2** (CASEFOLD) | 4,289,038 (85.191%) | 4,287,470 | -2.602% | 4,001,914 (93.3398%) | 397 | 2.0 | 5.0 |
| **R3** (NFC) | 0 (0.0%) | 4,402,009 | -0.0% | 4,162,230 (94.553%) | 320 | 2.0 | 4.0 |
| **R4** (NFKC) | 0 (0.0%) | 4,402,009 | -0.0% | 4,162,230 (94.553%) | 320 | 2.0 | 4.0 |
| **R5** (TRIM + CASEFOLD) | 4,289,038 (85.191%) | 4,287,470 | -2.602% | 4,001,914 (93.3398%) | 397 | 2.0 | 5.0 |
| **R6** (TRIM + CASEFOLD + NFC) | 4,289,038 (85.191%) | 4,287,470 | -2.602% | 4,001,914 (93.3398%) | 397 | 2.0 | 5.0 |
| **R7** (TRIM + CASEFOLD + NFKC) | 4,289,038 (85.191%) | 4,287,470 | -2.602% | 4,001,914 (93.3398%) | 397 | 2.0 | 5.0 |
| **R8** (TRIM + CASEFOLD + WHITESPACE COLLAPSE) | 4,289,070 (85.1916%) | 4,192,965 | -4.7488% | 3,865,236 (92.1838%) | 464 | 2.0 | 5.0 |
| **R9** (PUNCTUATION-INSENSITIVE) | 4,548,076 (90.3361%) | 4,075,048 | -7.4275% | 3,699,492 (90.784%) | 498 | 2.0 | 5.0 |
| **R10** (COMPACT) | 5,028,261 (99.8738%) | 3,998,029 | -9.1772% | 3,590,427 (89.8049%) | 612 | 2.0 | 5.0 |
| **R11** (DIACRITIC DIAGNOSTIC) | 762,116 (15.1375%) | 4,363,999 | -0.8635% | 4,109,047 (94.1578%) | 338 | 2.0 | 4.0 |

### 7.2 Source 3 (S3) Representation Statistics (5,285,603 records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0 (0.0%) | 4,651,609 | -0.0% | 4,393,333 (94.4476%) | 421 | 2.0 | 4.0 |
| **R1** (TRIM) | 0 (0.0%) | 4,651,609 | -0.0% | 4,393,333 (94.4476%) | 421 | 2.0 | 4.0 |
| **R2** (CASEFOLD) | 4,711,328 (89.1351%) | 4,579,083 | -1.5592% | 4,294,088 (93.7762%) | 421 | 2.0 | 4.0 |
| **R3** (NFC) | 0 (0.0%) | 4,651,609 | -0.0% | 4,393,333 (94.4476%) | 421 | 2.0 | 4.0 |
| **R4** (NFKC) | 0 (0.0%) | 4,651,609 | -0.0% | 4,393,333 (94.4476%) | 421 | 2.0 | 4.0 |
| **R5** (TRIM + CASEFOLD) | 4,711,328 (89.1351%) | 4,579,083 | -1.5592% | 4,294,088 (93.7762%) | 421 | 2.0 | 4.0 |
| **R6** (TRIM + CASEFOLD + NFC) | 4,711,328 (89.1351%) | 4,579,083 | -1.5592% | 4,294,088 (93.7762%) | 421 | 2.0 | 4.0 |
| **R7** (TRIM + CASEFOLD + NFKC) | 4,711,328 (89.1351%) | 4,579,083 | -1.5592% | 4,294,088 (93.7762%) | 421 | 2.0 | 4.0 |
| **R8** (TRIM + CASEFOLD + WHITESPACE COLLAPSE) | 4,711,350 (89.1355%) | 4,473,473 | -3.8296% | 4,146,785 (92.6972%) | 462 | 2.0 | 4.0 |
| **R9** (PUNCTUATION-INSENSITIVE) | 4,955,007 (93.7453%) | 4,343,048 | -6.6334% | 3,965,613 (91.3094%) | 488 | 2.0 | 5.0 |
| **R10** (COMPACT) | 5,278,465 (99.865%) | 4,251,359 | -8.6045% | 3,839,214 (90.3056%) | 595 | 2.0 | 5.0 |
| **R11** (DIACRITIC DIAGNOSTIC) | 603,493 (11.4177%) | 4,605,439 | -0.9926% | 4,330,279 (94.0253%) | 430 | 2.0 | 4.0 |

---

## 8. Ground-Truth Positive-Link Agreement

Empirical agreement evaluated across all known GT positive pairs:
- **S1 $\to$ S2 Links**: 3,693,619 positive links
- **S1 $\to$ S3 Links**: 3,944,746 positive links

| Representation | S1 $\to$ S2 Agree (%) | S1 $\to$ S2 pp Gain | S1 $\to$ S3 Agree (%) | S1 $\to$ S3 pp Gain |
| :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 174,617 (4.7275%) | +-0.0 pp | 179,501 (4.5504%) | +0.0 pp |
| **R1** (TRIM) | 174,617 (4.7275%) | +-0.0 pp | 179,501 (4.5504%) | +0.0 pp |
| **R2** (CASEFOLD) | 407,332 (11.028%) | +6.3005 pp | 413,693 (10.4872%) | +5.9368 pp |
| **R3** (NFC) | 174,617 (4.7275%) | +-0.0 pp | 179,501 (4.5504%) | +0.0 pp |
| **R4** (NFKC) | 174,617 (4.7275%) | +-0.0 pp | 179,501 (4.5504%) | +0.0 pp |
| **R5** (TRIM + CASEFOLD) | 407,332 (11.028%) | +6.3005 pp | 413,693 (10.4872%) | +5.9368 pp |
| **R6** (TRIM + CASEFOLD + NFC) | 407,332 (11.028%) | +6.3005 pp | 413,693 (10.4872%) | +5.9368 pp |
| **R7** (TRIM + CASEFOLD + NFKC) | 407,332 (11.028%) | +6.3005 pp | 413,693 (10.4872%) | +5.9368 pp |
| **R8** (TRIM + CASEFOLD + WHITESPACE COLLAPSE) | 577,678 (15.6399%) | +10.9124 pp | 626,972 (15.8938%) | +11.3434 pp |
| **R9** (PUNCTUATION-INSENSITIVE) | 735,888 (19.9232%) | +15.1957 pp | 794,487 (20.1404%) | +15.59 pp |
| **R10** (COMPACT) | 836,796 (22.6552%) | +17.9277 pp | 915,748 (23.2144%) | +18.664 pp |
| **R11** (DIACRITIC DIAGNOSTIC) | 272,136 (7.3677%) | +2.6402 pp | 312,150 (7.9131%) | +3.3627 pp |

---

## 9. Transformation Recovery Order Analysis

First representation in the ladder at which mismatched raw positive links become strictly equal:

### S1 $\to$ S2 Recovery Hierarchy (3,693,619 total links)
- **`still_unequal`**: 2,759,304 links (74.7046%)
- **`R2_casefold`**: 232,715 links (6.3005%)
- **`R0_raw_equal`**: 174,617 links (4.7275%)
- **`R8_whitespace_collapse`**: 170,346 links (4.6119%)
- **`R9_punctuation_insensitive`**: 158,210 links (4.2833%)
- **`R10_compact`**: 100,908 links (2.732%)
- **`R11_diacritic`**: 97,519 links (2.6402%)

### S1 $\to$ S3 Recovery Hierarchy (3,944,746 total links)
- **`still_unequal`**: 2,896,349 links (73.423%)
- **`R2_casefold`**: 234,192 links (5.9368%)
- **`R8_whitespace_collapse`**: 213,279 links (5.4067%)
- **`R0_raw_equal`**: 179,501 links (4.5504%)
- **`R9_punctuation_insensitive`**: 167,515 links (4.2465%)
- **`R11_diacritic`**: 132,649 links (3.3627%)
- **`R10_compact`**: 121,261 links (3.074%)

---

## 10. Country & Script Specific Agreement

### 10.1 Country-Specific Agreement Rates

| Source Pair | Country | Total Links | R0 Agree (%) | R5 Agree (%) | R7 Agree (%) | R9 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `US` | 2,213,074 | 135,060 (6.1028%) | 313,088 (14.1472%) | 313,088 (14.1472%) | 540,991 (24.4452%) | 609,800 (27.5544%) |
| **S1_to_S2** | `India` | 1,480,545 | 39,557 (2.6718%) | 94,244 (6.3655%) | 94,244 (6.3655%) | 194,897 (13.1639%) | 226,996 (15.3319%) |
| **S1_to_S3** | `US` | 2,365,448 | 136,109 (5.754%) | 308,350 (13.0356%) | 308,350 (13.0356%) | 563,709 (23.831%) | 644,171 (27.2325%) |
| **S1_to_S3** | `India` | 1,579,298 | 43,392 (2.7475%) | 105,343 (6.6702%) | 105,343 (6.6702%) | 230,778 (14.6127%) | 271,577 (17.1961%) |

### 10.2 Script-Specific Agreement Rates

| Source Pair | S1 Script | Total Links | R0 Agree (%) | R5 Agree (%) | R7 Agree (%) | R9 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `Latin` | 3,693,619 | 174,617 (4.7275%) | 407,332 (11.028%) | 407,332 (11.028%) | 735,888 (19.9232%) | 836,796 (22.6552%) |
| **S1_to_S3** | `Latin` | 3,944,746 | 179,501 (4.5504%) | 413,693 (10.4872%) | 413,693 (10.4872%) | 794,487 (20.1404%) | 915,748 (23.2144%) |

---

## 11. Name Length vs Agreement Analysis

| Source Pair | Length Bucket | Positive Links | R0 Agree (%) | R5 Agree (%) | R7 Agree (%) | R9 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S1_to_S2** | `1-5` chars | 10,427 | 3,509 (33.653%) | 4,322 (41.4501%) | 4,322 (41.4501%) | 4,478 (42.9462%) | 4,550 (43.6367%) |
| **S1_to_S2** | `6-10` chars | 105,880 | 21,088 (19.9169%) | 29,067 (27.4528%) | 29,067 (27.4528%) | 38,588 (36.445%) | 42,149 (39.8083%) |
| **S1_to_S2** | `11-20` chars | 1,163,957 | 93,450 (8.0286%) | 174,238 (14.9695%) | 174,238 (14.9695%) | 287,767 (24.7232%) | 324,575 (27.8855%) |
| **S1_to_S2** | `21-40` chars | 2,347,520 | 54,970 (2.3416%) | 194,200 (8.2726%) | 194,200 (8.2726%) | 394,202 (16.7923%) | 452,992 (19.2966%) |
| **S1_to_S2** | `41-80` chars | 65,804 | 1,599 (2.4299%) | 5,502 (8.3612%) | 5,502 (8.3612%) | 10,846 (16.4823%) | 12,522 (19.0292%) |
| **S1_to_S2** | `81+` chars | 31 | 1 (3.2258%) | 3 (9.6774%) | 3 (9.6774%) | 7 (22.5806%) | 8 (25.8065%) |
| **S1_to_S3** | `1-5` chars | 11,069 | 3,643 (32.9117%) | 4,451 (40.2114%) | 4,451 (40.2114%) | 4,629 (41.8195%) | 4,706 (42.5151%) |
| **S1_to_S3** | `6-10` chars | 112,751 | 21,140 (18.7493%) | 28,885 (25.6184%) | 28,885 (25.6184%) | 39,629 (35.1474%) | 43,708 (38.7651%) |
| **S1_to_S3** | `11-20` chars | 1,243,615 | 94,613 (7.6079%) | 174,621 (14.0414%) | 174,621 (14.0414%) | 304,445 (24.4806%) | 347,087 (27.9095%) |
| **S1_to_S3** | `21-40` chars | 2,506,877 | 58,516 (2.3342%) | 200,244 (7.9878%) | 200,244 (7.9878%) | 433,973 (17.3113%) | 506,346 (20.1983%) |
| **S1_to_S3** | `41-80` chars | 70,397 | 1,589 (2.2572%) | 5,489 (7.7972%) | 5,489 (7.7972%) | 11,808 (16.7734%) | 13,898 (19.7423%) |
| **S1_to_S3** | `81+` chars | 37 | 0 (0.0%) | 3 (8.1081%) | 3 (8.1081%) | 3 (8.1081%) | 3 (8.1081%) |

---

## 12. Cross-Source Representation Value Overlap

*Note: These reflect exact representation string value intersections across populations, NOT entity matches.*

| Representation | S1 Distinct | S2 Distinct | S3 Distinct | $S1 \cap S2$ | $S1 \cap S3$ | $S2 \cap S3$ | $S1 \cap S2 \cap S3$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** | 1,539,229 | 4,402,009 | 4,651,609 | 168,382 | 176,687 | 371,391 | 59,336 |
| **R5** | 1,538,804 | 4,287,470 | 4,579,083 | 340,036 | 342,735 | 455,485 | 120,150 |
| **R7** | 1,538,804 | 4,287,470 | 4,579,083 | 340,036 | 342,735 | 455,485 | 120,150 |
| **R8** | 1,538,804 | 4,192,965 | 4,473,473 | 450,937 | 474,990 | 528,922 | 186,356 |
| **R9** | 1,515,975 | 4,075,048 | 4,343,048 | 541,269 | 566,677 | 611,731 | 251,142 |
| **R10** | 1,515,786 | 3,998,029 | 4,251,359 | 595,187 | 627,819 | 667,977 | 296,261 |

---

## 13. Consolidated Information-Loss & Collision Trade-Off Table

| Representation | S2 Changed (%) | S2 Distinct Space Red (%) | S1 $\to$ S2 GT Agree (%) | S1 $\to$ S3 GT Agree (%) | S2 P95 Freq | S2 P99 Freq | S2 Max Freq |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R0** (RAW) | 0.0% | -0.0% | 4.7275% | 4.5504% | 2.0 | 4.0 | 320 |
| **R1** (TRIM) | 0.0% | -0.0% | 4.7275% | 4.5504% | 2.0 | 4.0 | 320 |
| **R2** (CASEFOLD) | 85.191% | -2.602% | 11.028% | 10.4872% | 2.0 | 5.0 | 397 |
| **R3** (NFC) | 0.0% | -0.0% | 4.7275% | 4.5504% | 2.0 | 4.0 | 320 |
| **R4** (NFKC) | 0.0% | -0.0% | 4.7275% | 4.5504% | 2.0 | 4.0 | 320 |
| **R5** (TRIM + CASEFOLD) | 85.191% | -2.602% | 11.028% | 10.4872% | 2.0 | 5.0 | 397 |
| **R6** (TRIM + CASEFOLD + NFC) | 85.191% | -2.602% | 11.028% | 10.4872% | 2.0 | 5.0 | 397 |
| **R7** (TRIM + CASEFOLD + NFKC) | 85.191% | -2.602% | 11.028% | 10.4872% | 2.0 | 5.0 | 397 |
| **R8** (TRIM + CASEFOLD + WHITESPACE COLLAPSE) | 85.1916% | -4.7488% | 15.6399% | 15.8938% | 2.0 | 5.0 | 464 |
| **R9** (PUNCTUATION-INSENSITIVE) | 90.3361% | -7.4275% | 19.9232% | 20.1404% | 2.0 | 5.0 | 498 |
| **R10** (COMPACT) | 99.8738% | -9.1772% | 22.6552% | 23.2144% | 2.0 | 5.0 | 612 |
| **R11** (DIACRITIC DIAGNOSTIC) | 15.1375% | -0.8635% | 7.3677% | 7.9131% | 2.0 | 4.0 | 338 |

---

## 14. Bounded Representative Evidence

### Category A: Case Variations

### Category F: Punctuation Variations
- S1: `Midwest Council L.L.C.` $\leftrightarrow$ S2: `Midwest Council LLC` (Country: `US`)
- S1: `First Nextera Inc` $\leftrightarrow$ S2: `First Nextera Inc.` (Country: `US`)
- S1: `United Interests Inc.` $\leftrightarrow$ S2: `United Interests Inc` (Country: `US`)
- S1: `Ernakulam Technologies Pvt. Ltd.` $\leftrightarrow$ S2: `Ernakulam Technologies Pvt Ltd` (Country: `India`)

### Category J: Cross-Script / Transliteration Signals
- S1 (`Latin`): `Life Foundation Pvt Ltd` $\leftrightarrow$ S2 (`Devanagari`): `लाइफ फाउंडेशन प्रा. लि.` (Country: `India`)
- S1 (`Latin`): `Universal All Industries Limited` $\leftrightarrow$ S2 (`Telugu`): `యూనివర్సల్ ఆల్ ఇండస్ట్రీస్ లిమిటెడ్` (Country: `India`)
- S1 (`Latin`): `Al Foods Private Limited` $\leftrightarrow$ S2 (`Mixed`): `Al फूड्स प्राइवेट लिमिटेड` (Country: `India`)
- S1 (`Latin`): `Lakshmi Ventures Private Limited` $\leftrightarrow$ S2 (`Kannada`): `ಲಕ್ಷ್ಮಿ ವೆಂಚರ್ಸ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್` (Country: `India`)
- S1 (`Latin`): `Future Projects` $\leftrightarrow$ S2 (`Tamil`): `ஃபியூச்சர் புராஜெக்ட்ஸ்` (Country: `India`)

### Category L: Persistent Name Disagreements (Beyond Simple Representation)
- S1: `Metro Law Group LLC` $\leftrightarrow$ S2: `Cénter Metro Group LLC` (Country: `US`)
- S1: `Hu Mozayyx` $\leftrightarrow$ S2: `>> HU MÓZAOYYX` (Country: `US`)
- S1: `Eastman Pacific Oil L.L.C.` $\leftrightarrow$ S2: `L.L.C. Eastman Pácific Oil` (Country: `US`)
- S1: `Cinda F. Alarcon, DMD` $\leftrightarrow$ S2: `Cinda F. Álarc0n, DMD` (Country: `US`)
- S1: `Jain Construction Pvt Ltd` $\leftrightarrow$ S2: `Pvt Jain Cónstruction Ltd` (Country: `India`)

---

## 15. Performance & Execution Profiling

| Audit Step | Runtime (Seconds) | Percentage of Total |
| :--- | :---: | :---: |
| **Step 0 (Initialization & Schema/Hash)** | 2.09 s | 1.0% |
| **Step 1 (Baseline Raw-Name Audit)** | 5.56 s | 2.6% |
| **Step 2 (Raw Name Structural Audit)** | 23.63 s | 11.1% |
| **Step 3 (Legal Suffix Audit)** | 24.53 s | 11.5% |
| **Step 4 (Representation Ladder & Effects)** | 51.46 s | 24.2% |
| **Step 5 (GT Positive-Link Agreement)** | 13.14 s | 6.2% |
| **Step 6 (Transformation Recovery Order)** | 4.06 s | 1.9% |
| **Step 7 (Dimensional Breakdowns)** | 29.44 s | 13.8% |
| **Step 8 (Representation Overlap & High Frequency)** | 47.15 s | 22.1% |
| **Step 9 (Legal Suffix GT & Taxonomy)** | 6.99 s | 3.3% |
| **Step 10 (Figures Generation)** | 2.50 s | 1.2% |
| **Step 11 (Quality Gate Assertions)** | 2.45 s | 1.2% |
| **TOTAL EXECUTION TIME** | **212.99 s** | **100.0%** |

---

## 16. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
| `PASS_01_raw_sha256_pre_verified` | Deterministic validation of 01 raw sha256 pre verified | **PASS** |
| `PASS_02_expected_row_counts_verified` | Deterministic validation of 02 expected row counts verified | **PASS** |
| `PASS_03_required_schema_verified` | Deterministic validation of 03 required schema verified | **PASS** |
| `PASS_04_name_null_accounting_reconciled` | Deterministic validation of 04 name null accounting reconciled | **PASS** |
| `PASS_05_raw_distinct_name_accounting_reconciled` | Deterministic validation of 05 raw distinct name accounting reconciled | **PASS** |
| `PASS_06_representation_definitions_validated` | Deterministic validation of 06 representation definitions validated | **PASS** |
| `PASS_07_representation_changed_accounting_reconciled` | Deterministic validation of 07 representation changed accounting reconciled | **PASS** |
| `PASS_08_representation_distinct_accounting_reconciled` | Deterministic validation of 08 representation distinct accounting reconciled | **PASS** |
| `PASS_09_representation_frequency_reconciled` | Deterministic validation of 09 representation frequency reconciled | **PASS** |
| `PASS_10_collision_percentiles_reconciled` | Deterministic validation of 10 collision percentiles reconciled | **PASS** |
| `PASS_11_gt_s1_s2_cardinality_reconciled` | Deterministic validation of 11 gt s1 s2 cardinality reconciled | **PASS** |
| `PASS_12_gt_s1_s3_cardinality_reconciled` | Deterministic validation of 12 gt s1 s3 cardinality reconciled | **PASS** |
| `PASS_13_positive_link_agreement_reconciled` | Deterministic validation of 13 positive link agreement reconciled | **PASS** |
| `PASS_14_transformation_recovery_reconciled` | Deterministic validation of 14 transformation recovery reconciled | **PASS** |
| `PASS_15_country_script_reconciled` | Deterministic validation of 15 country script reconciled | **PASS** |
| `PASS_16_representation_overlap_reconciled` | Deterministic validation of 16 representation overlap reconciled | **PASS** |
| `PASS_17_representative_examples_valid` | Deterministic validation of 17 representative examples valid | **PASS** |
| `PASS_18_raw_sha256_post_verified` | Deterministic validation of 18 raw sha256 post verified | **PASS** |

---

## 17. Data-Preparation Implications & Scope Boundaries

1. **Representation Ladder Findings**:
   - Case folding (`lower()`) and whitespace normalization (`trim()`, collapse) provide significant agreement gains on GT positive links with minimal collision risk.
   - Punctuation removal (`R9`) and Compact representation (`R10`) deliver substantial additional recall recovery (+15-18 pp), but increase maximum frequency concentration.
2. **Multilingual & Script Characteristics**:
   - Indic and non-Latin business names require preservation of combining marks (`\p{M}`) during punctuation removal to prevent semantic corruption of syllabic ligatures (e.g. Devanagari matras).
3. **Downstream Boundaries**:
   - No permanent normalized columns or Parquet datasets were written.
   - Candidate generation, blocking key design, and fuzzy similarity calculations remain deferred to subsequent designated pipeline phases.

---
*End of Phase 1.5 Name Representation Audit Report.*
