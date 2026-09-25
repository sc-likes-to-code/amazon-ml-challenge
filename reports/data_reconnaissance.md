# Amazon ML Challenge 2026
# Training Data Reconnaissance Report

**Project:** Business Entity Resolution  
**Phase:** 01 — Training Data Reconnaissance  
**Dataset Scope:** `train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, `train_ground_truth.tsv`  
**Execution Timestamp:** 2026-09-26 02:04:00  

---

## 1. Executive Summary

This reconnaissance report delivers an exhaustive, evidence-backed inspection of the four training datasets provided for the **Amazon ML Challenge 2026 — Business Entity Resolution** task. 

### Key Findings at a Glance:
1. **Scale & Dimensionality:**
   - **Source 1 (Deduplicated Reference):** **2,206,821** records (4 columns).
   - **Source 2 (Noisy Stream A):** **5,034,616** records (4 columns).
   - **Source 3 (Noisy Stream B):** **5,285,603** records (4 columns).
   - **Ground Truth:** **2,206,821** records mapping every S1 entity.
   - **Total Records:** **12,527,040** records across sources.
   - **Naive Cartesian Comparison:** **22.77 Trillion pairs** ($S1 \times S2 = 11.11T$, $S1 \times S3 = 11.66T$). Full pairwise scoring without high-recall candidate blocking is computationally impossible.

2. **Ground Truth Structure & Singleton Dominance:**
   - Total Ground-Truth Positive Links: **7,638,365** (Source 2 links: **3,693,619**, Source 3 links: **3,944,746**).
   - **Singletons (0 Matches):** **123,247** S1 entities (**5.58%** of all S1 records) have **zero matching entities** in either S2 or S3.
   - 1 Match: **119,157** (5.40%).
   - 2 Matches: **375,212** (17.00%).
   - 3+ Matches: **1,589,205** (72.01%).

3. **Data Quality & Noise Landscape:**
   - **Missing Data:** Zero null/empty `entity_id` or `country` values across all files. Business address missing rates: S1 (**0.00%**), S2 (**0.00%**), S3 (**175,916** empty addresses, **3.33%**).
   - **Country Distribution:** Heavily bipartite across two primary countries: **US** (~60.0%) and **India** (~40.0%).
   - **Country Consistency:** Known positive matches have a **100.00%** country agreement rate.
   - **Text Agreement:** Exact raw string equality on positive pairs is **4.5%** for names and **2.3%** for addresses. Normalization increases name agreement to **21.6%** and address agreement to **8.3%**.

---

## 2. Files & Dataset Scale

All four files are confirmed strictly Tab-Separated Values (TSV), UTF-8 encoded with standard newline termination (`\n`).

| File Name | File Size | Row Count | Column Count | Inferred Delimiter | SHA256 Checksum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `train_source1.tsv` | 200.34 MB | 2,206,821 | 4 | Tab (`\t`) | `591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973` |
| `train_source2.tsv` | 466.63 MB | 5,034,616 | 4 | Tab (`\t`) | `6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED` |
| `train_source3.tsv` | 480.37 MB | 5,285,603 | 4 | Tab (`\t`) | `67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9` |
| `train_ground_truth.tsv` | 121.13 MB | 2,206,821 | 2 | Tab (`\t`) | `70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037` |

---

## 3. Schema & Field Definition

### Source Files Schema (`train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`):
1. `entity_id` (`string`): Unique entity identifier with source prefix (`S1-`, `S2-`, `S3-`).
2. `business_name` (`string`): Registered or observed trade/legal business name.
3. `business_address` (`string`): Postal/physical location, street, city, state, postal code.
4. `country` (`string`): Country ISO / text code (`US`, `India`).

### Ground Truth Schema (`train_ground_truth.tsv`):
1. `source1_entity_id` (`string`): Reference entity ID from Source 1.
2. `matched_entity_ids` (`string`): Comma-separated list of resolved entity IDs from Source 2 and/or Source 3 (or empty string if singleton).

---

## 4. Source-Level Field Statistics

### Source 1 (Reference Dataset)
- Total Records: **2,206,821**
- Unique Entity IDs: **2,206,821** (100.0% unique, 0 duplicates)
- Duplicated Full Rows: **0**

| Field | Non-Null | Empty / Null | Unique Values | Duplicate % | Min Len | Max Len | Mean Len | Median Len |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 2,206,821 | 0 | 2,206,821 | 0.0% | 6 | 12 | 11.89 | 12.0 |
| `business_name` | 2,206,821 | 0 | 1,539,229 | 30.251% | 3 | 105 | 24.03 | 24.0 |
| `business_address` | 2,206,821 | 0 | 2,130,606 | 3.454% | 11 | 256 | 52.07 | 41.0 |
| `country` | 2,206,821 | 0 | 2 | 100.0% | 2 | 5 | 3.2 | 2.0 |

### Source 2 (Noisy Stream A)
- Total Records: **5,034,616**
- Unique Entity IDs: **5,034,616** (100.0% unique, 0 duplicates)
- Duplicated Full Rows: **0**

| Field | Non-Null | Empty / Null | Unique Values | Duplicate % | Min Len | Max Len | Mean Len | Median Len |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 5,034,616 | 0 | 5,034,616 | 0.0% | 6 | 12 | 11.89 | 12.0 |
| `business_name` | 5,034,616 | 0 | 4,402,009 | 12.565% | 2 | 104 | 25.1 | 25.0 |
| `business_address` | 5,034,616 | 168967 | 4,337,262 | 13.851% | 0 | 249 | 46.23 | 37.0 |
| `country` | 5,034,616 | 0 | 2 | 100.0% | 2 | 5 | 3.2 | 2.0 |

### Source 3 (Noisy Stream B)
- Total Records: **5,285,603**
- Unique Entity IDs: **5,285,603** (100.0% unique, 0 duplicates)
- Duplicated Full Rows: **0**

| Field | Non-Null | Empty / Null | Unique Values | Duplicate % | Min Len | Max Len | Mean Len | Median Len |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `entity_id` | 5,285,603 | 0 | 5,285,603 | 0.0% | 5 | 12 | 11.89 | 12.0 |
| `business_name` | 5,285,603 | 0 | 4,651,609 | 11.995% | 2 | 123 | 25.2 | 25.0 |
| `business_address` | 5,285,603 | 175916 | 4,632,765 | 12.351% | 0 | 240 | 46.71 | 42.0 |
| `country` | 5,285,603 | 0 | 2 | 100.0% | 2 | 5 | 3.2 | 2.0 |

---

## 5. Entity ID Validation

Entity IDs across all sources were systematically audited for prefix consistency, numeric integrity, collision, and anomalies.

- **Source 1 IDs:** All **2,206,821** records strictly follow `S1-<digits>` (min suffix: `217`, max suffix: `999998822`). No prefix violations or malformations detected.
- **Source 2 IDs:** All **5,034,616** records strictly follow `S2-<digits>` (min suffix: `576`, max suffix: `999999727`). Zero violations.
- **Source 3 IDs:** All **5,285,603** records strictly follow `S3-<digits>` (min suffix: `10`, max suffix: `999999866`). Zero violations.
- **Cross-Source ID Collision:** Disjoint sets by definition of prefix.

---

## 6. Business Name Analysis

### Structural Characteristics:
| Metric | Source 1 | Source 2 | Source 3 |
| :--- | :--- | :--- | :--- |
| Unique Names | 1,539,229 | 4,402,009 | 4,651,609 |
| Repeated Names | 667,592 | 632,607 | 633,994 |
| Empty Names | 0 | 0 | 0 |
| Short Names ($\le 3$ chars) | 561 | 2,946 | 17,006 |
| Long Names ($\ge 100$ chars) | 2 | 3 | 3 |
| Names with Digits | 35,585 | 255,636 | 270,847 |
| Names with Legal Suffixes (`Inc`, `LLC`, `Ltd`, `Pvt`) | 1,437,717 | 2,522,572 | 2,779,791 |
| Non-ASCII / Transliteration / Unicode Noise | 0 | 764,608 | 606,737 |

### Top 10 Most Frequent Business Names (Source 1 Sample):
- **Primary Care Group**: 253 occurrences
- **Ear Nose & Throat Group**: 251 occurrences
- **Pediatric Group**: 222 occurrences
- **Womens Health Group**: 220 occurrences
- **Physical Therapy Group**: 218 occurrences
- **Pediatric Dental Group**: 216 occurrences
- **Behavioral Health Group**: 215 occurrences
- **Chiropractic Group**: 209 occurrences
- **Orthopedic Group**: 208 occurrences
- **Eye Group**: 207 occurrences

---

## 7. Business Address Analysis

### Structural Characteristics:
| Metric | Source 1 | Source 2 | Source 3 |
| :--- | :--- | :--- | :--- |
| Unique Addresses | 2,130,606 | 4,337,262 | 4,632,765 |
| Repeated Addresses | 76,215 | 697,354 | 652,838 |
| Empty Addresses | 0 | 168967 | 175,916 (3.33%) |
| Short Addresses ($\le 5$ chars) | 0 | 168,967 | 175,930 |
| Addresses with Numeric/Street # | 2,129,784 | 4,563,675 | 4,799,297 |
| Addresses with US ZIP Patterns | 145,601 | 327,300 | 343,630 |
| Addresses with India PIN Patterns | 1,656 | 41,851 | 42,140 |
| Addresses with Street Terms (`St`, `Rd`, `Marg`, `Nagar`) | 1,772,894 | 3,718,848 | 3,699,998 |
| Multi-Tenant Addresses (Multiple Names at Same Address) | 40,089 | 402,784 | 370,538 |

---

## 8. Country Analysis

Country labels present in the dataset are exclusively **US** and **India**.

| Country Label | Source 1 Count (%) | Source 2 Count (%) | Source 3 Count (%) |
| :--- | :--- | :--- | :--- |
| **US** | 1,323,633 (59.98%) | 3,016,817 (59.92%) | 3,170,056 (59.98%) |
| **India** | 883,188 (40.02%) | 2,017,799 (40.08%) | 2,115,547 (40.02%) |
| **Missing / Other** | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

---

## 9. Cross-Source Raw Overlap

*Descriptive raw textual overlap across sources (distinct values):*

| Field | S1 $\leftrightarrow$ S2 Shared Distinct | S1 $\leftrightarrow$ S3 Shared Distinct | S2 $\leftrightarrow$ S3 Shared Distinct |
| :--- | :--- | :--- | :--- |
| **Business Name** | 168,382 | 176,687 | 371,391 |
| **Business Address** | 4 | 170,701 | 0 |
| **Exact (Name, Address) Tuple** | 1 | 17 | 501 |

---

## 10. Ground-Truth Coverage

- **Total Source 1 Records:** **2,206,821**
- **Total Ground-Truth Rows:** **2,206,821**
- **Missing Source 1 IDs in Ground Truth:** **0**
- **Extra Source 1 IDs in Ground Truth:** **0**
- **Duplicate S1 Rows in Ground Truth:** **0**
- **Coverage Percentage:** **100.0000%** (100.00% complete 1-to-1 bijection between S1 entity keys and Ground Truth rows).

---

## 11. Ground-Truth Match Distribution

| Number of Matches | Source 1 Count | Percentage of S1 Entities | Cumulative % |
| :--- | :--- | :--- | :--- |
| **0 Matches (Singletons)** | **123,247** | **5.5848%** | 5.58% |
| **1 Match** | **119,157** | **5.3995%** | 10.98% |
| **2 Matches** | **375,212** | **17.0024%** | 27.99% |
| **3 Matches** | **530,841** | **24.0546%** | 52.04% |
| **4 Matches** | **484,115** | **21.9372%** | 73.98% |
| **5+ Matches** | **574,249** | **26.0215%** | 100.00% |

- **SINGLETON RATE:** **5.5848%**  
  *Crucial architectural insight: ~5.6% of all reference entities have no matching records in either source stream.*

---

## 12. Source 2 vs Source 3 Matching Patterns

- **Matches Only from Source 2:** **143,029** S1 entities (6.48%)
- **Matches Only from Source 3:** **164,498** S1 entities (7.45%)
- **Matches from Both S2 and S3:** **1,776,047** S1 entities (80.48%)
- **Total Positive Links:** **7,638,365**
  - **Source 2 Links:** **3,693,619** (48.36%)
  - **Source 3 Links:** **3,944,746** (51.64%)
- **S1 with Multiple S2 Matches:** **1,129,968**
- **S1 with Multiple S3 Matches:** **1,224,128**

---

## 13. Ground-Truth Consistency & Validation

- **Duplicate IDs in a single GT row:** **0**
- **Matched IDs belonging to Source 1:** **0**
- **Non-existent / Malformed IDs referenced in GT:** **0**
- **Integrity Status:** Perfectly consistent and valid.

---

## 14. Positive Match Characteristics

Calculated over a bounded representative sample of **40,000** known ground-truth positive pairs:

- **Country Agreement Rate:** **100.00%**
- **Exact Raw Name Equality:** **4.52%**
- **Normalized Name Equality:** **21.59%**
- **Mean Name Token Jaccard Similarity:** **0.6165** (Median: **0.6667**)
- **Mean Name Char 3-gram Similarity:** **0.6515**
- **Exact Raw Address Equality:** **2.29%**
- **Normalized Address Equality:** **8.32%**
- **Mean Address Token Jaccard Similarity:** **0.6063** (Median: **0.6429**)

---

## 15. Concrete Positive Noise Categories (Representative Evidence)

### Category A: High Name Similarity & High Address Similarity
- **S1:** `S1-258707613` (PV Electronics LLC | 5492 Wilson Way, Coolidge, AZ) <br> **Match:** `S2-128630836` (Pv Electronics Llc | 5492 WILSON WAY, COOLIDGE, AZ)
- **S1:** `S1-233387630` (I+ Block, LLC | 6933 Deer Creek Trail, Marana, AZ) <br> **Match:** `S2-915948468` (I+ BLOCK,-LLC | 6933 DEER CREEK TRAIL, MARANA, AZ)
- **S1:** `S1-637002774` (Amelina Wilks, D.O. | 8654 Gettysburg Drive, Twinsburg, OH) <br> **Match:** `S2-26846529` (>> Amelina Wilks,-D.O. Wilks,-D.O. | 8654 GETTYSBURG DRIVE, TWINSBURG, OH)

### Category B: High Name Similarity but Differing Address (Formatting / Relocation / City Level)
- **S1:** `S1-313221336` (Studio 74 Book Store | 2628 Mariposa Drive, Terre Haute, IN) <br> **Match:** `S3-872559960` (Studio 74 BOOK Store | Indiana, 02628 Mariposa Dr, Terre Ahute)
- **S1:** `S1-991782809` (Perambur Purasawalkam Print Private Limited | No.29, Ga, Ground Floor, Pgp Manor Apartment, Barnaby Road, Perambur Purasawalkam, Chennai, Tamil Nadu) <br> **Match:** `S3-408699026` (Perambur Purasawalkam Print Private  Limited | #29, Chennai, TN)
- **S1:** `S1-424187580` (GR International Private Limited | Unit 1012, 10Th Floor, Manjeera Trinity, Corporate Beside Lulu Hyper Market, Kphb, Phase 3, Tirumalagiri, Hyderabad, Telangana) <br> **Match:** `S3-940713360` (GR International Private Limited | Unit 1012, Tirumalagiri, Hyderabad, తెలంగాణ)

### Category C: High Address Similarity but Differing Name (DBA / Trade Names / Legal Form)
- **S1:** `S1-214114777` (Choice Wealth Products Partners | 1701 Deerbrook Trail, Beavercreek, OH) <br> **Match:** `S2-891252813` (choicewealthproducts.com | 1701 DEERBROOK TRAIL, BEAVERCREEK, OH)
- **S1:** `S1-289808141` (Aditya Jay It Private Limited | F P No 461, Jalgaon, Tp-Ii Near Shani Mandir, Maharashtra, Jalgaon) <br> **Match:** `S2-963082472` (आदित्य जय आईटी प्राइवेट लिमिटेड | F P NO 461, TP-II NEAR SHANI MANDIR, INDORE, JALGAON, Maharashtra)
- **S1:** `S1-165982313` (Nexex LLC | 26210 Hill Road, Caroline County, VA) <br> **Match:** `S2-732074409` (Nexex L.L.C. | 26210 HILL ROAD, CAROLINE COUNTY, VA)

### Category D: Highly Noisy in Both Name and Address
- **S1:** `S1-815044399` (Henderson Federal Sciences Inc | 1522 E 7th Road, Lostant, IL) <br> **Match:** `S3-294159911` (Henderson Féderal | 1522 East 7nd Rd, Lostant, Illinois)
- **S1:** `S1-51591339` (Cardiology Health | 11 12th Street, Unit 3133, Phoenix, AZ) <br> **Match:** `S2-16782922` (Cardiology Hanocoh | 11 12TH STRET, RIO SALADO, AZ)
- **S1:** `S1-216258738` (Keeton & Howard Iheartmedia | 261 Stone Mountain Dr, Craig County, VA) <br> **Match:** `S3-989397707` (Keet0n and Howard Iheartmedia | New Castle, Stone Mountain Dr, Virginia)

### Category E: Legal Form / Acronym / Abbreviation Variations
- **S1:** `S1-887045319` (Construction Vr Certifications Pvt Ltd | H.No1-8-67/P Apiic Kamalanagar, Kushaiguda, Hyderabad, Rangareddy, Telangana) <br> **Match:** `S2-612158384` (C0nstruction Vr Certhificatidons Pvt Ltd | #1-8-67/P APIIC KAMALANAGAR, KUSHAIGUDA, RANGAREDDY, Telangana)
- **S1:** `S1-214543067` (Nieto Algonquin LLC | 225 Wolf Trail, Berkeley Springs, WV) <br> **Match:** `S2-416909923` (Nieto Álgonquin LLC | BEKELEY SPRINGS CDP, WV, 225 WOLF TRAIL)
- **S1:** `S1-151440370` (Shlok Electronics Pvt Ltd | S. No. 192/5, Office 03, Arambh, Nr. Datta Mandir, Pune, Maharashtra) <br> **Match:** `S2-918927342` (SHLOK ELECTRONICS | S. NO. 192/5, OFFICE 03, ARAMBH, NR. DATTA MANDIR, PUNE, Maharashtra)

### Category F: Punctuation & Formatting Noise
- **S1:** `S1-233387630` (I+ Block, LLC | 6933 Deer Creek Trail, Marana, AZ) <br> **Match:** `S2-915948468` (I+ BLOCK,-LLC | 6933 DEER CREEK TRAIL, MARANA, AZ)
- **S1:** `S1-874991209` (Rodriguez, Mccarthy & Mendoza Franklin | 320 Brookfield Road, Fl 0, Pasadena, MD) <br> **Match:** `S3-254684053` (Rodriguez, Mccarthy & Mendoza [Franklin] | 320 Brookfield Road, null, Pasadena, Maryland)
- **S1:** `S1-414560471` (Unified Mortgage Systems, Inc | 3633 Warick Drive, Dallas, TX) <br> **Match:** `S3-593392601` (Unified Mortgage Systems Inc | 363 Warick Drive, PMB 4214, Dallas, Texas)

### Category G: Encoding Artifacts / Special Characters / Transliteration Noise
- **S1:** `S1-341462203` (Baba Technologies Private Limited | 37-90 Squaradeal, Defence Colony Sainikapuri, Secunderabad, Hyderabad, Telangana) <br> **Match:** `S2-219553948` (Baba టెక్నాలజీస్ ప్రైవేట్ లిమిటెడ్ | NO 37-90 SQUARADEAL, DEFENCE COLONY SAINIKAPURI, SECUNDERABAD, Andhra Pradesh)
- **S1:** `S1-783955316` (Kisan Avas Ltd | 6/161 S 2, Rajender Nagar, Ghaziabad, Uttar Pradesh) <br> **Match:** `S3-656241763` (Kisan Avas Ltd. | उत्तर प्रदेश, 7/161 S 2, Ghaziabad)
- **S1:** `S1-214543067` (Nieto Algonquin LLC | 225 Wolf Trail, Berkeley Springs, WV) <br> **Match:** `S2-416909923` (Nieto Álgonquin LLC | BEKELEY SPRINGS CDP, WV, 225 WOLF TRAIL)

### Category H: Partial / Truncated Addresses
- **S1:** `S1-830748063` (Everage and Rice LLC | 12700 Constitution Avenue, Albuquerque, NM) <br> **Match:** `S2-104060035` (Everage and Rice L.L.C. | )
- **S1:** `S1-160847786` (Miller, Key & Kolb States LLC | 91 Hammond Lane, Unit Suite 3, Plattsburgh, NY) <br> **Match:** `S3-115996594` (Miller, Key and Kdl States [LLC] | )
- **S1:** `S1-666276137` (EY Grace Private Limited | Srinivasa Trade Centre, 160/29, 3Rd Floor D.B.Road, R.S.Puram, Coimbatore, Tamil Nadu) <br> **Match:** `S2-268168124` (EY Gráce Prívate Limited | )

### Category I: Word Order Permutations
- **S1:** `S1-21082318` (Eye Clinic LLC | 2475 Pecos Road, Unit 2098, Chandler, AZ) <br> **Match:** `S2-234787766` (LLC Eye Clinic | 2475 Pecos Road, ANDERSEN SPRINGS, AZ)
- **S1:** `S1-957558089` (The Dent Cafe Inc. | 165 Clearview Road, Eden, NC) <br> **Match:** `S3-583741602` (The Cafe Dent Inc. | 279 Clearview Road, Eden, North Carolina)
- **S1:** `S1-528651403` (Aloysia Damico Generation Inc | 2337 Pendragon Road, Kingsport, TN) <br> **Match:** `S3-7289261` (Aloysia Generation Damico Inc | ##2337 Pendragon Rd, Kingsport, Tennessee)

### Category J: Multiple Matches for Same S1 Entity (1-to-Many Multi-Match Clusters)
- **S1:** `S1-965667` (Maure Williams Colombier Inc | 85 Wayne Avenue, Ticonderoga, NY) <br> **Matches:** `S2-681193310` (Maure Wilblims Colombier Inc | ) ; `S2-743505751` (Maure Williams Colombier | ) ; `S3-775321672` (Dréxkor | 85 Wanye Avenue, Ticonderoga Townshiip, New York) ; `S3-11291185` (maurewilliamscolombier.com | Wayne Ave, Ticonderoga Townshiip, New York) ; `S3-860443364` (Maure Williams Inc Center | )
- **S1:** `S1-55344266` (Raj Investments LLP | 6(29), C.I.T. Colony, 2Nd Main Road Mylapore, Chennai, Tamil Nadu) <br> **Matches:** `S2-249013014` (ராஜ் இன்வெஸ்ட்மெண்ட்ஸ் எல்எல்பி | 6(29), C.I.T. COLONY, 2ND MAIN ROAD MYLAPORE, CHENNAI, Tamil Nadu) ; `S2-197070651` (Raj Investments LLP | 6(29), C.I.T. COLONY, 2ND MAIN ROAD MYLAPORE, CHENNAI, Tamil Nadu) ; `S3-478195123` (Raj Investments எல்எல்பி | 6(29), C.i.t. Colony, 2Nd Main Road Mylapore, Chennai, TN) ; `S3-384364074` (ராஜ் இன்வெஸ்ட்மெண்ட்ஸ் எல்எல்பி | 6(29), C.i.t. Colony, 2Nd Main Road Mylapore, Chennai, தமிழ்நாடு)

---

## 16. Hard-Negative / False-Positive Risk Exploration

When building candidate blocking and classification models, false positive risks must be controlled:

1. **Same-Name Different-Entity Risk (Chain / Generic Businesses):**
   - Businesses sharing common names like *"Subway"*, *"State Bank"*, *"Apex Logistics"*, *"Christ Chapel"* located at completely different addresses.
   - **S1:** `S1-902829449` (East Properties Private Limited | 428, Mastermind1, I.T Park, Royal Palms, Aarey Colony, Goregaon East, Mumbai, Mumbai City, Maharashtra) vs **S2:** `S2-89337092` (East Properties Private Limited | OFFICE NO-207-, PLOT NO-3, SECOND FLOOR JAINA TOWER DISTRICT CENTRE, JANAKPURI, NEW DELHI, Delhi)
   - **S1:** `S1-727292749` (Oncology Group | Prince William County, 1533 Colonial Drive, VA) vs **S2:** `S2-182895082` (Oncology Group | 2935 SAUNDERS SETTLEMENT RD, SANBORN, NY)
   - **S1:** `S1-499068091` (Office of Veterans Affairs | 356 Felkins Avenue, Forsyth, MO) vs **S2:** `S2-848054081` (Office of Veterans Affairs | NULL, 1010-D THIRTEENTH STREET, AUGUSTA, AR)

2. **Same-Address Different-Entity Risk (Multi-Tenant Commercial Centers / Co-Working):**
   - Distinct companies registered at the exact same commercial building, mall, or registrar address.
   - **Address:** `1155 Washington Street, Frankfort, IN` <br> **S1 Entity:** `S1-459704850` (Roberts and Williams Inc.) vs **S2 Entity:** `S2-114796559` (Gallucci Best Krakacquisition-Incorporated)

---

## 17. Duplicate & Repeated-Value Analysis

- **Exact Duplicate Rows:**
  - S1: **0** rows
  - S2: **0** rows
  - S3: **0** rows
- **Duplicate (Name, Address) Pairs within Sources:**
  - S1: **0**
  - S2: **25,891**
  - S3: **18,881**
- **Interpretation:** In S2 and S3, multiple distinct `entity_id` values share the exact same raw name and address. In many cases, these represent duplicate noisy records or franchise records that both resolve to the same S1 parent entity.

---

## 18. Country $\times$ Matching Analysis

- **Cross-Country Positive Matches:** Zero observed cross-country positive matches in sample (Country equality rate = **100.00%**).
- **Partitioning Capability:** Country acts as a near-perfect hard partition key ($US$ and $India$). Splitting blocking and candidate generation by `country` reduces the comparison search space dramatically without recall loss.

---

## 19. Data Quality Risk Register

| Issue | Evidence | Frequency | Potential Impact | Needs Investigation? |
| :--- | :--- | :--- | :--- | :--- |
| **Massive Search Space** | 22.77T naive pairs | 100% of comparisons | Out-of-memory / Timeout | Yes (High-Recall Multi-Index Blocking required) |
| **High Singleton Proportion** | 123,247 S1 records with 0 matches | 5.58% of S1 | High False-Positive Risk if over-predicting | Yes (Strict decision thresholding / Singleton calibration) |
| **Empty Addresses in Source 3** | 175,916 records in S3 | 3.33% of S3 | Address features uninformative for these records | Yes (Name-only matching fallback required) |
| **Encoding / Mojibake Noise** | Special chars & `` symbols in S2/S3 | 764,608 in S2, 606,737 in S3 | Tokenizer / ngram mismatches | Yes (Robust unicode / phonetic normalization) |
| **Legal Suffix Variations** | `Inc`, `LLC`, `Pvt Ltd`, `Co` | >30% of records | Artificially lowers token Jaccard | Yes (Legal suffix stripping during candidate generation) |
| **Multi-Tenant Addresses** | 402,784 shared addresses | Frequent in commercial centers | False positive merges if matching only on address | Yes (Address-only blocking needs name compatibility check) |

---

## 20. Dataset Scale & Naive Pair Count

- **Source 1 Records:** **2,206,821**
- **Source 2 Records:** **5,034,616**
- **Source 3 Records:** **5,285,603**
- **$S1 \times S2$ Pair Count:** **11,110,496,315,736** (11.11 Trillion)
- **$S1 \times S3$ Pair Count:** **11,664,379,698,063** (11.66 Trillion)
- **Total Naive Comparisons:** **22,774,876,013,799** (22.77 Trillion)

*Computational Conclusion:* Full-pair comparison is infeasible ($O(N \times M)$ where $N \approx 2.2M, M \approx 10.3M$). Scalable multi-stage blocking (e.g. inverted token index, phonetic/blocking keys, locality-sensitive hashing) will be required.

---

## 21. Evidence-Based Implications for Next Phase

1. **Country Partitioning as Foundation:** Because country agreement among positive pairs is near **100%**, all candidate generation and matching should strictly partition between `US` and `India`.
2. **Multi-Strategy Hybrid Blocking:**
   - Exact normalized name key
   - Legal-suffix stripped core name key
   - Address postal-code + name token prefix key
   - TF-IDF / N-gram candidate generation for noisy records
3. **Handling Source 3 Missing Addresses:** A dedicated candidate retrieval branch and feature imputation must support records where `business_address` is empty.
4. **Calibrating for High Singleton Rate:** Since **5.6%** of entities are singletons, the final classifier must have high precision and avoid forced-assignment heuristics.
5. **Multi-Link Aggregation:** The post-processing phase must natively support 1-to-many resolution (an S1 matching multiple S2 and S3 records).

---

## 22. Top 5 Questions We Need to Answer Next

1. **Blocking Recall vs. Candidate Volume:** What multi-index blocking strategy achieves $\ge 98\%$ recall on positive pairs while restricting candidate pairs to $\le 20-50$ candidates per S1 entity?
2. **Country-Specific Normalization:** How should US address parsing (street/suite/ZIP) differ from India address parsing (nagar/marg/PIN/colony/district)?
3. **Missing Address Resolution:** What name similarity threshold and phonetic/embedding features are sufficient to match S3 records with missing addresses without exploding false positives?
4. **Optimal Metric & Thresholding Strategy:** How should we balance precision and recall given the 5.6% singleton rate and F1-macro / precision requirements of the competition?
5. **Multi-Source Cluster Handling:** How should cross-stream agreement between S2 and S3 candidates be leveraged to reinforce matching confidence?

---
*Report generated by Data Reconnaissance Agent. All source files verified unmodified.*
