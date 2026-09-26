# Data Quality Remediation Plan & Safe Feature Contract (Phase 1.1 Reconciled)

**Phase:** Data Preparation  
**Target:** Safe Derived Data Artifacts (`data/derived/`)  

---

### 1. Immature/Prohibited Remediation Patterns (Strictly Guarded Against)
- **DO NOT** delete duplicate (Name, Address) records in S2/S3.
- **DO NOT** impute missing addresses in S2/S3 with dummy placeholders ("Unknown", "N/A").
- **DO NOT** transliterate Indic/Unicode text into ASCII.
- **DO NOT** drop unmatched entities or force-match entities.
- **DO NOT** merge entities solely based on address equality.
- **DO NOT** treat any single normalized key as a unique entity identifier.

### 2. Safe Derived Schema Contract
When preparing derived parquet datasets in `data/derived/`, the following schema will be produced:

```text
entity_id                     : string (Primary Key, unmodified)
business_name_raw             : string (Verbatim raw name)
business_address_raw          : string (Verbatim raw address)
country                       : string (Verbatim raw country: open-set string)
business_name_casefold        : string (lower(trim(name)))
business_name_clean_tokens    : string (alphanumeric & unicode tokens separated by single space)
business_name_core            : string (conservative legal suffix stripped at end of string)
business_address_clean        : string (lower(trim(address)) with collapsed whitespace)
address_is_null               : bool   (True if address IS NULL)
address_is_empty              : bool   (True if address == '')
address_is_whitespace         : bool   (True if trim(address) == '')
is_address_missing            : bool   (address_is_null OR address_is_empty OR address_is_whitespace)
has_non_ascii                 : bool   (True if text contains non-ASCII codepoints, informational only)
```

---
*Verified against raw data integrity constraints.*
