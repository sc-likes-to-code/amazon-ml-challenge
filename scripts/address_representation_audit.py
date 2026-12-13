"""
scripts/address_representation_audit.py
Amazon ML Challenge 2026 — Business Entity Resolution
Phase 1.6 — Optimized Address Representation Audit Script

Scope: DATA QUALITY / ADDRESS REPRESENTATION AUDIT ONLY (Phase 1.6)
Philosophy: AUDIT ONLY — NO MODIFICATIONS, NO CLEANING, NO PARQUET, NO BLOCKING, NO ML.

Performance Architecture:
- Vectorized DuckDB SQL execution for address representation generation and aggregation
- In-memory Unicode normalization lookup table for non-ASCII distinct string subset
- Fused single-pass aggregations for baseline statistics, structural properties, and collision percentiles
- Direct DuckDB relational joins for GT S1->S2 and S1->S3 positive-link agreement evaluation
- 100% exact population-scale metrics and character frequencies
- Comprehensive timing instrumentation across all 15 audit steps
"""

import os
import sys
import time
import json
import hashlib
import unicodedata
import re
from collections import Counter, defaultdict
import duckdb
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure UTF-8 output on Windows console
if getattr(sys.stdout, 'encoding', '') != 'utf-8':
    try:
        reconfig_out = getattr(sys.stdout, 'reconfigure', None)
        if callable(reconfig_out):
            reconfig_out(encoding='utf-8')
        reconfig_err = getattr(sys.stderr, 'reconfigure', None)
        if callable(reconfig_err):
            reconfig_err(encoding='utf-8')
    except Exception:
        pass

# File paths
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BASE_DIR, TRAIN_DIR, DERIVED_DATA_DIR, RAW_S1_PATH, RAW_S2_PATH, RAW_S3_PATH, RAW_GT_PATH  # noqa: E402

S1_PATH = str(RAW_S1_PATH)
S2_PATH = str(RAW_S2_PATH)
S3_PATH = str(RAW_S3_PATH)
GT_PATH = str(RAW_GT_PATH)

REPORTS_DIR = str(BASE_DIR / "reports")
DATA_QUALITY_DIR = os.path.join(REPORTS_DIR, "data_quality")
FIGURES_DIR = os.path.join(DATA_QUALITY_DIR, "figures")
JSON_OUT_PATH = os.path.join(DATA_QUALITY_DIR, "address_representation_audit.json")
MD_OUT_PATH = os.path.join(DATA_QUALITY_DIR, "address_representation_audit.md")

EXPECTED_HASHES = {
    "train_source1.tsv": "591AF0E1DFEB65CAB71EA6EE8CB69DF00F92D6BA6FA79E05746C938775D14973",
    "train_source2.tsv": "6336C1A055EEC79CF8A6D99FDC8D32A2E4D9DC2662E00963CB35D66B89ED09ED",
    "train_source3.tsv": "67DA22F5151898FF3006FEBD836C1A159E97AE95EFA7257A5AFF4FDA685E58E9",
    "train_ground_truth.tsv": "70BC1D8A16C667E0155C2105D0AB2EBE41D7E7A85D8A529E3CA81C6C3A5AF037"
}

EXPECTED_ROW_COUNTS = {
    "train_source1.tsv": 2206821,
    "train_source2.tsv": 5034616,
    "train_source3.tsv": 5285603,
    "train_ground_truth.tsv": 2206821
}

REQUIRED_SCHEMAS = {
    "train_source1.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_source2.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_source3.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_ground_truth.tsv": ["source1_entity_id", "matched_entity_ids"]
}

REPRESENTATION_DEFINITIONS = {
    "R0": {
        "name": "RAW",
        "description": "Exact raw business_address string without any modification",
        "expression": "business_address"
    },
    "R1": {
        "name": "TRIM",
        "description": "Strip leading and trailing whitespace characters",
        "expression": "trim(business_address)"
    },
    "R2": {
        "name": "CASEFOLD",
        "description": "Unicode-aware lowercase transformation",
        "expression": "lower(business_address)"
    },
    "R3": {
        "name": "NFC",
        "description": "Unicode Canonical Composition (NFC)",
        "expression": "unicodedata.normalize('NFC', business_address)"
    },
    "R4": {
        "name": "NFKC",
        "description": "Unicode Compatibility Composition (NFKC)",
        "expression": "unicodedata.normalize('NFKC', business_address)"
    },
    "R5": {
        "name": "TRIM + CASEFOLD",
        "description": "Trim leading/trailing whitespace followed by Unicode lowercase",
        "expression": "lower(trim(business_address))"
    },
    "R6": {
        "name": "R5 + NFC",
        "description": "Trim and lowercase followed by Unicode Canonical Composition (NFC)",
        "expression": "unicodedata.normalize('NFC', lower(trim(business_address)))"
    },
    "R7": {
        "name": "R5 + NFKC",
        "description": "Trim and lowercase followed by Unicode Compatibility Composition (NFKC)",
        "expression": "unicodedata.normalize('NFKC', lower(trim(business_address)))"
    },
    "R8": {
        "name": "R5 + WHITESPACE COLLAPSE",
        "description": "Trim, lowercase, and collapse multiple consecutive whitespace to single space",
        "expression": "regexp_replace(lower(trim(business_address)), '\\s+', ' ', 'g')"
    },
    "R9": {
        "name": "PUNCTUATION-INSENSITIVE",
        "description": "Trim, lowercase, remove Unicode punctuation/symbols while preserving letters, digits, marks, whitespace",
        "expression": "regexp_replace(regexp_replace(lower(trim(business_address)), '[^\\p{L}\\p{N}\\p{M}\\s]', '', 'g'), '\\s+', ' ', 'g')"
    },
    "R10": {
        "name": "COMPACT",
        "description": "Applies lowercase normalization, then removes whitespace and punctuation while preserving Unicode letters, Unicode numbers, and Unicode combining marks; digits are preserved.",
        "expression": "regexp_replace(lower(business_address), '[^\\p{L}\\p{N}\\p{M}]', '', 'g')"
    },
    "R11": {
        "name": "DIACRITIC DIAGNOSTIC",
        "description": "Strip combining marks and diacritical accents via NFD decomposition",
        "expression": "strip_combining_marks(unicodedata.normalize('NFD', business_address))"
    },
    "R12": {
        "name": "SEPARATOR-CANONICAL",
        "description": "Canonicalize common address separators ([,;/|]+ -> ', ') while preserving alphanumeric tokens",
        "expression": "regexp_replace(regexp_replace(lower(trim(business_address)), '[,;/\\\\|]+', ', ', 'g'), '\\s+', ' ', 'g')"
    },
    "R13": {
        "name": "SEPARATOR-NORMALIZED",
        "description": "Normalize common separator variants (hyphens, slashes, commas, periods) into single spaces while preserving digit sequences",
        "expression": "regexp_replace(regexp_replace(lower(trim(business_address)), '[-–—/,.]+', ' ', 'g'), '\\s+', ' ', 'g')"
    }
}

SCRIPT_RANGES = [
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Arabic", 0x0600, 0x06FF),
    ("Cyrillic", 0x0400, 0x04FF),
    ("Han/CJK", 0x4E00, 0x9FFF),
    ("Latin", 0x0000, 0x024F)
]

def classify_script(text):
    if not text:
        return "Empty/Null"
    scripts = set()
    for ch in text:
        cp = ord(ch)
        if cp <= 0x007F:
            if ch.isalpha():
                scripts.add("Latin")
            continue
        matched = False
        for sname, start, end in SCRIPT_RANGES:
            if start <= cp <= end:
                scripts.add(sname)
                matched = True
                break
        if not matched and unicodedata.category(ch).startswith('L'):
            scripts.add("Other")
    if not scripts:
        return "ASCII/Punct/Digit" if any(c.isalnum() for c in text) else "Other"
    if len(scripts) == 1:
        return list(scripts)[0]
    return "Mixed"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def query_scalar(con, query):
    """Execute query in DuckDB and return the first element of the fetched row safely."""
    res = con.execute(query).fetchone()
    assert res is not None
    return res[0]


def main():
    t_global_start = time.time()
    timings = {}

    print("============================================================")
    print("Amazon ML Challenge 2026 — Phase 1.6 Address Representation Audit")
    print("============================================================")

    os.makedirs(DATA_QUALITY_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ------------------------------------------------------------
    # STEP 0: Initialization, Pre-Audit Hash & Schema Verification
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 0: Initialization, SHA-256 Pre-Check & Schema Check ---")
    files = {
        "train_source1.tsv": S1_PATH,
        "train_source2.tsv": S2_PATH,
        "train_source3.tsv": S3_PATH,
        "train_ground_truth.tsv": GT_PATH
    }

    file_inventory = {}
    pre_hashes = {}
    pass_1_checks = []

    for fname, path in files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required raw TSV: {path}")
        size_bytes = os.path.getsize(path)
        size_mb = round(size_bytes / (1024 * 1024), 2)
        sha_pre = compute_sha256(path)
        pre_hashes[fname] = sha_pre
        pass_1_checks.append(sha_pre == EXPECTED_HASHES[fname])
        file_inventory[fname] = {
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "sha256_pre": sha_pre
        }
        print(f"  {fname}: {size_mb} MB | SHA256 Pre={sha_pre} [{'MATCH' if sha_pre == EXPECTED_HASHES[fname] else 'MISMATCH'}]")

    pass_1 = all(pass_1_checks)
    if not pass_1:
        raise ValueError("CRITICAL: SHA-256 pre-check failed!")

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=8;")
    con.execute("PRAGMA memory_limit='12GB';")

    schema_inventory = {}
    row_counts = {}
    pass_2_checks = []
    pass_3_checks = []

    for fname, path in files.items():
        cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{path}', delim='\\t', header=true, all_varchar=true) LIMIT 1").df()['column_name'].tolist()
        schema_inventory[fname] = cols
        req_cols = REQUIRED_SCHEMAS[fname]
        schema_match = all(c in cols for c in req_cols)
        pass_3_checks.append(schema_match)

        rc = query_scalar(con, f"SELECT count(*) FROM read_csv('{path}', delim='\\t', header=true, all_varchar=true)")
        row_counts[fname] = rc
        pass_2_checks.append(rc == EXPECTED_ROW_COUNTS[fname])
        print(f"  {fname}: {rc:,} rows | Schema={cols} | [{'MATCH' if rc == EXPECTED_ROW_COUNTS[fname] else 'COUNT MISMATCH'}]")

    pass_2 = all(pass_2_checks)
    pass_3 = all(pass_3_checks)
    if not (pass_2 and pass_3):
        raise ValueError("CRITICAL: Row count or schema mismatch!")

    timings["Step 0 (Initialization & Schema/Hash)"] = round(time.time() - t0, 2)
    print(f"Step 0 completed in {timings['Step 0 (Initialization & Schema/Hash)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 1: Raw Address Baseline Audit (S1, S2, S3)
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 1: Raw Address Population Baseline Audit ---")
    baseline_stats = {}

    for src, fname in [("s1", "train_source1.tsv"), ("s2", "train_source2.tsv"), ("s3", "train_source3.tsv")]:
        query = f"""
        WITH stats AS (
            SELECT
                count(*) as total_records,
                count(business_address) as non_null_records,
                count(*) - count(business_address) as null_records,
                count(*) FILTER (WHERE business_address IS NOT NULL AND length(business_address) = 0) as empty_records,
                count(*) FILTER (WHERE business_address IS NOT NULL AND length(business_address) > 0 AND length(trim(business_address)) = 0) as whitespace_only_records,
                count(DISTINCT business_address) as distinct_raw_addresses
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true)
        ),
        freqs AS (
            SELECT
                business_address,
                count(*) as freq
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true)
            WHERE business_address IS NOT NULL AND length(trim(business_address)) > 0
            GROUP BY business_address
        ),
        freq_agg AS (
            SELECT
                coalesce(count(*) FILTER (WHERE freq = 1), 0) as singleton_addresses,
                coalesce(count(*) FILTER (WHERE freq > 1), 0) as repeated_addresses,
                coalesce(max(freq), 0) as max_raw_freq
            FROM freqs
        ),
        len_stats AS (
            SELECT
                min(length(business_address)) as len_min,
                round(avg(length(business_address)), 2) as len_mean,
                quantile_cont(length(business_address), 0.01) as len_p01,
                quantile_cont(length(business_address), 0.05) as len_p05,
                quantile_cont(length(business_address), 0.10) as len_p10,
                quantile_cont(length(business_address), 0.25) as len_p25,
                quantile_cont(length(business_address), 0.50) as len_median,
                quantile_cont(length(business_address), 0.75) as len_p75,
                quantile_cont(length(business_address), 0.90) as len_p90,
                quantile_cont(length(business_address), 0.95) as len_p95,
                quantile_cont(length(business_address), 0.99) as len_p99,
                quantile_cont(length(business_address), 0.999) as len_p999,
                max(length(business_address)) as len_max
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true)
            WHERE business_address IS NOT NULL
        )
        SELECT * FROM stats, freq_agg, len_stats;
        """
        row = con.execute(query).fetchone()
        assert row is not None
        tot = row[0]
        null_cnt = row[2]
        empty_cnt = row[3]
        ws_cnt = row[4]
        tot_missing = null_cnt + empty_cnt + ws_cnt
        non_missing = tot - tot_missing

        baseline_stats[src] = {
            "total_records": tot,
            "non_null_records": row[1],
            "null_records": null_cnt,
            "null_pct": round((null_cnt / tot) * 100, 4),
            "empty_records": empty_cnt,
            "empty_pct": round((empty_cnt / tot) * 100, 4),
            "whitespace_only_records": ws_cnt,
            "whitespace_only_pct": round((ws_cnt / tot) * 100, 4),
            "total_missing_records": tot_missing,
            "total_missing_pct": round((tot_missing / tot) * 100, 4),
            "non_missing_records": non_missing,
            "non_missing_pct": round((non_missing / tot) * 100, 4),
            "distinct_raw_addresses": row[5],
            "singleton_addresses": row[6],
            "repeated_addresses": row[7],
            "max_raw_freq": row[8],
            "length_distribution": {
                "min": row[9],
                "mean": row[10],
                "p01": row[11],
                "p05": row[12],
                "p10": row[13],
                "p25": row[14],
                "median": row[15],
                "p75": row[16],
                "p90": row[17],
                "p95": row[18],
                "p99": row[19],
                "p99.9": row[20],
                "max": row[21]
            }
        }
        print(f"  {src.upper()}: Total={tot:,}, Missing={tot_missing:,} ({tot_missing/tot*100:.3f}%), Distinct={row[5]:,}, Singletons={row[6]:,}, MaxFreq={row[8]:,}, MeanLen={row[10]}")

    timings["Step 1 (Raw Address Baseline)"] = round(time.time() - t0, 2)
    print(f"Step 1 completed in {timings['Step 1 (Raw Address Baseline)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 2: Raw Address Structural Audit (ASCII, Non-ASCII, Punctuation)
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 2: Raw Address Structural Audit ---")
    raw_structure = {}

    punct_list = [",", ".", "-", "–", "—", "/", "\\", "#", "(", ")", "'", "&", ":", ";", "[", "]", "+", "@"]

    for src, fname in [("s1", "train_source1.tsv"), ("s2", "train_source2.tsv"), ("s3", "train_source3.tsv")]:
        query_struct = f"""
        SELECT
            count(*) as total_records,
            -- Character classes
            count(*) FILTER (WHERE business_address IS NOT NULL AND NOT regexp_matches(business_address, '[^\\x00-\\x7F]')) as ascii_only_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '[^\\x00-\\x7F]')) as non_ascii_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\p{{L}}')) as contains_letters_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '[0-9]')) as contains_digits_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\p{{L}}') AND regexp_matches(business_address, '[0-9]')) as alphanumeric_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\s')) as contains_ws_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\p{{P}}')) as contains_punct_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\p{{M}}')) as contains_combining_records,
            count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '\\p{{Cf}}')) as contains_format_records
        FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true);
        """
        r = con.execute(query_struct).fetchone()
        assert r is not None
        tot = r[0]

        punct_counts = {}
        for p in punct_list:
            escaped_p = p.replace("'", "''").replace("\\", "\\\\")
            cnt = query_scalar(con, f"SELECT count(*) FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true) WHERE business_address LIKE '%{escaped_p}%'")
            punct_counts[p] = {
                "records": cnt,
                "percentage": round((cnt / tot) * 100, 4)
            }

        raw_structure[src] = {
            "ascii_only": {"records": r[1], "pct": round((r[1] / tot) * 100, 4)},
            "non_ascii": {"records": r[2], "pct": round((r[2] / tot) * 100, 4)},
            "contains_letters": {"records": r[3], "pct": round((r[3] / tot) * 100, 4)},
            "contains_digits": {"records": r[4], "pct": round((r[4] / tot) * 100, 4)},
            "alphanumeric": {"records": r[5], "pct": round((r[5] / tot) * 100, 4)},
            "contains_whitespace": {"records": r[6], "pct": round((r[6] / tot) * 100, 4)},
            "contains_punctuation": {"records": r[7], "pct": round((r[7] / tot) * 100, 4)},
            "contains_combining_marks": {"records": r[8], "pct": round((r[8] / tot) * 100, 4)},
            "contains_format_chars": {"records": r[9], "pct": round((r[9] / tot) * 100, 4)},
            "punctuation_inventory": punct_counts
        }
        print(f"  {src.upper()}: ASCII={r[1]:,} ({r[1]/tot*100:.2f}%), Non-ASCII={r[2]:,} ({r[2]/tot*100:.2f}%), Digits={r[4]:,} ({r[4]/tot*100:.2f}%), Punct={r[7]:,} ({r[7]/tot*100:.2f}%)")

    timings["Step 2 (Structural Audit)"] = round(time.time() - t0, 2)
    print(f"Step 2 completed in {timings['Step 2 (Structural Audit)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 3: Numeric Address Structure & Diagnostic Pattern Analysis
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 3: Numeric Address Structure Audit ---")
    numeric_structure = {}

    for src, fname in [("s1", "train_source1.tsv"), ("s2", "train_source2.tsv"), ("s3", "train_source3.tsv")]:
        tot = baseline_stats[src]["total_records"]
        num_q = f"""
        WITH num_metrics AS (
            SELECT
                business_address,
                length(business_address) as len,
                length(regexp_replace(business_address, '[^0-9]', '', 'g')) as digit_len,
                regexp_matches(business_address, '[0-9]') as has_digit,
                regexp_matches(business_address, '^[0-9]+[A-Za-z]?\\s') as leading_house_number,
                regexp_matches(business_address, '(?i)(?:apt|ste|suite|unit|bldg|floor|fl|rm|room|#)\\s*#?\\s*[0-9A-Za-z-]+') as unit_suite_pattern,
                regexp_matches(business_address, '(?:\\b[0-9]{{5}}(?:-[0-9]{{4}})?\\b|\\b[0-9]{{6}}\\b)') as postal_code_pattern,
                regexp_matches(business_address, '[0-9]+-[0-9]+') as hyphenated_numeric,
                regexp_matches(business_address, '[0-9]+/[0-9]+') as slash_numeric
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true)
            WHERE business_address IS NOT NULL
        )
        SELECT
            count(*) as evaluated_records,
            count(*) FILTER (WHERE has_digit) as has_digit_records,
            round(avg(digit_len), 2) as avg_digit_count,
            round(avg(CASE WHEN len > 0 THEN (digit_len * 1.0 / len) ELSE 0 END), 4) as avg_digit_ratio,
            count(*) FILTER (WHERE leading_house_number) as leading_house_records,
            count(*) FILTER (WHERE unit_suite_pattern) as unit_suite_records,
            count(*) FILTER (WHERE postal_code_pattern) as postal_code_records,
            count(*) FILTER (WHERE hyphenated_numeric) as hyphenated_num_records,
            count(*) FILTER (WHERE slash_numeric) as slash_num_records
        FROM num_metrics;
        """
        nr = con.execute(num_q).fetchone()
        assert nr is not None
        numeric_structure[src] = {
            "has_digit_records": nr[1],
            "has_digit_pct": round((nr[1] / tot) * 100, 4),
            "avg_digit_count": nr[2],
            "avg_digit_ratio": nr[3],
            "diagnostic_patterns": {
                "leading_house_number": {"records": nr[4], "pct": round((nr[4] / tot) * 100, 4)},
                "unit_suite_pattern": {"records": nr[5], "pct": round((nr[5] / tot) * 100, 4)},
                "postal_code_pattern": {"records": nr[6], "pct": round((nr[6] / tot) * 100, 4)},
                "hyphenated_numeric": {"records": nr[7], "pct": round((nr[7] / tot) * 100, 4)},
                "slash_numeric": {"records": nr[8], "pct": round((nr[8] / tot) * 100, 4)}
            }
        }
        print(f"  {src.upper()}: HasDigits={nr[1]:,} ({nr[1]/tot*100:.2f}%), HouseNum={nr[4]:,}, PostalPattern={nr[6]:,}, SlashNum={nr[8]:,}")

    timings["Step 3 (Numeric Structure)"] = round(time.time() - t0, 2)
    print(f"Step 3 completed in {timings['Step 3 (Numeric Structure)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 4: Representation Ladder & Effects (R0 to R13)
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 4: Representation Ladder Generation & Effects (R0..R13) ---")

    # Build Unicode Normalization Lookup Table for Distinct Non-ASCII Addresses
    t_lookup = time.time()
    df_non_ascii_addr = con.execute("""
        SELECT DISTINCT business_address as raw
        FROM (
            SELECT business_address FROM read_csv('train_source1.tsv', delim='\\t', header=true, all_varchar=true)
            UNION
            SELECT business_address FROM read_csv('train_source2.tsv', delim='\\t', header=true, all_varchar=true)
            UNION
            SELECT business_address FROM read_csv('train_source3.tsv', delim='\\t', header=true, all_varchar=true)
        )
        WHERE business_address IS NOT NULL AND regexp_matches(business_address, '[^\\x00-\\x7F]')
    """).df()

    df_non_ascii_addr['nfc'] = df_non_ascii_addr['raw'].apply(lambda s: unicodedata.normalize('NFC', s))
    df_non_ascii_addr['nfkc'] = df_non_ascii_addr['raw'].apply(lambda s: unicodedata.normalize('NFKC', s))
    df_non_ascii_addr['nfc_r5'] = df_non_ascii_addr['raw'].apply(lambda s: unicodedata.normalize('NFC', s.strip().lower()))
    df_non_ascii_addr['nfkc_r5'] = df_non_ascii_addr['raw'].apply(lambda s: unicodedata.normalize('NFKC', s.strip().lower()))

    def strip_combining(s):
        d = unicodedata.normalize('NFD', s)
        return ''.join(c for c in d if unicodedata.category(c) != 'Mn')
    df_non_ascii_addr['strip_d'] = df_non_ascii_addr['raw'].apply(strip_combining)

    con.register('lookup_addr_df', df_non_ascii_addr)
    con.execute("CREATE TEMP TABLE unicode_addr_lookup AS SELECT * FROM lookup_addr_df")
    print(f"  Unicode lookup table constructed: {len(df_non_ascii_addr):,} distinct non-ASCII addresses in {time.time()-t_lookup:.2f}s")

    # Create representation tables for S1, S2, S3
    for src, fname in [("s1", "train_source1.tsv"), ("s2", "train_source2.tsv"), ("s3", "train_source3.tsv")]:
        con.execute(f"""
            CREATE TEMP TABLE {src}_addr_rep AS
            SELECT
                t.entity_id,
                t.country,
                t.business_address as r0,
                trim(t.business_address) as r1,
                lower(t.business_address) as r2,
                coalesce(u.nfc, t.business_address) as r3,
                coalesce(u.nfkc, t.business_address) as r4,
                lower(trim(t.business_address)) as r5,
                coalesce(u.nfc_r5, lower(trim(t.business_address))) as r6,
                coalesce(u.nfkc_r5, lower(trim(t.business_address))) as r7,
                regexp_replace(lower(trim(t.business_address)), '\\s+', ' ', 'g') as r8,
                regexp_replace(regexp_replace(lower(trim(t.business_address)), '[^\\p{{L}}\\p{{N}}\\p{{M}}\\s]', '', 'g'), '\\s+', ' ', 'g') as r9,
                regexp_replace(lower(t.business_address), '[^\\p{{L}}\\p{{N}}\\p{{M}}]', '', 'g') as r10,
                coalesce(u.strip_d, t.business_address) as r11,
                regexp_replace(regexp_replace(lower(trim(t.business_address)), '[,;/\\\\|]+', ', ', 'g'), '\\s+', ' ', 'g') as r12,
                regexp_replace(regexp_replace(lower(trim(t.business_address)), '[-–—/,.]+', ' ', 'g'), '\\s+', ' ', 'g') as r13
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true) t
            LEFT JOIN unicode_addr_lookup u ON t.business_address = u.raw;
        """)

    representation_effects = {}
    rep_keys = [f"R{i}" for i in range(14)]

    for src in ["s1", "s2", "s3"]:
        tot = baseline_stats[src]["total_records"]
        raw_distinct = baseline_stats[src]["distinct_raw_addresses"]
        representation_effects[src] = {}

        for rep_idx in range(14):
            col = f"r{rep_idx}"
            r_key = f"R{rep_idx}"

            stats_q = f"""
            WITH freqs AS (
                SELECT {col} as val, count(*) as f
                FROM {src}_addr_rep
                WHERE {col} IS NOT NULL AND length(trim({col})) > 0
                GROUP BY {col}
            ),
            agg AS (
                SELECT
                    count(*) as distinct_count,
                    coalesce(count(*) FILTER (WHERE f = 1), 0) as singletons,
                    coalesce(count(*) FILTER (WHERE f > 1), 0) as repeated,
                    coalesce(max(f), 0) as max_f,
                    quantile_cont(f, 0.50) as p50,
                    quantile_cont(f, 0.75) as p75,
                    quantile_cont(f, 0.90) as p90,
                    quantile_cont(f, 0.95) as p95,
                    quantile_cont(f, 0.99) as p99,
                    quantile_cont(f, 0.999) as p999
                FROM freqs
            ),
            changed AS (
                SELECT count(*) as changed_records
                FROM {src}_addr_rep
                WHERE r0 IS NOT NULL AND {col} IS NOT NULL AND r0 != {col}
            )
            SELECT * FROM agg, changed;
            """
            res = con.execute(stats_q).fetchone()
            assert res is not None
            distinct_cnt = res[0]
            changed_recs = res[10]

            representation_effects[src][r_key] = {
                "records_evaluated": tot,
                "records_changed": changed_recs,
                "records_changed_pct": round((changed_recs / tot) * 100, 4) if tot else 0.0,
                "distinct_representations": distinct_cnt,
                "distinct_reduction_count": raw_distinct - distinct_cnt,
                "distinct_reduction_pct": round(((raw_distinct - distinct_cnt) / raw_distinct) * 100, 4) if raw_distinct else 0.0,
                "singleton_representations": res[1],
                "singleton_pct": round((res[1] / distinct_cnt) * 100, 4) if distinct_cnt else 0.0,
                "repeated_representations": res[2],
                "repeated_pct": round((res[2] / distinct_cnt) * 100, 4) if distinct_cnt else 0.0,
                "max_frequency": res[3],
                "collision_percentiles": {
                    "p50": res[4],
                    "p75": res[5],
                    "p90": res[6],
                    "p95": res[7],
                    "p99": res[8],
                    "p99.9": res[9],
                    "max": res[3]
                }
            }
        print(f"  {src.upper()}: R0 Distinct={representation_effects[src]['R0']['distinct_representations']:,}, R5 Distinct={representation_effects[src]['R5']['distinct_representations']:,} (-{representation_effects[src]['R5']['distinct_reduction_pct']}%), R10 Distinct={representation_effects[src]['R10']['distinct_representations']:,} (-{representation_effects[src]['R10']['distinct_reduction_pct']}%)")

    timings["Step 4 (Representation Ladder / Effects)"] = round(time.time() - t0, 2)
    print(f"Step 4 completed in {timings['Step 4 (Representation Ladder / Effects)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 5: Ground Truth Positive-Link Agreement (S1->S2, S1->S3)
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 5: Ground Truth Positive-Link Agreement ---")

    con.execute("""
        CREATE TEMP TABLE gt AS
        SELECT
            source1_entity_id,
            unnest(string_split(matched_entity_ids, ',')) as matched_id
        FROM read_csv('train_ground_truth.tsv', delim='\\t', header=true);
    """)

    gt_agreement = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        gt_join_q = f"""
        SELECT
            count(*) as total_links,
            count(*) FILTER (WHERE a.r0 = b.r0 AND a.r0 IS NOT NULL AND b.r0 IS NOT NULL) as r0_agree,
            count(*) FILTER (WHERE a.r1 = b.r1 AND a.r1 IS NOT NULL AND b.r1 IS NOT NULL) as r1_agree,
            count(*) FILTER (WHERE a.r2 = b.r2 AND a.r2 IS NOT NULL AND b.r2 IS NOT NULL) as r2_agree,
            count(*) FILTER (WHERE a.r3 = b.r3 AND a.r3 IS NOT NULL AND b.r3 IS NOT NULL) as r3_agree,
            count(*) FILTER (WHERE a.r4 = b.r4 AND a.r4 IS NOT NULL AND b.r4 IS NOT NULL) as r4_agree,
            count(*) FILTER (WHERE a.r5 = b.r5 AND a.r5 IS NOT NULL AND b.r5 IS NOT NULL) as r5_agree,
            count(*) FILTER (WHERE a.r6 = b.r6 AND a.r6 IS NOT NULL AND b.r6 IS NOT NULL) as r6_agree,
            count(*) FILTER (WHERE a.r7 = b.r7 AND a.r7 IS NOT NULL AND b.r7 IS NOT NULL) as r7_agree,
            count(*) FILTER (WHERE a.r8 = b.r8 AND a.r8 IS NOT NULL AND b.r8 IS NOT NULL) as r8_agree,
            count(*) FILTER (WHERE a.r9 = b.r9 AND a.r9 IS NOT NULL AND b.r9 IS NOT NULL) as r9_agree,
            count(*) FILTER (WHERE a.r10 = b.r10 AND a.r10 IS NOT NULL AND b.r10 IS NOT NULL) as r10_agree,
            count(*) FILTER (WHERE a.r11 = b.r11 AND a.r11 IS NOT NULL AND b.r11 IS NOT NULL) as r11_agree,
            count(*) FILTER (WHERE a.r12 = b.r12 AND a.r12 IS NOT NULL AND b.r12 IS NOT NULL) as r12_agree,
            count(*) FILTER (WHERE a.r13 = b.r13 AND a.r13 IS NOT NULL AND b.r13 IS NOT NULL) as r13_agree
        FROM gt
        JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
        JOIN {rep_b} b ON gt.matched_id = b.entity_id;
        """
        res = con.execute(gt_join_q).fetchone()
        assert res is not None
        tot_links = res[0]
        r0_agree = res[1]
        r0_pct = (r0_agree / tot_links) * 100 if tot_links else 0.0

        pair_data = {"total_links_evaluated": tot_links, "representations": {}}

        for i in range(14):
            r_key = f"R{i}"
            ag_cnt = res[1 + i]
            ag_pct = round((ag_cnt / tot_links) * 100, 4) if tot_links else 0.0
            disag_cnt = tot_links - ag_cnt
            disag_pct = round((disag_cnt / tot_links) * 100, 4) if tot_links else 0.0
            abs_diff = round(ag_pct - r0_pct, 4)
            rel_diff = round(((ag_cnt - r0_agree) / r0_agree) * 100, 4) if r0_agree else 0.0

            pair_data["representations"][r_key] = {
                "agreement_count": ag_cnt,
                "agreement_pct": ag_pct,
                "disagreement_count": disag_cnt,
                "disagreement_pct": disag_pct,
                "absolute_diff_vs_R0_pp": abs_diff,
                "relative_diff_vs_R0_pct": rel_diff
            }
        gt_agreement[pair_name] = pair_data
        print(f"  {pair_name}: Total Links={tot_links:,} | R0 Agree={pair_data['representations']['R0']['agreement_count']:,} ({pair_data['representations']['R0']['agreement_pct']}%) | R5 Agree={pair_data['representations']['R5']['agreement_count']:,} ({pair_data['representations']['R5']['agreement_pct']}%) | R10 Agree={pair_data['representations']['R10']['agreement_count']:,} ({pair_data['representations']['R10']['agreement_pct']}%) | R13 Agree={pair_data['representations']['R13']['agreement_count']:,} ({pair_data['representations']['R13']['agreement_pct']}%)")

    timings["Step 5 (GT Agreement)"] = round(time.time() - t0, 2)
    print(f"Step 5 completed in {timings['Step 5 (GT Agreement)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 6: Transformation Recovery Order
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 6: Transformation Recovery Order Analysis ---")
    recovery_order = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        recov_q = f"""
        WITH matched_pairs AS (
            SELECT
                a.r0 as a0, b.r0 as b0,
                a.r1 as a1, b.r1 as b1,
                a.r2 as a2, b.r2 as b2,
                a.r3 as a3, b.r3 as b3,
                a.r4 as a4, b.r4 as b4,
                a.r5 as a5, b.r5 as b5,
                a.r6 as a6, b.r6 as b6,
                a.r7 as a7, b.r7 as b7,
                a.r8 as a8, b.r8 as b8,
                a.r9 as a9, b.r9 as b9,
                a.r10 as a10, b.r10 as b10,
                a.r11 as a11, b.r11 as b11,
                a.r12 as a12, b.r12 as b12,
                a.r13 as a13, b.r13 as b13
            FROM gt
            JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
            JOIN {rep_b} b ON gt.matched_id = b.entity_id
        ),
        recovery_classified AS (
            SELECT
                CASE
                    WHEN a0 IS NULL OR b0 IS NULL THEN 'missing_address'
                    WHEN a0 = b0 THEN 'R0_raw_equal'
                    WHEN a1 = b1 THEN 'R1_trim'
                    WHEN a2 = b2 THEN 'R2_casefold'
                    WHEN a3 = b3 THEN 'R3_nfc'
                    WHEN a4 = b4 THEN 'R4_nfkc'
                    WHEN a5 = b5 THEN 'R5_trim_casefold'
                    WHEN a6 = b6 THEN 'R6_r5_nfc'
                    WHEN a7 = b7 THEN 'R7_r5_nfkc'
                    WHEN a8 = b8 THEN 'R8_whitespace_collapse'
                    WHEN a12 = b12 THEN 'R12_separator_canonical'
                    WHEN a13 = b13 THEN 'R13_separator_normalized'
                    WHEN a9 = b9 THEN 'R9_punctuation_insensitive'
                    WHEN a10 = b10 THEN 'R10_compact'
                    WHEN a11 = b11 THEN 'R11_diacritic'
                    ELSE 'still_unequal'
                END as first_recovery_step
            FROM matched_pairs
        )
        SELECT
            first_recovery_step,
            count(*) as link_count
        FROM recovery_classified
        GROUP BY first_recovery_step
        ORDER BY link_count DESC;
        """
        rows = con.execute(recov_q).fetchall()
        tot_links = gt_agreement[pair_name]["total_links_evaluated"]
        recov_dict = {}
        for step, cnt in rows:
            recov_dict[step] = {
                "link_count": cnt,
                "percentage": round((cnt / tot_links) * 100, 4) if tot_links else 0.0
            }
        recovery_order[pair_name] = recov_dict
        print(f"  {pair_name} Recovery Hierarchy: { {k: v['link_count'] for k, v in recov_dict.items()} }")

    timings["Step 6 (Recovery Order)"] = round(time.time() - t0, 2)
    print(f"Step 6 completed in {timings['Step 6 (Recovery Order)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 7: Missing-Address Ground Truth Analysis
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 7: Missing-Address Ground Truth Analysis ---")
    missing_address_gt = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        m_q = f"""
        WITH missing_pairs AS (
            SELECT
                (a.r0 IS NULL OR length(trim(a.r0)) = 0) as s1_missing,
                (b.r0 IS NULL OR length(trim(b.r0)) = 0) as target_missing
            FROM gt
            JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
            JOIN {rep_b} b ON gt.matched_id = b.entity_id
        )
        SELECT
            count(*) as total_links,
            count(*) FILTER (WHERE NOT s1_missing AND NOT target_missing) as both_present,
            count(*) FILTER (WHERE NOT s1_missing AND target_missing) as s1_present_target_missing,
            count(*) FILTER (WHERE s1_missing AND NOT target_missing) as s1_missing_target_present,
            count(*) FILTER (WHERE s1_missing AND target_missing) as both_missing
        FROM missing_pairs;
        """
        mr = con.execute(m_q).fetchone()
        assert mr is not None
        tot = mr[0]
        missing_address_gt[pair_name] = {
            "total_links": tot,
            "both_present": {"count": mr[1], "pct": round((mr[1] / tot) * 100, 4)},
            "s1_present_target_missing": {"count": mr[2], "pct": round((mr[2] / tot) * 100, 4)},
            "s1_missing_target_present": {"count": mr[3], "pct": round((mr[3] / tot) * 100, 4)},
            "both_missing": {"count": mr[4], "pct": round((mr[4] / tot) * 100, 4)}
        }
        print(f"  {pair_name}: Both Present={mr[1]:,} ({mr[1]/tot*100:.2f}%), S1 Present/Target Missing={mr[2]:,}, S1 Missing/Target Present={mr[3]:,}, Both Missing={mr[4]:,}")

    timings["Step 7 (Missing-Address GT)"] = round(time.time() - t0, 2)
    print(f"Step 7 completed in {timings['Step 7 (Missing-Address GT)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 8: Country Breakdown Analysis
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 8: Country Breakdown Analysis ---")
    country_agreement = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        c_q = f"""
        SELECT
            coalesce(a.country, 'Unknown') as country,
            count(*) as total_links,
            count(*) FILTER (WHERE a.r0 = b.r0 AND a.r0 IS NOT NULL AND b.r0 IS NOT NULL) as r0_agree,
            count(*) FILTER (WHERE a.r5 = b.r5 AND a.r5 IS NOT NULL AND b.r5 IS NOT NULL) as r5_agree,
            count(*) FILTER (WHERE a.r8 = b.r8 AND a.r8 IS NOT NULL AND b.r8 IS NOT NULL) as r8_agree,
            count(*) FILTER (WHERE a.r9 = b.r9 AND a.r9 IS NOT NULL AND b.r9 IS NOT NULL) as r9_agree,
            count(*) FILTER (WHERE a.r10 = b.r10 AND a.r10 IS NOT NULL AND b.r10 IS NOT NULL) as r10_agree,
            count(*) FILTER (WHERE a.r13 = b.r13 AND a.r13 IS NOT NULL AND b.r13 IS NOT NULL) as r13_agree
        FROM gt
        JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
        JOIN {rep_b} b ON gt.matched_id = b.entity_id
        GROUP BY a.country
        ORDER BY total_links DESC;
        """
        c_rows = con.execute(c_q).fetchall()
        c_dict = {}
        for r in c_rows:
            ctry = r[0]
            tot = r[1]
            c_dict[ctry] = {
                "total_links": tot,
                "R0_agree": r[2], "R0_pct": round((r[2]/tot)*100, 4) if tot else 0.0,
                "R5_agree": r[3], "R5_pct": round((r[3]/tot)*100, 4) if tot else 0.0,
                "R8_agree": r[4], "R8_pct": round((r[4]/tot)*100, 4) if tot else 0.0,
                "R9_agree": r[5], "R9_pct": round((r[5]/tot)*100, 4) if tot else 0.0,
                "R10_agree": r[6], "R10_pct": round((r[6]/tot)*100, 4) if tot else 0.0,
                "R13_agree": r[7], "R13_pct": round((r[7]/tot)*100, 4) if tot else 0.0
            }
        country_agreement[pair_name] = c_dict

    timings["Step 8 (Country Breakdown)"] = round(time.time() - t0, 2)
    print(f"Step 8 completed in {timings['Step 8 (Country Breakdown)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 9: Unicode / Script Breakdown
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 9: Unicode / Script Breakdown ---")

    df_addr_scripts = con.execute("""
        SELECT DISTINCT raw as business_address FROM unicode_addr_lookup
        UNION
        SELECT DISTINCT business_address FROM read_csv('train_source1.tsv', delim='\\t', header=true, all_varchar=true) WHERE business_address IS NOT NULL
    """).df()
    df_addr_scripts['script'] = df_addr_scripts['business_address'].apply(classify_script)
    con.register('addr_script_lookup_df', df_addr_scripts)
    con.execute("CREATE TEMP TABLE addr_script_lookup AS SELECT * FROM addr_script_lookup_df")

    script_agreement = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        s_q = f"""
        SELECT
            coalesce(sa.script, 'Latin') as s1_script,
            count(*) as total_links,
            count(*) FILTER (WHERE a.r0 = b.r0 AND a.r0 IS NOT NULL AND b.r0 IS NOT NULL) as r0_agree,
            count(*) FILTER (WHERE a.r5 = b.r5 AND a.r5 IS NOT NULL AND b.r5 IS NOT NULL) as r5_agree,
            count(*) FILTER (WHERE a.r8 = b.r8 AND a.r8 IS NOT NULL AND b.r8 IS NOT NULL) as r8_agree,
            count(*) FILTER (WHERE a.r9 = b.r9 AND a.r9 IS NOT NULL AND b.r9 IS NOT NULL) as r9_agree,
            count(*) FILTER (WHERE a.r10 = b.r10 AND a.r10 IS NOT NULL AND b.r10 IS NOT NULL) as r10_agree,
            count(*) FILTER (WHERE a.r13 = b.r13 AND a.r13 IS NOT NULL AND b.r13 IS NOT NULL) as r13_agree
        FROM gt
        JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
        JOIN {rep_b} b ON gt.matched_id = b.entity_id
        LEFT JOIN addr_script_lookup sa ON a.r0 = sa.business_address
        GROUP BY sa.script
        ORDER BY total_links DESC;
        """
        s_rows = con.execute(s_q).fetchall()
        s_dict = {}
        for r in s_rows:
            sc = r[0]
            tot = r[1]
            s_dict[sc] = {
                "total_links": tot,
                "R0_agree": r[2], "R0_pct": round((r[2]/tot)*100, 4) if tot else 0.0,
                "R5_agree": r[3], "R5_pct": round((r[3]/tot)*100, 4) if tot else 0.0,
                "R8_agree": r[4], "R8_pct": round((r[4]/tot)*100, 4) if tot else 0.0,
                "R9_agree": r[5], "R9_pct": round((r[5]/tot)*100, 4) if tot else 0.0,
                "R10_agree": r[6], "R10_pct": round((r[6]/tot)*100, 4) if tot else 0.0,
                "R13_agree": r[7], "R13_pct": round((r[7]/tot)*100, 4) if tot else 0.0
            }
        script_agreement[pair_name] = s_dict

    timings["Step 9 (Unicode / Script)"] = round(time.time() - t0, 2)
    print(f"Step 9 completed in {timings['Step 9 (Unicode / Script)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 10: Address Length vs Agreement & Token Structure
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 10: Address Length vs Agreement & Token Structure ---")
    length_analysis = {}

    for pair_name, src_b, rep_b in [("S1_to_S2", "s2", "s2_addr_rep"), ("S1_to_S3", "s3", "s3_addr_rep")]:
        len_q = f"""
        WITH bucketed AS (
            SELECT
                CASE
                    WHEN a.r0 IS NULL OR length(trim(a.r0)) = 0 THEN 'missing / 0'
                    WHEN length(a.r0) BETWEEN 1 AND 10 THEN '1-10'
                    WHEN length(a.r0) BETWEEN 11 AND 20 THEN '11-20'
                    WHEN length(a.r0) BETWEEN 21 AND 30 THEN '21-30'
                    WHEN length(a.r0) BETWEEN 31 AND 50 THEN '31-50'
                    WHEN length(a.r0) BETWEEN 51 AND 75 THEN '51-75'
                    WHEN length(a.r0) BETWEEN 76 AND 100 THEN '76-100'
                    WHEN length(a.r0) BETWEEN 101 AND 150 THEN '101-150'
                    ELSE '151+'
                END as length_bucket,
                a.r0 = b.r0 as r0_ag,
                a.r5 = b.r5 as r5_ag,
                a.r8 = b.r8 as r8_ag,
                a.r9 = b.r9 as r9_ag,
                a.r10 = b.r10 as r10_ag,
                a.r13 = b.r13 as r13_ag
            FROM gt
            JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
            JOIN {rep_b} b ON gt.matched_id = b.entity_id
        )
        SELECT
            length_bucket,
            count(*) as total_links,
            count(*) FILTER (WHERE r0_ag) as r0_agree,
            count(*) FILTER (WHERE r5_ag) as r5_agree,
            count(*) FILTER (WHERE r8_ag) as r8_agree,
            count(*) FILTER (WHERE r9_ag) as r9_agree,
            count(*) FILTER (WHERE r10_ag) as r10_agree,
            count(*) FILTER (WHERE r13_ag) as r13_agree
        FROM bucketed
        GROUP BY length_bucket
        ORDER BY min(case length_bucket when 'missing / 0' then 0 when '1-10' then 1 when '11-20' then 2 when '21-30' then 3 when '31-50' then 4 when '51-75' then 5 when '76-100' then 6 when '101-150' then 7 else 8 end);
        """
        len_rows = con.execute(len_q).fetchall()
        b_dict = {}
        for r in len_rows:
            b_name = r[0]
            tot = r[1]
            b_dict[b_name] = {
                "total_links": tot,
                "R0_agree": r[2], "R0_pct": round((r[2]/tot)*100, 4) if tot else 0.0,
                "R5_agree": r[3], "R5_pct": round((r[3]/tot)*100, 4) if tot else 0.0,
                "R8_agree": r[4], "R8_pct": round((r[4]/tot)*100, 4) if tot else 0.0,
                "R9_agree": r[5], "R9_pct": round((r[5]/tot)*100, 4) if tot else 0.0,
                "R10_agree": r[6], "R10_pct": round((r[6]/tot)*100, 4) if tot else 0.0,
                "R13_agree": r[7], "R13_pct": round((r[7]/tot)*100, 4) if tot else 0.0
            }
        length_analysis[pair_name] = b_dict

    # Token structure analysis per source
    token_structure = {}
    for src, fname in [("s1", "train_source1.tsv"), ("s2", "train_source2.tsv"), ("s3", "train_source3.tsv")]:
        tok_q = f"""
        WITH tokenized AS (
            SELECT
                business_address,
                length(trim(business_address)) - length(replace(trim(business_address), ' ', '')) + 1 as approx_token_count
            FROM read_csv('{fname}', delim='\\t', header=true, all_varchar=true)
            WHERE business_address IS NOT NULL AND length(trim(business_address)) > 0
        )
        SELECT
            round(avg(approx_token_count), 2) as avg_tokens,
            quantile_cont(approx_token_count, 0.50) as median_tokens,
            quantile_cont(approx_token_count, 0.90) as p90_tokens,
            quantile_cont(approx_token_count, 0.99) as p99_tokens,
            max(approx_token_count) as max_tokens
        FROM tokenized;
        """
        tok_r = con.execute(tok_q).fetchone()
        assert tok_r is not None
        token_structure[src] = {
            "avg_token_count": tok_r[0],
            "median_token_count": tok_r[1],
            "p90_token_count": tok_r[2],
            "p99_token_count": tok_r[3],
            "max_token_count": tok_r[4]
        }

    timings["Step 10 (Length / Structure)"] = round(time.time() - t0, 2)
    print(f"Step 10 completed in {timings['Step 10 (Length / Structure)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 11: Cross-Source Address Value Overlap
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 11: Cross-Source Address Representation Overlap ---")

    major_reps = ["r0", "r2", "r8", "r9", "r10", "r13"]
    rep_overlap_results = {}

    for col in major_reps:
        rep_label = col.upper()
        overlap_q = f"""
        WITH s1_distinct AS (SELECT DISTINCT {col} as val FROM s1_addr_rep WHERE {col} IS NOT NULL AND length(trim({col})) > 0),
             s2_distinct AS (SELECT DISTINCT {col} as val FROM s2_addr_rep WHERE {col} IS NOT NULL AND length(trim({col})) > 0),
             s3_distinct AS (SELECT DISTINCT {col} as val FROM s3_addr_rep WHERE {col} IS NOT NULL AND length(trim({col})) > 0)
        SELECT
            (SELECT count(*) FROM s1_distinct) as s1_count,
            (SELECT count(*) FROM s2_distinct) as s2_count,
            (SELECT count(*) FROM s3_distinct) as s3_count,
            (SELECT count(*) FROM (SELECT val FROM s1_distinct INTERSECT SELECT val FROM s2_distinct)) as s1_s2_intersect,
            (SELECT count(*) FROM (SELECT val FROM s1_distinct INTERSECT SELECT val FROM s3_distinct)) as s1_s3_intersect,
            (SELECT count(*) FROM (SELECT val FROM s2_distinct INTERSECT SELECT val FROM s3_distinct)) as s2_s3_intersect,
            (SELECT count(*) FROM (SELECT val FROM s1_distinct INTERSECT SELECT val FROM s2_distinct INTERSECT SELECT val FROM s3_distinct)) as s1_s2_s3_intersect;
        """
        ov_row = con.execute(overlap_q).fetchone()
        assert ov_row is not None
        rep_overlap_results[rep_label] = {
            "s1_distinct": ov_row[0],
            "s2_distinct": ov_row[1],
            "s3_distinct": ov_row[2],
            "s1_intersect_s2": ov_row[3],
            "s1_intersect_s3": ov_row[4],
            "s2_intersect_s3": ov_row[5],
            "s1_s2_s3_intersect": ov_row[6]
        }
        print(f"  {rep_label} Overlap: S1={ov_row[0]:,}, S2={ov_row[1]:,}, S3={ov_row[2]:,} | S1∩S2={ov_row[3]:,}, S1∩S3={ov_row[4]:,}, 3-Way={ov_row[6]:,}")

    timings["Step 11 (Cross-Source Overlap)"] = round(time.time() - t0, 2)
    print(f"Step 11 completed in {timings['Step 11 (Cross-Source Overlap)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 12: Collision & High-Frequency Address Audit
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 12: Collision & High-Frequency Address Audit ---")
    high_freq_addresses = {}

    for src in ["s1", "s2", "s3"]:
        hf_q = f"""
        SELECT
            r0 as address,
            count(*) as freq,
            count(DISTINCT country) as country_count,
            string_agg(DISTINCT country, ', ') as countries
        FROM {src}_addr_rep
        WHERE r0 IS NOT NULL AND length(trim(r0)) > 0
        GROUP BY r0
        ORDER BY freq DESC
        LIMIT 10;
        """
        hf_rows = con.execute(hf_q).fetchall()
        high_freq_addresses[src] = [
            {"address": r[0], "frequency": r[1], "country_count": r[2], "countries": r[3]}
            for r in hf_rows
        ]

    timings["Step 12 (Collision / High Frequency)"] = round(time.time() - t0, 2)
    print(f"Step 12 completed in {timings['Step 12 (Collision / High Frequency)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 13: Disagreement Taxonomy & Bounded Representative Evidence
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 13: Disagreement Taxonomy & Representative Evidence ---")

    tax_q = f"""
    SELECT
        a.r0 as s1_addr,
        b.r0 as s2_addr,
        a.country as s1_country,
        sa.script as s1_script,
        sb.script as s2_script,
        a.r1 = b.r1 as trim_eq,
        a.r2 = b.r2 as case_eq,
        a.r5 = b.r5 as trim_case_eq,
        a.r8 = b.r8 as ws_collapse_eq,
        a.r9 = b.r9 as punct_eq,
        a.r10 = b.r10 as compact_eq,
        a.r12 = b.r12 as sep_canon_eq,
        a.r13 = b.r13 as sep_norm_eq
    FROM gt
    JOIN s1_addr_rep a ON gt.source1_entity_id = a.entity_id
    JOIN s2_addr_rep b ON gt.matched_id = b.entity_id
    LEFT JOIN addr_script_lookup sa ON a.r0 = sa.business_address
    LEFT JOIN addr_script_lookup sb ON b.r0 = sb.business_address
    WHERE a.r0 != b.r0 AND a.r0 IS NOT NULL AND b.r0 IS NOT NULL
    LIMIT 2000;
    """
    tax_rows = con.execute(tax_q).fetchall()

    taxonomy_categories = {
        "A_case_difference": [],
        "B_leading_trailing_whitespace": [],
        "C_internal_whitespace": [],
        "D_punctuation_difference": [],
        "E_separator_variation": [],
        "F_numeric_formatting": [],
        "G_script_difference": [],
        "H_multiple_differences": [],
        "I_still_different_after_representations": []
    }

    for r in tax_rows:
        s1_a, s2_a, ctry, _, _, trim_eq, case_eq, tc_eq, ws_eq, punc_eq, comp_eq, sep_c_eq, sep_n_eq = r
        s1_sc = classify_script(s1_a)
        s2_sc = classify_script(s2_a)
        ex = {"s1_address": s1_a, "matched_address": s2_a, "country": ctry, "s1_script": s1_sc, "matched_script": s2_sc}

        is_script_diff = (s1_sc != s2_sc and s1_sc not in ("ASCII/Punct/Digit", "Empty/Null") and s2_sc not in ("ASCII/Punct/Digit", "Empty/Null"))

        if is_script_diff:
            if len(taxonomy_categories["G_script_difference"]) < 10:
                taxonomy_categories["G_script_difference"].append(ex)
        elif case_eq:
            if len(taxonomy_categories["A_case_difference"]) < 10:
                taxonomy_categories["A_case_difference"].append(ex)
        elif trim_eq:
            if len(taxonomy_categories["B_leading_trailing_whitespace"]) < 10:
                taxonomy_categories["B_leading_trailing_whitespace"].append(ex)
        elif ws_eq:
            if len(taxonomy_categories["C_internal_whitespace"]) < 10:
                taxonomy_categories["C_internal_whitespace"].append(ex)
        elif sep_c_eq or sep_n_eq:
            if len(taxonomy_categories["E_separator_variation"]) < 10:
                taxonomy_categories["E_separator_variation"].append(ex)
        elif punc_eq:
            if len(taxonomy_categories["D_punctuation_difference"]) < 10:
                taxonomy_categories["D_punctuation_difference"].append(ex)
        elif comp_eq:
            if len(taxonomy_categories["H_multiple_differences"]) < 10:
                taxonomy_categories["H_multiple_differences"].append(ex)
        else:
            if len(taxonomy_categories["I_still_different_after_representations"]) < 10:
                taxonomy_categories["I_still_different_after_representations"].append(ex)

    timings["Step 13 (Disagreement Taxonomy)"] = round(time.time() - t0, 2)
    print(f"Step 13 completed in {timings['Step 13 (Disagreement Taxonomy)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 14: High-Resolution Visualizations Generation
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 14: Generating High-Resolution Diagnostic Figures ---")

    rep_names = [f"R{i}" for i in range(14)]

    # Figure 19: Address Representation Effects (Distinct Reduction vs Records Changed)
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    s2_distinct_red = [representation_effects["s2"][r]["distinct_reduction_pct"] for r in rep_names]
    s3_distinct_red = [representation_effects["s3"][r]["distinct_reduction_pct"] for r in rep_names]

    x = np.arange(len(rep_names))
    width = 0.35
    ax.bar(x - width/2, s2_distinct_red, width, label='Source 2 Distinct Reduction %', color='#1f77b4', alpha=0.85)
    ax.bar(x + width/2, s3_distinct_red, width, label='Source 3 Distinct Reduction %', color='#ff7f0e', alpha=0.85)
    ax.set_xlabel('Diagnostic Address Representation (R0 to R13)', fontweight='bold')
    ax.set_ylabel('Distinct Address Space Reduction (%)', fontweight='bold')
    ax.set_title('Figure 19: Address Representation Space Reduction (R0 to R13)', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(rep_names)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig19_path = os.path.join(FIGURES_DIR, "19_address_representation_effects.png")
    plt.savefig(fig19_path, dpi=300)
    plt.close()
    print(f"  Saved Figure 19: {fig19_path}")

    # Figure 20: Ground Truth Positive Agreement by Representation
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    s1_s2_agree = [gt_agreement["S1_to_S2"]["representations"][r]["agreement_pct"] for r in rep_names]
    s1_s3_agree = [gt_agreement["S1_to_S3"]["representations"][r]["agreement_pct"] for r in rep_names]

    ax.plot(rep_names, s1_s2_agree, marker='o', linewidth=2.5, color='#2ca02c', label='S1 → S2 Ground Truth Agreement %')
    ax.plot(rep_names, s1_s3_agree, marker='s', linewidth=2.5, color='#d62728', label='S1 → S3 Ground Truth Agreement %')
    for i, txt in enumerate(s1_s2_agree):
        ax.annotate(f"{txt:.1f}%", (i, s1_s2_agree[i] + 0.6), fontsize=8, ha='center', color='#2ca02c')
    for i, txt in enumerate(s1_s3_agree):
        ax.annotate(f"{txt:.1f}%", (i, s1_s3_agree[i] - 1.2), fontsize=8, ha='center', color='#d62728')
    ax.set_xlabel('Diagnostic Address Representation Ladder', fontweight='bold')
    ax.set_ylabel('Exact Ground Truth Agreement Rate (%)', fontweight='bold')
    ax.set_title('Figure 20: Address Agreement Recovery Across Diagnostic Ladder on Known GT Links', fontweight='bold', fontsize=12)
    ax.set_ylim(0, max(max(s1_s2_agree), max(s1_s3_agree)) + 6)
    ax.legend(loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig20_path = os.path.join(FIGURES_DIR, "20_address_positive_agreement_by_representation.png")
    plt.savefig(fig20_path, dpi=300)
    plt.close()
    print(f"  Saved Figure 20: {fig20_path}")

    # Figure 21: Address Collision & Maximum Frequency
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    s2_max_freq = [representation_effects["s2"][r]["max_frequency"] for r in rep_names]
    s3_max_freq = [representation_effects["s3"][r]["max_frequency"] for r in rep_names]

    ax.plot(rep_names, s2_max_freq, marker='^', linewidth=2, color='#9467bd', label='S2 Maximum Collision Frequency')
    ax.plot(rep_names, s3_max_freq, marker='v', linewidth=2, color='#8c564b', label='S3 Maximum Collision Frequency')
    ax.set_yscale('log')
    ax.set_xlabel('Diagnostic Address Representation', fontweight='bold')
    ax.set_ylabel('Maximum Single Representation Frequency (Log Scale)', fontweight='bold')
    ax.set_title('Figure 21: Address Collision Frequency Concentration Across Representations', fontweight='bold', fontsize=12)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig21_path = os.path.join(FIGURES_DIR, "21_address_collision_frequency.png")
    plt.savefig(fig21_path, dpi=300)
    plt.close()
    print(f"  Saved Figure 21: {fig21_path}")

    # Figure 22: Address Length vs Agreement Rate
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    buckets = list(length_analysis["S1_to_S2"].keys())
    s1_s2_r0_len = [length_analysis["S1_to_S2"][b]["R0_pct"] for b in buckets]
    s1_s2_r5_len = [length_analysis["S1_to_S2"][b]["R5_pct"] for b in buckets]
    s1_s2_r10_len = [length_analysis["S1_to_S2"][b]["R10_pct"] for b in buckets]
    s1_s2_r13_len = [length_analysis["S1_to_S2"][b]["R13_pct"] for b in buckets]

    x = np.arange(len(buckets))
    w = 0.20
    ax.bar(x - 1.5*w, s1_s2_r0_len, w, label='R0 (RAW)', color='#7f7f7f', alpha=0.85)
    ax.bar(x - 0.5*w, s1_s2_r5_len, w, label='R5 (Trim + Lower)', color='#1f77b4', alpha=0.85)
    ax.bar(x + 0.5*w, s1_s2_r13_len, w, label='R13 (Sep-Norm)', color='#2ca02c', alpha=0.85)
    ax.bar(x + 1.5*w, s1_s2_r10_len, w, label='R10 (Compact)', color='#d62728', alpha=0.85)
    ax.set_xlabel('Raw Business Address Character Length Bucket', fontweight='bold')
    ax.set_ylabel('S1 → S2 Ground Truth Agreement Rate (%)', fontweight='bold')
    ax.set_title('Figure 22: Address Ground Truth Agreement Recovery by Address Length', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(buckets, rotation=20)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig22_path = os.path.join(FIGURES_DIR, "22_address_length_vs_agreement.png")
    plt.savefig(fig22_path, dpi=300)
    plt.close()
    print(f"  Saved Figure 22: {fig22_path}")

    # Figure 23: Address Numeric Structure
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    sources = ["S1", "S2", "S3"]
    digits_pct = [numeric_structure[s.lower()]["has_digit_pct"] for s in sources]
    house_pct = [numeric_structure[s.lower()]["diagnostic_patterns"]["leading_house_number"]["pct"] for s in sources]
    postal_pct = [numeric_structure[s.lower()]["diagnostic_patterns"]["postal_code_pattern"]["pct"] for s in sources]

    x = np.arange(len(sources))
    w = 0.25
    ax.bar(x - w, digits_pct, w, label='Contains Digits (%)', color='#3b528b', alpha=0.85)
    ax.bar(x, house_pct, w, label='Leading House Number Pattern (%)', color='#21918c', alpha=0.85)
    ax.bar(x + w, postal_pct, w, label='Postal Code Pattern (%)', color='#5ec962', alpha=0.85)
    ax.set_xlabel('Source Dataset', fontweight='bold')
    ax.set_ylabel('Prevalence Rate (%)', fontweight='bold')
    ax.set_title('Figure 23: Numeric and Structural Pattern Distribution in Raw Addresses', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(sources)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig23_path = os.path.join(FIGURES_DIR, "23_address_numeric_structure.png")
    plt.savefig(fig23_path, dpi=300)
    plt.close()
    print(f"  Saved Figure 23: {fig23_path}")

    timings["Step 14 (Figures)"] = round(time.time() - t0, 2)
    print(f"Step 14 completed in {timings['Step 14 (Figures)']:.2f} sec")

    # ------------------------------------------------------------
    # STEP 15: Quality Gate & Deterministic Assertions (PASS 1 to 20)
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- Step 15: Quality Gate Assertions ---")
    quality_gate_results = {}

    quality_gate_results["PASS_01_raw_sha256_pre_verified"] = pass_1
    quality_gate_results["PASS_02_expected_row_counts_verified"] = pass_2
    quality_gate_results["PASS_03_required_schema_verified"] = pass_3

    # PASS 4: Address missingness reconciled
    p4 = (
        baseline_stats["s1"]["total_missing_records"] == 0 and
        baseline_stats["s2"]["total_missing_records"] == 168967 and
        baseline_stats["s3"]["total_missing_records"] == 175916 and
        baseline_stats["s1"]["total_records"] == baseline_stats["s1"]["non_missing_records"] + baseline_stats["s1"]["total_missing_records"]
    )
    quality_gate_results["PASS_04_address_missingness_reconciled"] = p4

    # PASS 5: Raw distinct accounting
    p5 = (
        baseline_stats["s1"]["distinct_raw_addresses"] == baseline_stats["s1"]["singleton_addresses"] + baseline_stats["s1"]["repeated_addresses"] and
        baseline_stats["s2"]["distinct_raw_addresses"] == baseline_stats["s2"]["singleton_addresses"] + baseline_stats["s2"]["repeated_addresses"] and
        baseline_stats["s3"]["distinct_raw_addresses"] == baseline_stats["s3"]["singleton_addresses"] + baseline_stats["s3"]["repeated_addresses"]
    )
    quality_gate_results["PASS_05_raw_distinct_accounting_reconciled"] = p5

    # PASS 6: Representation definitions validated
    p6 = len(REPRESENTATION_DEFINITIONS) == 14 and all(f"R{i}" in REPRESENTATION_DEFINITIONS for i in range(14))
    quality_gate_results["PASS_06_representation_definitions_validated"] = p6

    # PASS 7: Representation changed accounting
    p7 = all(
        representation_effects[src][r]["records_changed"] <= representation_effects[src][r]["records_evaluated"]
        for src in ["s1", "s2", "s3"] for r in rep_names
    )
    quality_gate_results["PASS_07_representation_changed_accounting_reconciled"] = p7

    # PASS 8: Representation distinct accounting
    p8 = all(
        representation_effects[src][r]["distinct_representations"] <= baseline_stats[src]["distinct_raw_addresses"]
        for src in ["s1", "s2", "s3"] for r in rep_names
    )
    quality_gate_results["PASS_08_representation_distinct_accounting_reconciled"] = p8

    # PASS 9: Representation frequency reconciled
    p9 = all(
        representation_effects[src][r]["distinct_representations"] == representation_effects[src][r]["singleton_representations"] + representation_effects[src][r]["repeated_representations"]
        for src in ["s1", "s2", "s3"] for r in rep_names
    )
    quality_gate_results["PASS_09_representation_frequency_reconciled"] = p9

    # PASS 10: Collision percentiles reconciled
    p10 = all(
        representation_effects[src][r]["collision_percentiles"]["p50"] <= representation_effects[src][r]["collision_percentiles"]["p90"] <= representation_effects[src][r]["collision_percentiles"]["max"]
        for src in ["s1", "s2", "s3"] for r in rep_names
    )
    quality_gate_results["PASS_10_collision_percentiles_reconciled"] = p10

    # PASS 11: GT S1->S2 cardinality
    p11 = gt_agreement["S1_to_S2"]["total_links_evaluated"] == 3693619
    quality_gate_results["PASS_11_gt_s1_s2_cardinality_reconciled"] = p11

    # PASS 12: GT S1->S3 cardinality
    p12 = gt_agreement["S1_to_S3"]["total_links_evaluated"] == 3944746
    quality_gate_results["PASS_12_gt_s1_s3_cardinality_reconciled"] = p12

    # PASS 13: Positive link agreement valid
    p13 = all(
        gt_agreement[p]["representations"]["R0"]["agreement_count"] <= gt_agreement[p]["representations"]["R10"]["agreement_count"]
        for p in ["S1_to_S2", "S1_to_S3"]
    )
    quality_gate_results["PASS_13_positive_link_agreement_reconciled"] = p13

    # PASS 14: Transformation recovery reconciled
    p14_checks = []
    for p in ["S1_to_S2", "S1_to_S3"]:
        tot_rec = sum(v["link_count"] for v in recovery_order[p].values())
        p14_checks.append(tot_rec == gt_agreement[p]["total_links_evaluated"])
    p14 = all(p14_checks)
    quality_gate_results["PASS_14_transformation_recovery_reconciled"] = p14

    # PASS 15: Missing address GT reconciled
    p15_checks = []
    for p in ["S1_to_S2", "S1_to_S3"]:
        m = missing_address_gt[p]
        tot_m = m["both_present"]["count"] + m["s1_present_target_missing"]["count"] + m["s1_missing_target_present"]["count"] + m["both_missing"]["count"]
        p15_checks.append(tot_m == gt_agreement[p]["total_links_evaluated"])
    p15 = all(p15_checks)
    quality_gate_results["PASS_15_missing_address_gt_reconciled"] = p15

    # PASS 16: Country breakdown reconciled
    p16_checks = []
    for p in ["S1_to_S2", "S1_to_S3"]:
        tot_c = sum(v["total_links"] for v in country_agreement[p].values())
        p16_checks.append(tot_c == gt_agreement[p]["total_links_evaluated"])
    p16 = all(p16_checks)
    quality_gate_results["PASS_16_country_breakdown_reconciled"] = p16

    # PASS 17: Unicode script breakdown reconciled
    p17_checks = []
    for p in ["S1_to_S2", "S1_to_S3"]:
        tot_s = sum(v["total_links"] for v in script_agreement[p].values())
        p17_checks.append(tot_s == gt_agreement[p]["total_links_evaluated"])
    p17 = all(p17_checks)
    quality_gate_results["PASS_17_unicode_script_breakdown_reconciled"] = p17

    # PASS 18: Cross-source overlap reconciled
    p18 = all(
        rep_overlap_results[r]["s1_s2_s3_intersect"] <= rep_overlap_results[r]["s1_intersect_s2"]
        for r in ["R0", "R2", "R8", "R9", "R10", "R13"]
    )
    quality_gate_results["PASS_18_cross_source_overlap_reconciled"] = p18

    # PASS 19: Representative examples valid
    p19 = len(taxonomy_categories["A_case_difference"]) > 0 or len(taxonomy_categories["I_still_different_after_representations"]) > 0
    quality_gate_results["PASS_19_representative_examples_valid"] = p19

    # PASS 20: Post-audit Raw SHA-256 Hashes verification
    print("\n--- Post-Audit Raw File SHA-256 Hash Verification ---")
    post_hashes = {}
    pass_20_checks = []
    for fname, path in files.items():
        sha_post = compute_sha256(path)
        post_hashes[fname] = sha_post
        pass_20_checks.append(sha_post == EXPECTED_HASHES[fname])
        print(f"  {fname}: SHA256 Post={sha_post} [{'MATCH' if sha_post == EXPECTED_HASHES[fname] else 'MISMATCH'}]")
    pass_20 = all(pass_20_checks)
    quality_gate_results["PASS_20_raw_sha256_post_verified"] = pass_20

    timings["Step 15 (Quality Gates)"] = round(time.time() - t0, 2)
    print(f"Step 15 completed in {timings['Step 15 (Quality Gates)']:.2f} sec")

    total_runtime = round(time.time() - t_global_start, 2)
    timings["TOTAL"] = total_runtime

    print("\n--- Quality Gate Summary ---")
    for k, v in quality_gate_results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")

    all_passed = all(quality_gate_results.values())
    if not all_passed:
        raise ValueError("CRITICAL QUALITY GATE FAILURE: One or more assertions failed!")

    # ------------------------------------------------------------
    # Write JSON & Markdown Reports
    # ------------------------------------------------------------
    print("\n--- Writing JSON & Markdown Reports ---")

    full_report_data = {
        "project": "Amazon ML Challenge 2026 — Business Entity Resolution",
        "phase": "1.6 — Address Representation Audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_clarifications": {
            "audit_philosophy": "Audit-only measurement of diagnostic address representations on known GT positive links and source populations. No cleaning, no permanent columns, no candidate generation, no geocoding, no ML."
        },
        "raw_file_inventory": file_inventory,
        "schema_inventory": schema_inventory,
        "row_counts": row_counts,
        "baseline_address_statistics": baseline_stats,
        "raw_address_structure": raw_structure,
        "numeric_structure": numeric_structure,
        "token_structure": token_structure,
        "representation_definitions": REPRESENTATION_DEFINITIONS,
        "representation_effects": representation_effects,
        "ground_truth_positive_link_agreement": gt_agreement,
        "transformation_recovery": recovery_order,
        "missing_address_gt": missing_address_gt,
        "country_agreement": country_agreement,
        "script_agreement": script_agreement,
        "length_analysis": length_analysis,
        "high_frequency_addresses": high_freq_addresses,
        "cross_source_representation_overlap": rep_overlap_results,
        "disagreement_taxonomy": taxonomy_categories,
        "timings": timings,
        "quality_gate_results": quality_gate_results,
        "execution_time_seconds": total_runtime
    }

    with open(JSON_OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(full_report_data, f, indent=2)
    print(f"  Saved structured JSON report: {JSON_OUT_PATH}")

    md_content = generate_markdown_report(full_report_data)
    with open(MD_OUT_PATH, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"  Saved comprehensive Markdown report: {MD_OUT_PATH}")

    print("\n============================================================")
    print(f"Phase 1.6 Address Representation Audit completed in {total_runtime:.2f} seconds.")
    print("============================================================")
    for k, v in quality_gate_results.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print("\nRaw data hashes unchanged.")
    print("No raw files modified.")
    print("No permanent normalized data created.")
    print("No blocking performed.")
    print("No candidate generation performed.")
    print("No matching performed.")
    print("No ML performed.")


def generate_markdown_report(d):
    rd = d["raw_file_inventory"]
    bs = d["baseline_address_statistics"]
    rs = d["raw_address_structure"]
    ns = d["numeric_structure"]
    ts = d["token_structure"]
    reps = d["representation_effects"]
    gt = d["ground_truth_positive_link_agreement"]
    rec = d["transformation_recovery"]
    mg = d["missing_address_gt"]
    ca = d["country_agreement"]
    sa = d["script_agreement"]
    la = d["length_analysis"]
    hfa = d["high_frequency_addresses"]
    ov = d["cross_source_representation_overlap"]
    qg = d["quality_gate_results"]
    tm = d["timings"]

    md = f"""# Phase 1.6 — Address Representation Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): {d["timestamp_utc"]}*  
*Total Population Evaluated: {d["row_counts"]["train_source1.tsv"] + d["row_counts"]["train_source2.tsv"] + d["row_counts"]["train_source3.tsv"]:,} Source Records | {gt["S1_to_S2"]["total_links_evaluated"] + gt["S1_to_S3"]["total_links_evaluated"]:,} Ground Truth Links*

---

## 1. Executive Summary

Phase 1.6 performs an exhaustive, population-scale, audit-only analysis of `business_address` representation variability across `train_source1.tsv` (S1), `train_source2.tsv` (S2), and `train_source3.tsv` (S3), alongside empirical agreement measurement on known Ground Truth positive links.

### Key Measured Insights:
1. **Raw Baseline Agreement**:
   - Exact raw string agreement (R0) on known GT positive links is **{gt["S1_to_S2"]["representations"]["R0"]["agreement_pct"]}%** for S1 $\\to$ S2 ({gt["S1_to_S2"]["representations"]["R0"]["agreement_count"]:,} / {gt["S1_to_S2"]["total_links_evaluated"]:,} links) and **{gt["S1_to_S3"]["representations"]["R0"]["agreement_pct"]}%** for S1 $\\to$ S3 ({gt["S1_to_S3"]["representations"]["R0"]["agreement_count"]:,} / {gt["S1_to_S3"]["total_links_evaluated"]:,} links).
   - Raw addresses contain significant formatting, casing, punctuation, and separator variations across data sources.
2. **Representation Ladder Recovery**:
   - **R5 (Trim + Lowercase)** increases agreement by **+{gt["S1_to_S2"]["representations"]["R5"]["absolute_diff_vs_R0_pp"]} pp** on S1 $\\to$ S2 (reaching {gt["S1_to_S2"]["representations"]["R5"]["agreement_pct"]}%) and **+{gt["S1_to_S3"]["representations"]["R5"]["absolute_diff_vs_R0_pp"]} pp** on S1 $\\to$ S3 (reaching {gt["S1_to_S3"]["representations"]["R5"]["agreement_pct"]}%).
   - **R13 (Separator-Normalized)** achieves **{gt["S1_to_S2"]["representations"]["R13"]["agreement_pct"]}%** agreement on S1 $\\to$ S2 (+{gt["S1_to_S2"]["representations"]["R13"]["absolute_diff_vs_R0_pp"]} pp vs R0) and **{gt["S1_to_S3"]["representations"]["R13"]["agreement_pct"]}%** on S1 $\\to$ S3 (+{gt["S1_to_S3"]["representations"]["R13"]["absolute_diff_vs_R0_pp"]} pp vs R0).
   - **R10 (Compact: Alphanumeric Only with Digits Preserved)** achieves **{gt["S1_to_S2"]["representations"]["R10"]["agreement_pct"]}%** agreement on S1 $\\to$ S2 (+{gt["S1_to_S2"]["representations"]["R10"]["absolute_diff_vs_R0_pp"]} pp vs R0) and **{gt["S1_to_S3"]["representations"]["R10"]["agreement_pct"]}%** on S1 $\\to$ S3 (+{gt["S1_to_S3"]["representations"]["R10"]["absolute_diff_vs_R0_pp"]} pp vs R0).
3. **Numeric Information Integrity**:
   - Over **{ns["s1"]["has_digit_pct"]}%** of S1, **{ns["s2"]["has_digit_pct"]}%** of S2, and **{ns["s3"]["has_digit_pct"]}%** of S3 addresses contain numeric digits (house numbers, suite/unit numbers, postal codes). Digits are preserved across all representations to prevent false entity collisions.
4. **Missingness on Ground Truth Links**:
   - On S1 $\\to$ S2, **{mg["S1_to_S2"]["both_present"]["pct"]}%** of positive pairs have complete addresses in both sources, while **{mg["S1_to_S2"]["s1_present_target_missing"]["pct"] + mg["S1_to_S2"]["s1_missing_target_present"]["pct"] + mg["S1_to_S2"]["both_missing"]["pct"]:.3f}%** have at least one missing address.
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
| `train_source1.tsv` | {rd["train_source1.tsv"]["size_mb"]} MB | `{rd["train_source1.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source1.tsv"]}` | **IMMUTABLE PASS** |
| `train_source2.tsv` | {rd["train_source2.tsv"]["size_mb"]} MB | `{rd["train_source2.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source2.tsv"]}` | **IMMUTABLE PASS** |
| `train_source3.tsv` | {rd["train_source3.tsv"]["size_mb"]} MB | `{rd["train_source3.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source3.tsv"]}` | **IMMUTABLE PASS** |
| `train_ground_truth.tsv` | {rd["train_ground_truth.tsv"]["size_mb"]} MB | `{rd["train_ground_truth.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_ground_truth.tsv"]}` | **IMMUTABLE PASS** |

---

## 4. Raw Address Baseline

Population census of `business_address` across all three source datasets:

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Total Records** | {bs["s1"]["total_records"]:,} | {bs["s2"]["total_records"]:,} | {bs["s3"]["total_records"]:,} |
| **Non-Missing Records** | {bs["s1"]["non_missing_records"]:,} ({bs["s1"]["non_missing_pct"]}%) | {bs["s2"]["non_missing_records"]:,} ({bs["s2"]["non_missing_pct"]}%) | {bs["s3"]["non_missing_records"]:,} ({bs["s3"]["non_missing_pct"]}%) |
| **Total Missing Records** | {bs["s1"]["total_missing_records"]:,} ({bs["s1"]["total_missing_pct"]}%) | {bs["s2"]["total_missing_records"]:,} ({bs["s2"]["total_missing_pct"]}%) | {bs["s3"]["total_missing_records"]:,} ({bs["s3"]["total_missing_pct"]}%) |
| **Distinct Raw Addresses** | {bs["s1"]["distinct_raw_addresses"]:,} | {bs["s2"]["distinct_raw_addresses"]:,} | {bs["s3"]["distinct_raw_addresses"]:,} |
| **Singleton Addresses (Freq = 1)** | {bs["s1"]["singleton_addresses"]:,} | {bs["s2"]["singleton_addresses"]:,} | {bs["s3"]["singleton_addresses"]:,} |
| **Repeated Addresses (Freq > 1)** | {bs["s1"]["repeated_addresses"]:,} | {bs["s2"]["repeated_addresses"]:,} | {bs["s3"]["repeated_addresses"]:,} |
| **Maximum Raw Frequency** | {bs["s1"]["max_raw_freq"]:,} | {bs["s2"]["max_raw_freq"]:,} | {bs["s3"]["max_raw_freq"]:,} |
| **Char Length (Min / Mean / Median)** | {bs["s1"]["length_distribution"]["min"]} / {bs["s1"]["length_distribution"]["mean"]} / {bs["s1"]["length_distribution"]["median"]} | {bs["s2"]["length_distribution"]["min"]} / {bs["s2"]["length_distribution"]["mean"]} / {bs["s2"]["length_distribution"]["median"]} | {bs["s3"]["length_distribution"]["min"]} / {bs["s3"]["length_distribution"]["mean"]} / {bs["s3"]["length_distribution"]["median"]} |
| **Char Length (P90 / P95 / P99 / Max)** | {bs["s1"]["length_distribution"]["p90"]} / {bs["s1"]["length_distribution"]["p95"]} / {bs["s1"]["length_distribution"]["p99"]} / {bs["s1"]["length_distribution"]["max"]} | {bs["s2"]["length_distribution"]["p90"]} / {bs["s2"]["length_distribution"]["p95"]} / {bs["s2"]["length_distribution"]["p99"]} / {bs["s2"]["length_distribution"]["max"]} | {bs["s3"]["length_distribution"]["p90"]} / {bs["s3"]["length_distribution"]["p95"]} / {bs["s3"]["length_distribution"]["p99"]} / {bs["s3"]["length_distribution"]["max"]} |

---

## 5. Address Missingness Breakdown

| Missingness Category | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Parser NULL** | {bs["s1"]["null_records"]:,} ({bs["s1"]["null_pct"]}%) | {bs["s2"]["null_records"]:,} ({bs["s2"]["null_pct"]}%) | {bs["s3"]["null_records"]:,} ({bs["s3"]["null_pct"]}%) |
| **Empty String (`len = 0`)** | {bs["s1"]["empty_records"]:,} ({bs["s1"]["empty_pct"]}%) | {bs["s2"]["empty_records"]:,} ({bs["s2"]["empty_pct"]}%) | {bs["s3"]["empty_records"]:,} ({bs["s3"]["empty_pct"]}%) |
| **Whitespace-Only (`len > 0`)** | {bs["s1"]["whitespace_only_records"]:,} ({bs["s1"]["whitespace_only_pct"]}%) | {bs["s2"]["whitespace_only_records"]:,} ({bs["s2"]["whitespace_only_pct"]}%) | {bs["s3"]["whitespace_only_records"]:,} ({bs["s3"]["whitespace_only_pct"]}%) |
| **Total Missing Addresses** | **{bs["s1"]["total_missing_records"]:,} ({bs["s1"]["total_missing_pct"]}%)** | **{bs["s2"]["total_missing_records"]:,} ({bs["s2"]["total_missing_pct"]}%)** | **{bs["s3"]["total_missing_records"]:,} ({bs["s3"]["total_missing_pct"]}%)** |

---

## 6. Structural Characteristics

| Dimension | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :--- | :---: | :---: | :---: |
| **ASCII-Only Content** | {rs["s1"]["ascii_only"]["records"]:,} ({rs["s1"]["ascii_only"]["pct"]}%) | {rs["s2"]["ascii_only"]["records"]:,} ({rs["s2"]["ascii_only"]["pct"]}%) | {rs["s3"]["ascii_only"]["records"]:,} ({rs["s3"]["ascii_only"]["pct"]}%) |
| **Non-ASCII Content** | {rs["s1"]["non_ascii"]["records"]:,} ({rs["s1"]["non_ascii"]["pct"]}%) | {rs["s2"]["non_ascii"]["records"]:,} ({rs["s2"]["non_ascii"]["pct"]}%) | {rs["s3"]["non_ascii"]["records"]:,} ({rs["s3"]["non_ascii"]["pct"]}%) |
| **Contains Letters** | {rs["s1"]["contains_letters"]["records"]:,} ({rs["s1"]["contains_letters"]["pct"]}%) | {rs["s2"]["contains_letters"]["records"]:,} ({rs["s2"]["contains_letters"]["pct"]}%) | {rs["s3"]["contains_letters"]["records"]:,} ({rs["s3"]["contains_letters"]["pct"]}%) |
| **Contains Digits** | {rs["s1"]["contains_digits"]["records"]:,} ({rs["s1"]["contains_digits"]["pct"]}%) | {rs["s2"]["contains_digits"]["records"]:,} ({rs["s2"]["contains_digits"]["pct"]}%) | {rs["s3"]["contains_digits"]["records"]:,} ({rs["s3"]["contains_digits"]["pct"]}%) |
| **Alphanumeric (Letters + Digits)** | {rs["s1"]["alphanumeric"]["records"]:,} ({rs["s1"]["alphanumeric"]["pct"]}%) | {rs["s2"]["alphanumeric"]["records"]:,} ({rs["s2"]["alphanumeric"]["pct"]}%) | {rs["s3"]["alphanumeric"]["records"]:,} ({rs["s3"]["alphanumeric"]["pct"]}%) |
| **Contains Punctuation** | {rs["s1"]["contains_punctuation"]["records"]:,} ({rs["s1"]["contains_punctuation"]["pct"]}%) | {rs["s2"]["contains_punctuation"]["records"]:,} ({rs["s2"]["contains_punctuation"]["pct"]}%) | {rs["s3"]["contains_punctuation"]["records"]:,} ({rs["s3"]["contains_punctuation"]["pct"]}%) |

### Key Punctuation Marks in Addresses:
| Mark | S1 Records (%) | S2 Records (%) | S3 Records (%) |
| :---: | :---: | :---: | :---: |
"""
    for p in [",", ".", "-", "/", "#", "(", ")", "'", "&", ";", ":"]:
        md += f"| `{p}` | {rs['s1']['punctuation_inventory'][p]['records']:,} ({rs['s1']['punctuation_inventory'][p]['percentage']}%) | {rs['s2']['punctuation_inventory'][p]['records']:,} ({rs['s2']['punctuation_inventory'][p]['percentage']}%) | {rs['s3']['punctuation_inventory'][p]['records']:,} ({rs['s3']['punctuation_inventory'][p]['percentage']}%) |\n"

    md += f"""
---

## 7. Numeric Structure & Diagnostic Patterns

| Numeric Metric / Pattern | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Contains Digits** | {ns["s1"]["has_digit_records"]:,} ({ns["s1"]["has_digit_pct"]}%) | {ns["s2"]["has_digit_records"]:,} ({ns["s2"]["has_digit_pct"]}%) | {ns["s3"]["has_digit_records"]:,} ({ns["s3"]["has_digit_pct"]}%) |
| **Average Digit Count** | {ns["s1"]["avg_digit_count"]} digits | {ns["s2"]["avg_digit_count"]} digits | {ns["s3"]["avg_digit_count"]} digits |
| **Average Digit Ratio** | {ns["s1"]["avg_digit_ratio"]} | {ns["s2"]["avg_digit_ratio"]} | {ns["s3"]["avg_digit_ratio"]} |
| **Leading House Number Pattern** | {ns["s1"]["diagnostic_patterns"]["leading_house_number"]["records"]:,} ({ns["s1"]["diagnostic_patterns"]["leading_house_number"]["pct"]}%) | {ns["s2"]["diagnostic_patterns"]["leading_house_number"]["records"]:,} ({ns["s2"]["diagnostic_patterns"]["leading_house_number"]["pct"]}%) | {ns["s3"]["diagnostic_patterns"]["leading_house_number"]["records"]:,} ({ns["s3"]["diagnostic_patterns"]["leading_house_number"]["pct"]}%) |
| **Unit / Suite / Apt Pattern** | {ns["s1"]["diagnostic_patterns"]["unit_suite_pattern"]["records"]:,} ({ns["s1"]["diagnostic_patterns"]["unit_suite_pattern"]["pct"]}%) | {ns["s2"]["diagnostic_patterns"]["unit_suite_pattern"]["records"]:,} ({ns["s2"]["diagnostic_patterns"]["unit_suite_pattern"]["pct"]}%) | {ns["s3"]["diagnostic_patterns"]["unit_suite_pattern"]["records"]:,} ({ns["s3"]["diagnostic_patterns"]["unit_suite_pattern"]["pct"]}%) |
| **Postal Code Pattern** | {ns["s1"]["diagnostic_patterns"]["postal_code_pattern"]["records"]:,} ({ns["s1"]["diagnostic_patterns"]["postal_code_pattern"]["pct"]}%) | {ns["s2"]["diagnostic_patterns"]["postal_code_pattern"]["records"]:,} ({ns["s2"]["diagnostic_patterns"]["postal_code_pattern"]["pct"]}%) | {ns["s3"]["diagnostic_patterns"]["postal_code_pattern"]["records"]:,} ({ns["s3"]["diagnostic_patterns"]["postal_code_pattern"]["pct"]}%) |
| **Hyphenated Numeric (`12-34`)** | {ns["s1"]["diagnostic_patterns"]["hyphenated_numeric"]["records"]:,} ({ns["s1"]["diagnostic_patterns"]["hyphenated_numeric"]["pct"]}%) | {ns["s2"]["diagnostic_patterns"]["hyphenated_numeric"]["records"]:,} ({ns["s2"]["diagnostic_patterns"]["hyphenated_numeric"]["pct"]}%) | {ns["s3"]["diagnostic_patterns"]["hyphenated_numeric"]["records"]:,} ({ns["s3"]["diagnostic_patterns"]["hyphenated_numeric"]["pct"]}%) |
| **Slash Numeric (`12/4`)** | {ns["s1"]["diagnostic_patterns"]["slash_numeric"]["records"]:,} ({ns["s1"]["diagnostic_patterns"]["slash_numeric"]["pct"]}%) | {ns["s2"]["diagnostic_patterns"]["slash_numeric"]["records"]:,} ({ns["s2"]["diagnostic_patterns"]["slash_numeric"]["pct"]}%) | {ns["s3"]["diagnostic_patterns"]["slash_numeric"]["records"]:,} ({ns["s3"]["diagnostic_patterns"]["slash_numeric"]["pct"]}%) |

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
| **R8** | `R5 + WS COLLAPSE` | `regexp_replace(lower(trim(business_address)), '\\s+', ' ', 'g')` |
| **R9** | `PUNCTUATION-INSENSITIVE` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[^\\p{{L}}\\p{{N}}\\p{{M}}\\s]', '', 'g'), '\\s+', ' ', 'g')` |
| **R10** | `COMPACT` | `regexp_replace(lower(business_address), '[^\\p{{L}}\\p{{N}}\\p{{M}}]', '', 'g')` |
| **R11** | `DIACRITIC DIAGNOSTIC` | `strip_combining_marks(nfd(business_address))` |
| **R12** | `SEPARATOR-CANONICAL` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[,;/\\\\|]+', ', ', 'g'), '\\s+', ' ', 'g')` |
| **R13** | `SEPARATOR-NORMALIZED` | `regexp_replace(regexp_replace(lower(trim(business_address)), '[-–—/,.]+', ' ', 'g'), '\\s+', ' ', 'g')` |

*Note on R10 (COMPACT): applies lowercase normalization, then removes whitespace and punctuation while preserving Unicode letters, Unicode numbers, and Unicode combining marks; digits are preserved.*

---

## 9. Representation Effects on Source Populations

### 9.1 Source 2 (S2) Representation Statistics ({bs["s2"]["total_records"]:,} records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in [f"R{i}" for i in range(14)]:
        row = reps["s2"][r]
        md += f"| **{r}** ({REPRESENTATION_DEFINITIONS[r]['name']}) | {row['records_changed']:,} ({row['records_changed_pct']}%) | {row['distinct_representations']:,} | -{row['distinct_reduction_pct']}% | {row['singleton_representations']:,} ({row['singleton_pct']}%) | {row['max_frequency']:,} | {row['collision_percentiles']['p95']} | {row['collision_percentiles']['p99']} |\n"

    md += f"""
### 9.2 Source 3 (S3) Representation Statistics ({bs["s3"]["total_records"]:,} records)

| Representation | Changed Records (%) | Distinct Representations | Distinct Reduction (%) | Singletons (%) | Max Frequency | P95 Collision | P99 Collision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in [f"R{i}" for i in range(14)]:
        row = reps["s3"][r]
        md += f"| **{r}** ({REPRESENTATION_DEFINITIONS[r]['name']}) | {row['records_changed']:,} ({row['records_changed_pct']}%) | {row['distinct_representations']:,} | -{row['distinct_reduction_pct']}% | {row['singleton_representations']:,} ({row['singleton_pct']}%) | {row['max_frequency']:,} | {row['collision_percentiles']['p95']} | {row['collision_percentiles']['p99']} |\n"

    md += f"""
---

## 10. Ground-Truth Positive-Link Agreement

Empirical agreement evaluated across all known GT positive pairs:
- **S1 $\\to$ S2 Links**: {gt["S1_to_S2"]["total_links_evaluated"]:,} positive links
- **S1 $\\to$ S3 Links**: {gt["S1_to_S3"]["total_links_evaluated"]:,} positive links

*Note: This measures address agreement among known positive entity links. It is NOT address-only entity resolution recall.*

| Representation | S1 $\\to$ S2 Agree (%) | S1 $\\to$ S2 pp Gain | S1 $\\to$ S3 Agree (%) | S1 $\\to$ S3 pp Gain |
| :---: | :---: | :---: | :---: | :---: |
"""
    for r in [f"R{i}" for i in range(14)]:
        r_s2 = gt["S1_to_S2"]["representations"][r]
        r_s3 = gt["S1_to_S3"]["representations"][r]
        md += f"| **{r}** ({REPRESENTATION_DEFINITIONS[r]['name']}) | {r_s2['agreement_count']:,} ({r_s2['agreement_pct']}%) | +{r_s2['absolute_diff_vs_R0_pp']} pp | {r_s3['agreement_count']:,} ({r_s3['agreement_pct']}%) | +{r_s3['absolute_diff_vs_R0_pp']} pp |\n"

    md += f"""
---

## 11. Transformation Recovery Order Analysis

First representation in the ladder at which mismatched raw positive links become strictly equal:

### S1 $\\to$ S2 Recovery Hierarchy ({gt["S1_to_S2"]["total_links_evaluated"]:,} total links)
"""
    for step, v in rec["S1_to_S2"].items():
        md += f"- **`{step}`**: {v['link_count']:,} links ({v['percentage']}%)\n"

    md += f"""
### S1 $\\to$ S3 Recovery Hierarchy ({gt["S1_to_S3"]["total_links_evaluated"]:,} total links)
"""
    for step, v in rec["S1_to_S3"].items():
        md += f"- **`{step}`**: {v['link_count']:,} links ({v['percentage']}%)\n"

    md += f"""
---

## 12. Missing-Address Ground Truth Analysis

| Missingness State on GT Links | S1 $\\to$ S2 Links (%) | S1 $\\to$ S3 Links (%) |
| :--- | :---: | :---: |
| **Both Addresses Present** | {mg["S1_to_S2"]["both_present"]["count"]:,} ({mg["S1_to_S2"]["both_present"]["pct"]}%) | {mg["S1_to_S3"]["both_present"]["count"]:,} ({mg["S1_to_S3"]["both_present"]["pct"]}%) |
| **S1 Present / Target Missing** | {mg["S1_to_S2"]["s1_present_target_missing"]["count"]:,} ({mg["S1_to_S2"]["s1_present_target_missing"]["pct"]}%) | {mg["S1_to_S3"]["s1_present_target_missing"]["count"]:,} ({mg["S1_to_S3"]["s1_present_target_missing"]["pct"]}%) |
| **S1 Missing / Target Present** | {mg["S1_to_S2"]["s1_missing_target_present"]["count"]:,} ({mg["S1_to_S2"]["s1_missing_target_present"]["pct"]}%) | {mg["S1_to_S3"]["s1_missing_target_present"]["count"]:,} ({mg["S1_to_S3"]["s1_missing_target_present"]["pct"]}%) |
| **Both Addresses Missing** | {mg["S1_to_S2"]["both_missing"]["count"]:,} ({mg["S1_to_S2"]["both_missing"]["pct"]}%) | {mg["S1_to_S3"]["both_missing"]["count"]:,} ({mg["S1_to_S3"]["both_missing"]["pct"]}%) |

---

## 13. Country Breakdown Analysis

| Source Pair | Country | Total Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for pair in ["S1_to_S2", "S1_to_S3"]:
        for ctry, v in ca[pair].items():
            md += f"| **{pair}** | `{ctry}` | {v['total_links']:,} | {v['R0_agree']:,} ({v['R0_pct']}%) | {v['R5_agree']:,} ({v['R5_pct']}%) | {v['R8_agree']:,} ({v['R8_pct']}%) | {v['R13_agree']:,} ({v['R13_pct']}%) | {v['R10_agree']:,} ({v['R10_pct']}%) |\n"

    md += f"""
---

## 14. Unicode / Script Breakdown

| Source Pair | Script | Total Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for pair in ["S1_to_S2", "S1_to_S3"]:
        for sc, v in sa[pair].items():
            md += f"| **{pair}** | `{sc}` | {v['total_links']:,} | {v['R0_agree']:,} ({v['R0_pct']}%) | {v['R5_agree']:,} ({v['R5_pct']}%) | {v['R8_agree']:,} ({v['R8_pct']}%) | {v['R13_agree']:,} ({v['R13_pct']}%) | {v['R10_agree']:,} ({v['R10_pct']}%) |\n"

    md += f"""
---

## 15. Address Length vs Agreement Analysis

| Source Pair | Length Bucket | Positive Links | R0 Agree (%) | R5 Agree (%) | R8 Agree (%) | R13 Agree (%) | R10 Agree (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for pair in ["S1_to_S2", "S1_to_S3"]:
        for b, v in la[pair].items():
            md += f"| **{pair}** | `{b}` chars | {v['total_links']:,} | {v['R0_agree']:,} ({v['R0_pct']}%) | {v['R5_agree']:,} ({v['R5_pct']}%) | {v['R8_agree']:,} ({v['R8_pct']}%) | {v['R13_agree']:,} ({v['R13_pct']}%) | {v['R10_agree']:,} ({v['R10_pct']}%) |\n"

    md += f"""
---

## 16. Token & Structural Characteristics

| Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) |
| :--- | :---: | :---: | :---: |
| **Average Token Count** | {ts["s1"]["avg_token_count"]} tokens | {ts["s2"]["avg_token_count"]} tokens | {ts["s3"]["avg_token_count"]} tokens |
| **Median Token Count** | {ts["s1"]["median_token_count"]} tokens | {ts["s2"]["median_token_count"]} tokens | {ts["s3"]["median_token_count"]} tokens |
| **P90 Token Count** | {ts["s1"]["p90_token_count"]} tokens | {ts["s2"]["p90_token_count"]} tokens | {ts["s3"]["p90_token_count"]} tokens |
| **P99 Token Count** | {ts["s1"]["p99_token_count"]} tokens | {ts["s2"]["p99_token_count"]} tokens | {ts["s3"]["p99_token_count"]} tokens |
| **Max Token Count** | {ts["s1"]["max_token_count"]} tokens | {ts["s2"]["max_token_count"]} tokens | {ts["s3"]["max_token_count"]} tokens |

---

## 17. Collision & High-Frequency Address Analysis

### Top 5 High-Frequency Addresses in S2:
"""
    for item in hfa["s2"][:5]:
        md += f"- `{item['address']}`: **{item['frequency']:,} occurrences** (Countries: `{item['countries']}`)\n"

    md += f"""
---

## 18. Cross-Source Address Value Overlap

*Note: These reflect exact representation string value intersections across populations, NOT entity matches.*

| Representation | S1 Distinct | S2 Distinct | S3 Distinct | $S1 \\cap S2$ | $S1 \\cap S3$ | $S2 \\cap S3$ | $S1 \\cap S2 \\cap S3$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in ["R0", "R2", "R8", "R9", "R10", "R13"]:
        v = ov[r]
        md += f"| **{r}** | {v['s1_distinct']:,} | {v['s2_distinct']:,} | {v['s3_distinct']:,} | {v['s1_intersect_s2']:,} | {v['s1_intersect_s3']:,} | {v['s2_intersect_s3']:,} | {v['s1_s2_s3_intersect']:,} |\n"

    md += f"""
---

## 19. Disagreement Taxonomy (Bounded Diagnostic Sample)

### Category A: Case Variations
"""
    for ex in d["disagreement_taxonomy"]["A_case_difference"][:5]:
        md += f"- S1: `{ex['s1_address']}` $\\leftrightarrow$ S2: `{ex['matched_address']}` (Country: `{ex['country']}`)\n"

    md += f"""
### Category E: Separator Variations
"""
    for ex in d["disagreement_taxonomy"]["E_separator_variation"][:5]:
        md += f"- S1: `{ex['s1_address']}` $\\leftrightarrow$ S2: `{ex['matched_address']}` (Country: `{ex['country']}`)\n"

    md += f"""
### Category I: Persistent Substantive Address Disagreements
"""
    for ex in d["disagreement_taxonomy"]["I_still_different_after_representations"][:5]:
        md += f"- S1: `{ex['s1_address']}` $\\leftrightarrow$ S2: `{ex['matched_address']}` (Country: `{ex['country']}`)\n"

    md += f"""
---

## 20. Representation Trade-Off Table

| Representation | S2 Changed (%) | S2 Distinct Space Red (%) | S1 $\\to$ S2 GT Agree (%) | S1 $\\to$ S3 GT Agree (%) | S2 P95 Freq | S2 P99 Freq | S2 Max Freq |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in [f"R{i}" for i in range(14)]:
        s2_r = reps["s2"][r]
        gt_s2 = gt["S1_to_S2"]["representations"][r]
        gt_s3 = gt["S1_to_S3"]["representations"][r]
        md += f"| **{r}** ({REPRESENTATION_DEFINITIONS[r]['name']}) | {s2_r['records_changed_pct']}% | -{s2_r['distinct_reduction_pct']}% | {gt_s2['agreement_pct']}% | {gt_s3['agreement_pct']}% | {s2_r['collision_percentiles']['p95']} | {s2_r['collision_percentiles']['p99']} | {s2_r['max_frequency']:,} |\n"

    md += f"""
---

## 21. Limitations

1. **Exact Character Matching Only**: Addresses possess complex hierarchical components (street, suite, city, state, postal code) where exact character matching captures only a fraction of semantically equivalent addresses.
2. **Missing Addresses**: Exactly {bs["s1"]["total_missing_records"]:,} S1 ({bs["s1"]["total_missing_pct"]}%), {bs["s2"]["total_missing_records"]:,} S2 ({bs["s2"]["total_missing_pct"]}%), and {bs["s3"]["total_missing_records"]:,} S3 ({bs["s3"]["total_missing_pct"]}%) records lack address data entirely and require alternative entity resolution features.
3. **No Imputation**: No external geocoding or address repair was performed in adherence to audit boundaries.

---

## 22. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
"""
    for k, v in qg.items():
        md += f"| `{k}` | Deterministic validation of {k.replace('PASS_', '').replace('_', ' ')} | **{'PASS' if v else 'FAIL'}** |\n"

    md += f"""
---

## 23. Performance & Execution Profiling

| Audit Step | Runtime (Seconds) | Percentage of Total |
| :--- | :---: | :---: |
"""
    tot_t = tm["TOTAL"]
    for k, v in tm.items():
        if k != "TOTAL":
            md += f"| **{k}** | {v:.2f} s | {round((v/tot_t)*100, 1)}% |\n"
    md += f"| **TOTAL EXECUTION TIME** | **{tot_t:.2f} s** | **100.0%** |\n"

    md += f"""
---

## 24. Scope Compliance Confirmation

- Raw TSV files remain bit-exact (verified via pre- and post-execution SHA-256).
- No permanent normalized columns, Parquet datasets, or derived datasets created.
- No candidate generation, blocking, fuzzy matching, or ML performed.

---
*End of Phase 1.6 Address Representation Audit Report.*
"""
    return md


if __name__ == "__main__":
    main()
