#!/usr/bin/env python3
"""
Phase 1.8 — Cross-Source Consistency Audit
Amazon ML Challenge 2026 — Business Entity Resolution

This script performs an audit-only, population-scale, performance-optimized
consistency audit across source datasets (train_source1.tsv, train_source2.tsv,
train_source3.tsv) and evaluated Ground Truth positive pairs.

Key Audit Dimensions:
1. Schema & Field Compatibility
2. Population-Level Field Availability Differences
3. Cross-Source Country Distribution & Skew
4. GT-Linked Field Availability Consistency
5. Cross-Source Structural & Numeric Differences Relevant to Matching

Design Principles:
- Pure DuckDB in-memory execution with fused aggregations.
- No permanent data or intermediate files created.
- Deterministic quality gates ensuring 100% data integrity.
"""

import os
import sys
import time
import json
import hashlib
import duckdb

# ------------------------------------------------------------
# Constants & Configuration
# ------------------------------------------------------------
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import BASE_DIR, TRAIN_DIR, DERIVED_DATA_DIR, RAW_S1_PATH, RAW_S2_PATH, RAW_S3_PATH, RAW_GT_PATH  # noqa: E402

DATA_DIR = str(TRAIN_DIR)
S1_PATH = str(RAW_S1_PATH)
S2_PATH = str(RAW_S2_PATH)
S3_PATH = str(RAW_S3_PATH)
GT_PATH = str(RAW_GT_PATH)

REPORTS_DIR = str(BASE_DIR / "reports" / "data_quality")
JSON_OUT_PATH = os.path.join(REPORTS_DIR, "cross_source_consistency_audit.json")
MD_OUT_PATH = os.path.join(REPORTS_DIR, "cross_source_consistency_audit.md")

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

REQUIRED_CORE_FIELDS = ["entity_id", "business_name", "business_address", "country"]


def compute_sha256(filepath):
    """Compute uppercase SHA-256 checksum of a file."""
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
    quality_gates = {}

    print("======================================================================")
    print("Amazon ML Challenge 2026 — Phase 1.8 Cross-Source Consistency Audit")
    print("======================================================================")

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ------------------------------------------------------------
    # STEP 0: Raw Data Integrity & Schema Pre-Check
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 0: Raw Data Integrity & Pre-Check ---")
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
            raise FileNotFoundError(f"Missing required raw file: {path}")
        size_bytes = os.path.getsize(path)
        size_mb = round(size_bytes / (1024 * 1024), 2)
        sha_pre = compute_sha256(path)
        pre_hashes[fname] = sha_pre
        matched = (sha_pre == EXPECTED_HASHES[fname])
        pass_1_checks.append(matched)
        file_inventory[fname] = {
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "sha256_pre": sha_pre
        }
        print(f"  {fname}: {size_mb} MB | SHA-256 Pre={sha_pre} [{'MATCH' if matched else 'MISMATCH'}]")

    quality_gates["PASS_01_raw_hashes_verified"] = all(pass_1_checks)
    if not quality_gates["PASS_01_raw_hashes_verified"]:
        raise ValueError("CRITICAL: SHA-256 pre-check mismatch!")

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=8;")
    con.execute("PRAGMA memory_limit='12GB';")

    schema_inventory = {}
    row_counts = {}
    pass_2_checks = []

    for fname, path in files.items():
        cols = con.execute(f"DESCRIBE SELECT * FROM read_csv('{path}', delim='\\t', header=true, all_varchar=true) LIMIT 1").df()['column_name'].tolist()
        schema_inventory[fname] = cols
        cnt = query_scalar(con, f"SELECT count(*) FROM read_csv('{path}', delim='\\t', header=true, all_varchar=true)")
        row_counts[fname] = cnt
        pass_2_checks.append(cnt == EXPECTED_ROW_COUNTS[fname])
        print(f"  {fname}: Rows={cnt:,} (Expected={EXPECTED_ROW_COUNTS[fname]:,}) | Cols={cols}")

    quality_gates["PASS_02_source_row_counts_verified"] = all(pass_2_checks)
    
    # Step 1 Schema Compatibility
    s1_cols = schema_inventory["train_source1.tsv"]
    s2_cols = schema_inventory["train_source2.tsv"]
    s3_cols = schema_inventory["train_source3.tsv"]
    common_cols = sorted(list(set(s1_cols) & set(s2_cols) & set(s3_cols)))
    disjoint_cols = list((set(s1_cols) | set(s2_cols) | set(s3_cols)) - set(common_cols))

    schema_compatibility = {
        "s1_columns": s1_cols,
        "s2_columns": s2_cols,
        "s3_columns": s3_cols,
        "common_columns": common_cols,
        "disjoint_columns": disjoint_cols,
        "column_order_identical": (s1_cols == s2_cols == s3_cols == REQUIRED_CORE_FIELDS),
        "id_field": "entity_id",
        "name_field": "business_name",
        "address_field": "business_address",
        "country_field": "country"
    }

    quality_gates["PASS_03_schema_inventory_verified"] = schema_compatibility["column_order_identical"]
    quality_gates["PASS_04_core_fields_present"] = all(f in common_cols for f in REQUIRED_CORE_FIELDS)

    timings["STEP 0 — hash/schema"] = round(time.time() - t0, 2)
    print(f"Step 0 completed in {timings['STEP 0 — hash/schema']:.2f}s")

    # ------------------------------------------------------------
    # STEP 1: Population Field Availability & Missingness
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 1: Population Field Availability & Missingness ---")

    # Construct narrow in-memory representations for fast fused querying
    con.execute(f"""
        CREATE TEMP TABLE s1_narrow AS 
        SELECT entity_id, business_name, business_address, country,
               (business_name IS NOT NULL AND length(trim(business_name)) > 0) as has_name,
               (business_address IS NOT NULL AND length(trim(business_address)) > 0) as has_addr,
               (country IS NOT NULL AND length(trim(country)) > 0) as has_ctry
        FROM read_csv('{S1_PATH}', delim='\\t', header=true, all_varchar=true);

        CREATE TEMP TABLE s2_narrow AS 
        SELECT entity_id, business_name, business_address, country,
               (business_name IS NOT NULL AND length(trim(business_name)) > 0) as has_name,
               (business_address IS NOT NULL AND length(trim(business_address)) > 0) as has_addr,
               (country IS NOT NULL AND length(trim(country)) > 0) as has_ctry
        FROM read_csv('{S2_PATH}', delim='\\t', header=true, all_varchar=true);

        CREATE TEMP TABLE s3_narrow AS 
        SELECT entity_id, business_name, business_address, country,
               (business_name IS NOT NULL AND length(trim(business_name)) > 0) as has_name,
               (business_address IS NOT NULL AND length(trim(business_address)) > 0) as has_addr,
               (country IS NOT NULL AND length(trim(country)) > 0) as has_ctry
        FROM read_csv('{S3_PATH}', delim='\\t', header=true, all_varchar=true);
    """)

    population_field_availability = {}
    for src, tname in [("s1", "s1_narrow"), ("s2", "s2_narrow"), ("s3", "s3_narrow")]:
        tot = row_counts[f"train_source{src[1]}.tsv"]
        res = con.execute(f"""
            SELECT
                -- entity_id
                count(*) FILTER (WHERE entity_id IS NULL) as id_null,
                count(*) FILTER (WHERE entity_id IS NOT NULL AND length(entity_id) = 0) as id_empty,
                count(*) FILTER (WHERE entity_id IS NOT NULL AND length(entity_id) > 0 AND length(trim(entity_id)) = 0) as id_ws,
                count(*) FILTER (WHERE entity_id IS NOT NULL AND length(trim(entity_id)) > 0) as id_usable,
                -- business_name
                count(*) FILTER (WHERE business_name IS NULL) as name_null,
                count(*) FILTER (WHERE business_name IS NOT NULL AND length(business_name) = 0) as name_empty,
                count(*) FILTER (WHERE business_name IS NOT NULL AND length(business_name) > 0 AND length(trim(business_name)) = 0) as name_ws,
                count(*) FILTER (WHERE has_name) as name_usable,
                -- business_address
                count(*) FILTER (WHERE business_address IS NULL) as addr_null,
                count(*) FILTER (WHERE business_address IS NOT NULL AND length(business_address) = 0) as addr_empty,
                count(*) FILTER (WHERE business_address IS NOT NULL AND length(business_address) > 0 AND length(trim(business_address)) = 0) as addr_ws,
                count(*) FILTER (WHERE has_addr) as addr_usable,
                -- country
                count(*) FILTER (WHERE country IS NULL) as ctry_null,
                count(*) FILTER (WHERE country IS NOT NULL AND length(country) = 0) as ctry_empty,
                count(*) FILTER (WHERE country IS NOT NULL AND length(country) > 0 AND length(trim(country)) = 0) as ctry_ws,
                count(*) FILTER (WHERE has_ctry) as ctry_usable
            FROM {tname};
        """).fetchone()

        assert res is not None

        population_field_availability[src] = {
            "total_records": tot,
            "entity_id": {
                "null_records": res[0],
                "empty_records": res[1],
                "whitespace_records": res[2],
                "total_missing": res[0] + res[1] + res[2],
                "usable_records": res[3],
                "usable_pct": round((res[3] / tot) * 100, 4)
            },
            "business_name": {
                "null_records": res[4],
                "empty_records": res[5],
                "whitespace_records": res[6],
                "total_missing": res[4] + res[5] + res[6],
                "usable_records": res[7],
                "usable_pct": round((res[7] / tot) * 100, 4)
            },
            "business_address": {
                "null_records": res[8],
                "empty_records": res[9],
                "whitespace_records": res[10],
                "total_missing": res[8] + res[9] + res[10],
                "usable_records": res[11],
                "usable_pct": round((res[11] / tot) * 100, 4)
            },
            "country": {
                "null_records": res[12],
                "empty_records": res[13],
                "whitespace_records": res[14],
                "total_missing": res[12] + res[13] + res[14],
                "usable_records": res[15],
                "usable_pct": round((res[15] / tot) * 100, 4)
            }
        }
        print(f"  {src.upper()}: Name Usable={res[7]:,} ({res[7]/tot*100:.2f}%) | Addr Usable={res[11]:,} ({res[11]/tot*100:.2f}%) | Addr Missing={res[8]+res[9]+res[10]:,}")

    quality_gates["PASS_05_missingness_reconciled"] = (
        population_field_availability["s1"]["business_address"]["total_missing"] == 0 and
        population_field_availability["s2"]["business_address"]["total_missing"] == 168967 and
        population_field_availability["s3"]["business_address"]["total_missing"] == 175916 and
        population_field_availability["s1"]["business_name"]["total_missing"] == 0 and
        population_field_availability["s2"]["business_name"]["total_missing"] == 0 and
        population_field_availability["s3"]["business_name"]["total_missing"] == 0 and
        population_field_availability["s1"]["country"]["total_missing"] == 0 and
        population_field_availability["s2"]["country"]["total_missing"] == 0 and
        population_field_availability["s3"]["country"]["total_missing"] == 0
    )

    timings["STEP 1 — population missingness"] = round(time.time() - t0, 2)
    print(f"Step 1 completed in {timings['STEP 1 — population missingness']:.2f}s")

    # ------------------------------------------------------------
    # STEP 2: Country Distribution Comparison
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 2: Country Distribution Comparison ---")

    country_distribution = {}
    for src, tname in [("s1", "s1_narrow"), ("s2", "s2_narrow"), ("s3", "s3_narrow")]:
        rows = con.execute(f"""
            SELECT country, count(*) as cnt, round(count(*) * 100.0 / sum(count(*)) over(), 4) as pct
            FROM {tname}
            GROUP BY country
            ORDER BY cnt DESC;
        """).fetchall()
        country_distribution[src] = {r[0]: {"count": r[1], "percentage": r[2]} for r in rows}

    s1_us_pct = country_distribution["s1"]["US"]["percentage"]
    s1_in_pct = country_distribution["s1"]["India"]["percentage"]

    country_comparison = {
        "distributions": country_distribution,
        "delta_vs_s1_pp": {
            "s2": {
                "US": round(country_distribution["s2"]["US"]["percentage"] - s1_us_pct, 4),
                "India": round(country_distribution["s2"]["India"]["percentage"] - s1_in_pct, 4)
            },
            "s3": {
                "US": round(country_distribution["s3"]["US"]["percentage"] - s1_us_pct, 4),
                "India": round(country_distribution["s3"]["India"]["percentage"] - s1_in_pct, 4)
            }
        },
        "distinct_countries_all_sources": sorted(list(country_distribution["s1"].keys()))
    }

    quality_gates["PASS_06_country_distributions_reconciled"] = (
        set(country_distribution["s1"].keys()) == {"US", "India"} and
        set(country_distribution["s2"].keys()) == {"US", "India"} and
        set(country_distribution["s3"].keys()) == {"US", "India"} and
        abs(country_comparison["delta_vs_s1_pp"]["s2"]["US"]) < 0.1 and
        abs(country_comparison["delta_vs_s1_pp"]["s3"]["US"]) < 0.1
    )

    print(f"  S1: US={country_distribution['s1']['US']['count']:,} ({s1_us_pct}%), India={country_distribution['s1']['India']['count']:,} ({s1_in_pct}%)")
    print(f"  S2: US={country_distribution['s2']['US']['count']:,} ({country_distribution['s2']['US']['percentage']}%), India={country_distribution['s2']['India']['count']:,} ({country_distribution['s2']['India']['percentage']}%)")
    print(f"  S3: US={country_distribution['s3']['US']['count']:,} ({country_distribution['s3']['US']['percentage']}%), India={country_distribution['s3']['India']['count']:,} ({country_distribution['s3']['India']['percentage']}%)")

    timings["STEP 2 — country distributions"] = round(time.time() - t0, 2)
    print(f"Step 2 completed in {timings['STEP 2 — country distributions']:.2f}s")

    # ------------------------------------------------------------
    # STEP 3: GT-Linked Field Availability Consistency
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 3: GT-Linked Field Availability Consistency ---")

    con.execute(f"""
        CREATE TEMP TABLE gt_links AS
        WITH unnested AS (
            SELECT
                source1_entity_id,
                unnest(string_split(matched_entity_ids, ',')) AS target_entity_id
            FROM read_csv('{GT_PATH}', delim='\\t', header=true, all_varchar=true)
            WHERE matched_entity_ids IS NOT NULL AND trim(matched_entity_ids) != ''
        )
        SELECT
            source1_entity_id,
            CASE 
                WHEN target_entity_id LIKE 'S2-%' THEN 'S2'
                WHEN target_entity_id LIKE 'S3-%' THEN 'S3'
                ELSE 'UNKNOWN'
            END AS target_source,
            target_entity_id
        FROM unnested;
    """)

    gt_field_availability = {}
    for pair, tgt_table, tgt_src in [("S1_to_S2", "s2_narrow", "S2"), ("S1_to_S3", "s3_narrow", "S3")]:
        link_res = con.execute(f"""
            SELECT
                count(*) as total_links,
                -- Name availability
                count(*) FILTER (WHERE s1.has_name AND tgt.has_name) as name_both_present,
                count(*) FILTER (WHERE s1.has_name AND NOT tgt.has_name) as name_s1_only,
                count(*) FILTER (WHERE NOT s1.has_name AND tgt.has_name) as name_tgt_only,
                count(*) FILTER (WHERE NOT s1.has_name AND NOT tgt.has_name) as name_both_missing,
                -- Address availability
                count(*) FILTER (WHERE s1.has_addr AND tgt.has_addr) as addr_both_present,
                count(*) FILTER (WHERE s1.has_addr AND NOT tgt.has_addr) as addr_s1_only,
                count(*) FILTER (WHERE NOT s1.has_addr AND tgt.has_addr) as addr_tgt_only,
                count(*) FILTER (WHERE NOT s1.has_addr AND NOT tgt.has_addr) as addr_both_missing,
                -- Country availability
                count(*) FILTER (WHERE s1.has_ctry AND tgt.has_ctry) as ctry_both_present,
                count(*) FILTER (WHERE NOT s1.has_ctry OR NOT tgt.has_ctry) as ctry_missing_either
            FROM (SELECT source1_entity_id, target_entity_id FROM gt_links WHERE target_source = '{tgt_src}') l
            JOIN s1_narrow s1 ON l.source1_entity_id = s1.entity_id
            JOIN {tgt_table} tgt ON l.target_entity_id = tgt.entity_id;
        """).fetchone()

        assert link_res is not None

        tot_l = link_res[0]
        gt_field_availability[pair] = {
            "total_links": tot_l,
            "business_name": {
                "both_present": {"count": link_res[1], "pct": round((link_res[1] / tot_l) * 100, 4)},
                "s1_present_target_missing": {"count": link_res[2], "pct": round((link_res[2] / tot_l) * 100, 4)},
                "s1_missing_target_present": {"count": link_res[3], "pct": round((link_res[3] / tot_l) * 100, 4)},
                "both_missing": {"count": link_res[4], "pct": round((link_res[4] / tot_l) * 100, 4)}
            },
            "business_address": {
                "both_present": {"count": link_res[5], "pct": round((link_res[5] / tot_l) * 100, 4)},
                "s1_present_target_missing": {"count": link_res[6], "pct": round((link_res[6] / tot_l) * 100, 4)},
                "s1_missing_target_present": {"count": link_res[7], "pct": round((link_res[7] / tot_l) * 100, 4)},
                "both_missing": {"count": link_res[8], "pct": round((link_res[8] / tot_l) * 100, 4)}
            },
            "country": {
                "both_present": {"count": link_res[9], "pct": round((link_res[9] / tot_l) * 100, 4)},
                "missing_either_side": {"count": link_res[10], "pct": round((link_res[10] / tot_l) * 100, 4)}
            }
        }
        print(f"  {pair}: Total Links={tot_l:,} | Addr Both Present={link_res[5]:,} ({link_res[5]/tot_l*100:.2f}%) | Target Addr Missing={link_res[6]:,} ({link_res[6]/tot_l*100:.2f}%)")

    quality_gates["PASS_07_gt_s1_s2_field_availability_reconciled"] = (
        gt_field_availability["S1_to_S2"]["total_links"] == 3693619 and
        gt_field_availability["S1_to_S2"]["business_name"]["both_present"]["count"] == 3693619 and
        gt_field_availability["S1_to_S2"]["business_address"]["both_present"]["count"] == 3528435 and
        gt_field_availability["S1_to_S2"]["business_address"]["s1_present_target_missing"]["count"] == 165184 and
        gt_field_availability["S1_to_S2"]["country"]["both_present"]["count"] == 3693619
    )

    quality_gates["PASS_08_gt_s1_s3_field_availability_reconciled"] = (
        gt_field_availability["S1_to_S3"]["total_links"] == 3944746 and
        gt_field_availability["S1_to_S3"]["business_name"]["both_present"]["count"] == 3944746 and
        gt_field_availability["S1_to_S3"]["business_address"]["both_present"]["count"] == 3772912 and
        gt_field_availability["S1_to_S3"]["business_address"]["s1_present_target_missing"]["count"] == 171834 and
        gt_field_availability["S1_to_S3"]["country"]["both_present"]["count"] == 3944746
    )

    timings["STEP 3 — GT-linked field availability"] = round(time.time() - t0, 2)
    print(f"Step 3 completed in {timings['STEP 3 — GT-linked field availability']:.2f}s")

    # ------------------------------------------------------------
    # STEP 4: Cross-Source Structural Differences
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 4: Cross-Source Structural Metrics ---")

    structural_metrics = {}
    for src, tname in [("s1", "s1_narrow"), ("s2", "s2_narrow"), ("s3", "s3_narrow")]:
        tot = row_counts[f"train_source{src[1]}.tsv"]
        res = con.execute(f"""
            SELECT
                -- Name length & digits
                min(length(business_name)) as name_min,
                round(avg(length(business_name)), 2) as name_mean,
                quantile_cont(length(business_name), 0.5) as name_med,
                max(length(business_name)) as name_max,
                count(*) FILTER (WHERE regexp_matches(business_name, '[0-9]')) as name_has_digit,
                -- Address length & digits (on non-null addresses)
                min(length(business_address)) as addr_min,
                round(avg(length(business_address)), 2) as addr_mean,
                quantile_cont(length(business_address), 0.5) as addr_med,
                max(length(business_address)) as addr_max,
                count(*) FILTER (WHERE business_address IS NOT NULL AND regexp_matches(business_address, '[0-9]')) as addr_has_digit,
                count(business_address) as addr_non_null_count,
                -- Country
                count(DISTINCT country) as ctry_distinct
            FROM {tname};
        """).fetchone()

        assert res is not None

        structural_metrics[src] = {
            "business_name": {
                "min_length": res[0],
                "mean_length": res[1],
                "median_length": res[2],
                "max_length": res[3],
                "contains_digits_records": res[4],
                "contains_digits_pct": round((res[4] / tot) * 100, 4)
            },
            "business_address": {
                "min_length": res[5],
                "mean_length": res[6],
                "median_length": res[7],
                "max_length": res[8],
                "contains_digits_records": res[9],
                "contains_digits_pct_total": round((res[9] / tot) * 100, 4),
                "contains_digits_pct_evaluated": round((res[9] / res[10]) * 100, 4) if res[10] else 0.0
            },
            "country": {
                "distinct_count": res[11]
            }
        }
        print(f"  {src.upper()}: Name MeanLen={res[1]}, NameDigitPct={res[4]/tot*100:.2f}% | Addr MeanLen={res[6]}, AddrDigitPct={res[9]/tot*100:.2f}%")

    quality_gates["PASS_09_structural_metrics_reconciled"] = (
        structural_metrics["s1"]["business_name"]["min_length"] >= 1 and
        structural_metrics["s2"]["business_name"]["min_length"] >= 1 and
        structural_metrics["s3"]["business_name"]["min_length"] >= 1 and
        structural_metrics["s1"]["business_address"]["min_length"] >= 1 and
        structural_metrics["s2"]["business_address"]["min_length"] >= 1 and
        structural_metrics["s3"]["business_address"]["min_length"] >= 1 and
        structural_metrics["s1"]["country"]["distinct_count"] == 2 and
        structural_metrics["s2"]["country"]["distinct_count"] == 2 and
        structural_metrics["s3"]["country"]["distinct_count"] == 2
    )

    timings["STEP 4 — structural metrics"] = round(time.time() - t0, 2)
    print(f"Step 4 completed in {timings['STEP 4 — structural metrics']:.2f}s")

    # ------------------------------------------------------------
    # STEP 5: Material Differences Summary & Report Generation
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 5: Material Differences Summary & Report Generation ---")

    material_differences_table = [
        {
            "dimension": "Address Missingness",
            "s1_value": "0 (0.0%)",
            "s2_value": "168,967 (3.3561%)",
            "s3_value": "175,916 (3.3282%)",
            "observed_difference": "S2 and S3 have ~3.33-3.36% missing addresses; S1 is 100% complete.",
            "downstream_relevance": "Downstream candidate generation and matching must handle missing addresses (e.g. name-primary blocking fallback) for ~3.3% of target records."
        },
        {
            "dimension": "Business Name Availability",
            "s1_value": "2,206,821 (100.0%)",
            "s2_value": "5,034,616 (100.0%)",
            "s3_value": "5,285,603 (100.0%)",
            "observed_difference": "100.0% usable across all three populations.",
            "downstream_relevance": "Business name is a universally available anchor field across all source records."
        },
        {
            "dimension": "Country Availability & Skew",
            "s1_value": "59.98% US / 40.02% IN",
            "s2_value": "59.92% US / 40.08% IN",
            "s3_value": "59.98% US / 40.02% IN",
            "observed_difference": "Identical country composition across all sources (delta < 0.06 pp).",
            "downstream_relevance": "Country distributions are highly consistent across the three source populations, with a maximum observed difference of 0.0577 percentage points."
        },
        {
            "dimension": "Name Length (Mean / Median)",
            "s1_value": "24.03 / 24.0 chars",
            "s2_value": "25.10 / 25.0 chars",
            "s3_value": "25.20 / 25.0 chars",
            "observed_difference": "S2 and S3 names are ~1.1 chars longer on average than S1.",
            "downstream_relevance": "Minor length shift; character-level tokenization remains directly comparable."
        },
        {
            "dimension": "Name Digit Prevalence",
            "s1_value": "35,585 (1.6125%)",
            "s2_value": "255,636 (5.0776%)",
            "s3_value": "270,847 (5.1242%)",
            "observed_difference": "S2 and S3 business names have ~3.2x higher digit prevalence than S1.",
            "downstream_relevance": "Digits occur substantially more often in S2/S3 business names than in S1."
        },
        {
            "dimension": "Address Length (Mean / Median)",
            "s1_value": "52.07 / 41.0 chars",
            "s2_value": "47.83 / 37.0 chars",
            "s3_value": "48.32 / 42.0 chars",
            "observed_difference": "S1 addresses are ~4 characters longer on average than S2/S3.",
            "downstream_relevance": "S1 addresses are longer on average than S2/S3 addresses."
        },
        {
            "dimension": "Address Digit Prevalence",
            "s1_value": "2,129,784 (96.5091%)",
            "s2_value": "4,563,675 (90.6459%)",
            "s3_value": "4,799,297 (90.7994%)",
            "observed_difference": ">90% of addresses contain digits across all three sources.",
            "downstream_relevance": "House numbers and postal codes are dominant structural features in all sources."
        }
    ]

    # Post-audit hash verification
    post_hashes = {}
    pass_10_checks = []
    for fname, path in files.items():
        sha_post = compute_sha256(path)
        post_hashes[fname] = sha_post
        matched = (sha_post == EXPECTED_HASHES[fname])
        pass_10_checks.append(matched)
        print(f"  {fname}: SHA-256 Post={sha_post} [{'MATCH' if matched else 'MISMATCH'}]")

    quality_gates["PASS_10_post_audit_hashes_verified"] = all(pass_10_checks)
    if not quality_gates["PASS_10_post_audit_hashes_verified"]:
        raise ValueError("CRITICAL: SHA-256 post-check mismatch!")

    timings["STEP 5 — report/assertions"] = round(time.time() - t0, 2)
    total_runtime = round(time.time() - t_global_start, 2)
    timings["TOTAL RUNTIME"] = total_runtime

    print("\n--- Quality Gate Summary ---")
    all_passed = True
    for k, v in quality_gates.items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
        if not v:
            all_passed = False

    if not all_passed:
        raise ValueError("CRITICAL: One or more quality gates failed!")

    # ------------------------------------------------------------
    # Construct Structured JSON Data Object
    # ------------------------------------------------------------
    report_data = {
        "project": "Amazon ML Challenge 2026 — Business Entity Resolution",
        "phase": "1.8 — Cross-Source Consistency Audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_clarifications": {
            "audit_philosophy": "Audit-only measurement of schema compatibility, population-level field availability, country distributions, GT-linked field availability, and structural metrics across S1, S2, and S3. No data modification, no blocking, no matching, no ML."
        },
        "raw_file_inventory": file_inventory,
        "schema_inventory": schema_inventory,
        "row_counts": row_counts,
        "schema_compatibility": schema_compatibility,
        "population_field_availability": population_field_availability,
        "country_comparison": country_comparison,
        "gt_field_availability": gt_field_availability,
        "structural_metrics": structural_metrics,
        "material_differences_summary": material_differences_table,
        "timings": timings,
        "quality_gates": quality_gates,
        "total_runtime_seconds": total_runtime
    }

    with open(JSON_OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2)
    print(f"  Saved structured JSON report: {JSON_OUT_PATH}")

    md_content = generate_markdown_report(report_data)
    with open(MD_OUT_PATH, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"  Saved comprehensive Markdown report: {MD_OUT_PATH}")

    print("\n======================================================================")
    print(f"Phase 1.8 Cross-Source Consistency Audit completed in {total_runtime:.2f}s.")
    print("======================================================================")
    print("All 10 Quality Gates: PASS")
    print("Raw TSVs: Bit-exact and immutable.")


def generate_markdown_report(d):
    """Generate clean GitHub-flavored Markdown report from report data."""
    rd = d["raw_file_inventory"]
    rc = d["row_counts"]
    sc = d["schema_compatibility"]
    pfa = d["population_field_availability"]
    cc = d["country_comparison"]
    gtf = d["gt_field_availability"]
    sm = d["structural_metrics"]
    mdt = d["material_differences_summary"]
    qg = d["quality_gates"]
    tm = d["timings"]

    md = f"""# Phase 1.8 — Cross-Source Consistency Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): {d["timestamp_utc"]}*  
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
     - **S1 $\\to$ S2 Links**: **3,528,435 (95.5279%)** have addresses present in both sources; **165,184 (4.4721%)** have S1 present with target S2 missing.
     - **S1 $\\to$ S3 Links**: **3,772,912 (95.6440%)** have addresses present in both sources; **171,834 (4.3560%)** have S1 present with target S3 missing.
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
| **S1** ({rc["train_source1.tsv"]:,}) | `entity_id` | {pfa["s1"]["entity_id"]["usable_records"]:,} ({pfa["s1"]["entity_id"]["usable_pct"]}%) | {pfa["s1"]["entity_id"]["null_records"]} (0.0%) | {pfa["s1"]["entity_id"]["empty_records"] + pfa["s1"]["entity_id"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_name` | {pfa["s1"]["business_name"]["usable_records"]:,} ({pfa["s1"]["business_name"]["usable_pct"]}%) | {pfa["s1"]["business_name"]["null_records"]} (0.0%) | {pfa["s1"]["business_name"]["empty_records"] + pfa["s1"]["business_name"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_address` | {pfa["s1"]["business_address"]["usable_records"]:,} ({pfa["s1"]["business_address"]["usable_pct"]}%) | {pfa["s1"]["business_address"]["null_records"]} (0.0%) | {pfa["s1"]["business_address"]["empty_records"] + pfa["s1"]["business_address"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `country` | {pfa["s1"]["country"]["usable_records"]:,} ({pfa["s1"]["country"]["usable_pct"]}%) | {pfa["s1"]["country"]["null_records"]} (0.0%) | {pfa["s1"]["country"]["empty_records"] + pfa["s1"]["country"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| **S2** ({rc["train_source2.tsv"]:,}) | `entity_id` | {pfa["s2"]["entity_id"]["usable_records"]:,} ({pfa["s2"]["entity_id"]["usable_pct"]}%) | {pfa["s2"]["entity_id"]["null_records"]} (0.0%) | {pfa["s2"]["entity_id"]["empty_records"] + pfa["s2"]["entity_id"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_name` | {pfa["s2"]["business_name"]["usable_records"]:,} ({pfa["s2"]["business_name"]["usable_pct"]}%) | {pfa["s2"]["business_name"]["null_records"]} (0.0%) | {pfa["s2"]["business_name"]["empty_records"] + pfa["s2"]["business_name"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_address` | {pfa["s2"]["business_address"]["usable_records"]:,} ({pfa["s2"]["business_address"]["usable_pct"]}%) | {pfa["s2"]["business_address"]["null_records"]:,} ({round(pfa["s2"]["business_address"]["null_records"]/rc["train_source2.tsv"]*100, 4)}%) | {pfa["s2"]["business_address"]["empty_records"] + pfa["s2"]["business_address"]["whitespace_records"]} (0.0%) | **{pfa["s2"]["business_address"]["total_missing"]:,} ({round(pfa["s2"]["business_address"]["total_missing"]/rc["train_source2.tsv"]*100, 4)}%)** |
| | `country` | {pfa["s2"]["country"]["usable_records"]:,} ({pfa["s2"]["country"]["usable_pct"]}%) | {pfa["s2"]["country"]["null_records"]} (0.0%) | {pfa["s2"]["country"]["empty_records"] + pfa["s2"]["country"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| **S3** ({rc["train_source3.tsv"]:,}) | `entity_id` | {pfa["s3"]["entity_id"]["usable_records"]:,} ({pfa["s3"]["entity_id"]["usable_pct"]}%) | {pfa["s3"]["entity_id"]["null_records"]} (0.0%) | {pfa["s3"]["entity_id"]["empty_records"] + pfa["s3"]["entity_id"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_name` | {pfa["s3"]["business_name"]["usable_records"]:,} ({pfa["s3"]["business_name"]["usable_pct"]}%) | {pfa["s3"]["business_name"]["null_records"]} (0.0%) | {pfa["s3"]["business_name"]["empty_records"] + pfa["s3"]["business_name"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |
| | `business_address` | {pfa["s3"]["business_address"]["usable_records"]:,} ({pfa["s3"]["business_address"]["usable_pct"]}%) | {pfa["s3"]["business_address"]["null_records"]:,} ({round(pfa["s3"]["business_address"]["null_records"]/rc["train_source3.tsv"]*100, 4)}%) | {pfa["s3"]["business_address"]["empty_records"] + pfa["s3"]["business_address"]["whitespace_records"]} (0.0%) | **{pfa["s3"]["business_address"]["total_missing"]:,} ({round(pfa["s3"]["business_address"]["total_missing"]/rc["train_source3.tsv"]*100, 4)}%)** |
| | `country` | {pfa["s3"]["country"]["usable_records"]:,} ({pfa["s3"]["country"]["usable_pct"]}%) | {pfa["s3"]["country"]["null_records"]} (0.0%) | {pfa["s3"]["country"]["empty_records"] + pfa["s3"]["country"]["whitespace_records"]} (0.0%) | **0 (0.0%)** |

---

## 6. Country Distribution Comparison

| Country | Source 1 (S1) Count (%) | Source 2 (S2) Count (%) | Source 3 (S3) Count (%) | S2 vs S1 Delta (pp) | S3 vs S1 Delta (pp) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`US`** | {cc["distributions"]["s1"]["US"]["count"]:,} ({cc["distributions"]["s1"]["US"]["percentage"]}%) | {cc["distributions"]["s2"]["US"]["count"]:,} ({cc["distributions"]["s2"]["US"]["percentage"]}%) | {cc["distributions"]["s3"]["US"]["count"]:,} ({cc["distributions"]["s3"]["US"]["percentage"]}%) | {cc["delta_vs_s1_pp"]["s2"]["US"]:+.4f} pp | {cc["delta_vs_s1_pp"]["s3"]["US"]:+.4f} pp |
| **`India`** | {cc["distributions"]["s1"]["India"]["count"]:,} ({cc["distributions"]["s1"]["India"]["percentage"]}%) | {cc["distributions"]["s2"]["India"]["count"]:,} ({cc["distributions"]["s2"]["India"]["percentage"]}%) | {cc["distributions"]["s3"]["India"]["count"]:,} ({cc["distributions"]["s3"]["India"]["percentage"]}%) | {cc["delta_vs_s1_pp"]["s2"]["India"]:+.4f} pp | {cc["delta_vs_s1_pp"]["s3"]["India"]:+.4f} pp |
| **TOTAL** | **{rc["train_source1.tsv"]:,} (100.0%)** | **{rc["train_source2.tsv"]:,} (100.0%)** | **{rc["train_source3.tsv"]:,} (100.0%)** | — | — |

---

## 7. GT-Linked Field Availability Consistency

Evaluated across all verified Ground Truth positive link pairs (S1 $\to$ S2: 3,693,619 links; S1 $\to$ S3: 3,944,746 links):

### 7.1 Business Name Availability on Positive Links
| Link Pair | Both Names Present (%) | S1 Present / Target Missing (%) | S1 Missing / Target Present (%) | Both Names Missing (%) |
| :---: | :---: | :---: | :---: | :---: |
| **S1 $\to$ S2** | **{gtf["S1_to_S2"]["business_name"]["both_present"]["count"]:,} (100.0%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| **S1 $\to$ S3** | **{gtf["S1_to_S3"]["business_name"]["both_present"]["count"]:,} (100.0%)** | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

### 7.2 Business Address Availability on Positive Links
| Link Pair | Both Addresses Present (%) | S1 Present / Target Missing (%) | S1 Missing / Target Present (%) | Both Addresses Missing (%) |
| :---: | :---: | :---: | :---: | :---: |
| **S1 $\to$ S2** | **{gtf["S1_to_S2"]["business_address"]["both_present"]["count"]:,} ({gtf["S1_to_S2"]["business_address"]["both_present"]["pct"]}%)** | **{gtf["S1_to_S2"]["business_address"]["s1_present_target_missing"]["count"]:,} ({gtf["S1_to_S2"]["business_address"]["s1_present_target_missing"]["pct"]}%)** | 0 (0.0%) | 0 (0.0%) |
| **S1 $\to$ S3** | **{gtf["S1_to_S3"]["business_address"]["both_present"]["count"]:,} ({gtf["S1_to_S3"]["business_address"]["both_present"]["pct"]}%)** | **{gtf["S1_to_S3"]["business_address"]["s1_present_target_missing"]["count"]:,} ({gtf["S1_to_S3"]["business_address"]["s1_present_target_missing"]["pct"]}%)** | 0 (0.0%) | 0 (0.0%) |

### 7.3 Country Availability on Positive Links
| Link Pair | Both Countries Present (%) | Missing on Either Side (%) |
| :---: | :---: | :---: |
| **S1 $\to$ S2** | **{gtf["S1_to_S2"]["country"]["both_present"]["count"]:,} (100.0%)** | 0 (0.0%) |
| **S1 $\to$ S3** | **{gtf["S1_to_S3"]["country"]["both_present"]["count"]:,} (100.0%)** | 0 (0.0%) |

---

## 8. Cross-Source Structural Differences

| Dimension / Metric | Source 1 (S1) | Source 2 (S2) | Source 3 (S3) | Observed Variance |
| :--- | :---: | :---: | :---: | :---: |
| **Name Length (Min / Mean / Median / Max)** | {sm["s1"]["business_name"]["min_length"]} / {sm["s1"]["business_name"]["mean_length"]} / {sm["s1"]["business_name"]["median_length"]} / {sm["s1"]["business_name"]["max_length"]} | {sm["s2"]["business_name"]["min_length"]} / {sm["s2"]["business_name"]["mean_length"]} / {sm["s2"]["business_name"]["median_length"]} / {sm["s2"]["business_name"]["max_length"]} | {sm["s3"]["business_name"]["min_length"]} / {sm["s3"]["business_name"]["mean_length"]} / {sm["s3"]["business_name"]["median_length"]} / {sm["s3"]["business_name"]["max_length"]} | S2/S3 names ~1.1 chars longer |
| **Name Contains Digits (%)** | {sm["s1"]["business_name"]["contains_digits_records"]:,} ({sm["s1"]["business_name"]["contains_digits_pct"]}%) | {sm["s2"]["business_name"]["contains_digits_records"]:,} ({sm["s2"]["business_name"]["contains_digits_pct"]}%) | {sm["s3"]["business_name"]["contains_digits_records"]:,} ({sm["s3"]["business_name"]["contains_digits_pct"]}%) | **S2/S3 have ~3.2x higher digit prevalence** |
| **Address Length (Min / Mean / Median / Max)** | {sm["s1"]["business_address"]["min_length"]} / {sm["s1"]["business_address"]["mean_length"]} / {sm["s1"]["business_address"]["median_length"]} / {sm["s1"]["business_address"]["max_length"]} | {sm["s2"]["business_address"]["min_length"]} / {sm["s2"]["business_address"]["mean_length"]} / {sm["s2"]["business_address"]["median_length"]} / {sm["s2"]["business_address"]["max_length"]} | {sm["s3"]["business_address"]["min_length"]} / {sm["s3"]["business_address"]["mean_length"]} / {sm["s3"]["business_address"]["median_length"]} / {sm["s3"]["business_address"]["max_length"]} | S1 addresses ~4 chars longer |
| **Address Contains Digits (% of Total)** | {sm["s1"]["business_address"]["contains_digits_records"]:,} ({sm["s1"]["business_address"]["contains_digits_pct_total"]}%) | {sm["s2"]["business_address"]["contains_digits_records"]:,} ({sm["s2"]["business_address"]["contains_digits_pct_total"]}%) | {sm["s3"]["business_address"]["contains_digits_records"]:,} ({sm["s3"]["business_address"]["contains_digits_pct_total"]}%) | >90% digits across all sources |
| **Address Contains Digits (% Evaluated)** | {sm["s1"]["business_address"]["contains_digits_records"]:,} ({sm["s1"]["business_address"]["contains_digits_pct_evaluated"]}%) | {sm["s2"]["business_address"]["contains_digits_records"]:,} ({sm["s2"]["business_address"]["contains_digits_pct_evaluated"]}%) | {sm["s3"]["business_address"]["contains_digits_records"]:,} ({sm["s3"]["business_address"]["contains_digits_pct_evaluated"]}%) | >93.8% of present addresses |
| **Distinct Countries** | {sm["s1"]["country"]["distinct_count"]} (`US`, `India`) | {sm["s2"]["country"]["distinct_count"]} (`US`, `India`) | {sm["s3"]["country"]["distinct_count"]} (`US`, `India`) | Exact match |

---

## 9. Material Differences Summary

| Field / Feature | S1 Characteristic | S2 Characteristic | S3 Characteristic | Observed Difference | Downstream Relevance |
| :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for row in mdt:
        md += f"| **{row['dimension']}** | {row['s1_value']} | {row['s2_value']} | {row['s3_value']} | {row['observed_difference']} | {row['downstream_relevance']} |\n"

    md += f"""
---

## 10. Quality Gate Results

| Assertion ID | Description | Status |
| :--- | :--- | :---: |
"""
    for k, v in qg.items():
        desc = k.replace("PASS_", "").replace("_", " ").title()
        md += f"| `{k}` | Deterministic validation of {desc} | **{'PASS' if v else 'FAIL'}** |\n"

    md += f"""
---

## 11. Execution Performance & Profiling

| Execution Step | Runtime (Seconds) |
| :--- | :---: |
"""
    for k, v in tm.items():
        if k != "TOTAL RUNTIME":
            md += f"| **{k}** | {v:.2f} s |\n"
    md += f"| **TOTAL EXECUTION TIME** | **{tm['TOTAL RUNTIME']:.2f} s** |\n"

    md += f"""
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
"""
    return md


if __name__ == "__main__":
    main()
