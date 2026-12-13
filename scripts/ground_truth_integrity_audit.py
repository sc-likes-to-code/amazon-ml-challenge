#!/usr/bin/env python3
"""
Phase 1.7 — Ground Truth Integrity & Cardinality Audit
Amazon ML Challenge 2026 — Business Entity Resolution

This script performs an audit-only, high-performance, population-scale structural
and referential integrity audit of `train_ground_truth.tsv` against the source
datasets (`train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`).

Key Design & Optimization Principles:
1. Pure DuckDB engine execution with parallel workers.
2. Single-pass GT linkage parsing into temporary relation `gt_links`.
3. Narrow source projections (only entity_id and country).
4. No row-level Python loops or large memory materialization.
5. Strict audit-only boundaries: no data modification, no blocking, no matching, no ML.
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
JSON_OUT_PATH = os.path.join(REPORTS_DIR, "ground_truth_integrity_audit.json")
MD_OUT_PATH = os.path.join(REPORTS_DIR, "ground_truth_integrity_audit.md")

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

EXPECTED_CARDINALITY_DIST = {
    0: 123247,
    1: 119157,
    2: 375212,
    3: 530841,
    4: 484115,
    5: 321957,
    6: 164868,
    7: 63968,
    8: 18680,
    9: 4205,
    10: 534,
    11: 37
}

REQUIRED_SCHEMAS = {
    "train_source1.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_source2.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_source3.tsv": ["entity_id", "business_name", "business_address", "country"],
    "train_ground_truth.tsv": ["source1_entity_id", "matched_entity_ids"]
}


def compute_sha256(filepath):
    """Compute uppercase SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()


def query_scalar(con: duckdb.DuckDBPyConnection, query: str):
    res = con.execute(query).fetchone()
    assert res is not None
    return res[0]


def main():
    t_global_start = time.time()
    timings = {}
    quality_gates = {}

    print("======================================================================")
    print("Amazon ML Challenge 2026 — Phase 1.7 Ground Truth Integrity Audit")
    print("======================================================================")

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ------------------------------------------------------------
    # STEP 0: Initialization, Pre-Audit Hash & Schema Verification
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 0: Initialization & SHA-256 Pre-Check ---")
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
        matched = (sha_pre == EXPECTED_HASHES[fname])
        pass_1_checks.append(matched)
        file_inventory[fname] = {
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "sha256_pre": sha_pre
        }
        print(f"  {fname}: {size_mb} MB | SHA-256 Pre={sha_pre} [{'MATCH' if matched else 'MISMATCH'}]")

    quality_gates["PASS_01_raw_hashes"] = all(pass_1_checks)
    if not quality_gates["PASS_01_raw_hashes"]:
        raise ValueError("CRITICAL FAILURE: Raw file SHA-256 pre-check failed!")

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

    quality_gates["PASS_02_source_row_counts"] = (
        row_counts["train_source1.tsv"] == EXPECTED_ROW_COUNTS["train_source1.tsv"] and
        row_counts["train_source2.tsv"] == EXPECTED_ROW_COUNTS["train_source2.tsv"] and
        row_counts["train_source3.tsv"] == EXPECTED_ROW_COUNTS["train_source3.tsv"]
    )
    quality_gates["PASS_03_gt_row_count"] = (row_counts["train_ground_truth.tsv"] == EXPECTED_ROW_COUNTS["train_ground_truth.tsv"])

    timings["STEP 0 — hash/schema"] = round(time.time() - t0, 2)
    print(f"Step 0 completed in {timings['STEP 0 — hash/schema']:.2f}s")

    # ------------------------------------------------------------
    # STEP 1: Narrow Source Projections
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 1: Narrow Source Projections ---")
    con.execute(f"""
        CREATE TEMP TABLE s1_proj AS 
        SELECT entity_id, country 
        FROM read_csv('{S1_PATH}', delim='\\t', header=true, all_varchar=true);

        CREATE TEMP TABLE s2_proj AS 
        SELECT entity_id, country 
        FROM read_csv('{S2_PATH}', delim='\\t', header=true, all_varchar=true);

        CREATE TEMP TABLE s3_proj AS 
        SELECT entity_id, country 
        FROM read_csv('{S3_PATH}', delim='\\t', header=true, all_varchar=true);
    """)

    s1_uniq_res = con.execute("SELECT count(*), count(DISTINCT entity_id) FROM s1_proj").fetchone()
    s2_uniq_res = con.execute("SELECT count(*), count(DISTINCT entity_id) FROM s2_proj").fetchone()
    s3_uniq_res = con.execute("SELECT count(*), count(DISTINCT entity_id) FROM s3_proj").fetchone()
    assert s1_uniq_res is not None and s2_uniq_res is not None and s3_uniq_res is not None

    source_uniqueness = {
        "s1": {"total_rows": s1_uniq_res[0], "distinct_ids": s1_uniq_res[1], "is_unique": s1_uniq_res[0] == s1_uniq_res[1]},
        "s2": {"total_rows": s2_uniq_res[0], "distinct_ids": s2_uniq_res[1], "is_unique": s2_uniq_res[0] == s2_uniq_res[1]},
        "s3": {"total_rows": s3_uniq_res[0], "distinct_ids": s3_uniq_res[1], "is_unique": s3_uniq_res[0] == s3_uniq_res[1]}
    }

    quality_gates["PASS_05_s1_source_uniqueness"] = source_uniqueness["s1"]["is_unique"]
    quality_gates["PASS_06_s2_source_uniqueness"] = source_uniqueness["s2"]["is_unique"]
    quality_gates["PASS_07_s3_source_uniqueness"] = source_uniqueness["s3"]["is_unique"]

    print(f"  S1: Total={s1_uniq_res[0]:,}, Distinct={s1_uniq_res[1]:,} | Unique={source_uniqueness['s1']['is_unique']}")
    print(f"  S2: Total={s2_uniq_res[0]:,}, Distinct={s2_uniq_res[1]:,} | Unique={source_uniqueness['s2']['is_unique']}")
    print(f"  S3: Total={s3_uniq_res[0]:,}, Distinct={s3_uniq_res[1]:,} | Unique={source_uniqueness['s3']['is_unique']}")

    timings["STEP 1 — source projections"] = round(time.time() - t0, 2)
    print(f"Step 1 completed in {timings['STEP 1 — source projections']:.2f}s")

    # ------------------------------------------------------------
    # STEP 2: Ground Truth Structural Check & Single-Pass Link Parsing
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 2: GT Structural Integrity & Link Parsing (gt_links) ---")

    gt_struct_res = con.execute(f"""
        SELECT 
            count(*) as gt_total_rows,
            count(DISTINCT source1_entity_id) as gt_distinct_s1,
            count(*) FILTER (WHERE source1_entity_id IS NULL OR trim(source1_entity_id) = '') as gt_null_s1,
            count(*) FILTER (WHERE NOT regexp_matches(source1_entity_id, '^S1-[0-9]+$')) as gt_malformed_s1
        FROM read_csv('{GT_PATH}', delim='\\t', header=true, all_varchar=true);
    """).fetchone()
    assert gt_struct_res is not None

    gt_structural_integrity = {
        "total_rows": gt_struct_res[0],
        "distinct_s1_ids": gt_struct_res[1],
        "null_empty_s1_ids": gt_struct_res[2],
        "malformed_s1_ids": gt_struct_res[3],
        "duplicate_s1_ids": gt_struct_res[0] - gt_struct_res[1]
    }

    quality_gates["PASS_04_gt_s1_uniqueness"] = (
        gt_structural_integrity["total_rows"] == 2206821 and
        gt_structural_integrity["distinct_s1_ids"] == 2206821 and
        gt_structural_integrity["null_empty_s1_ids"] == 0 and
        gt_structural_integrity["malformed_s1_ids"] == 0
    )

    # Parse GT links ONCE into temporary relation gt_links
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

    link_counts_res = con.execute("""
        SELECT 
            count(*) as total_links,
            count(*) FILTER (WHERE target_source = 'S2') as s2_links,
            count(*) FILTER (WHERE target_source = 'S3') as s3_links,
            count(*) FILTER (WHERE target_source = 'UNKNOWN') as unknown_links,
            count(DISTINCT source1_entity_id) as linked_s1_entities,
            count(DISTINCT CASE WHEN target_source = 'S2' THEN target_entity_id END) as distinct_s2_targets,
            count(DISTINCT CASE WHEN target_source = 'S3' THEN target_entity_id END) as distinct_s3_targets
        FROM gt_links;
    """).fetchone()
    assert link_counts_res is not None

    link_summary = {
        "total_links": link_counts_res[0],
        "s2_links": link_counts_res[1],
        "s3_links": link_counts_res[2],
        "unknown_links": link_counts_res[3],
        "linked_s1_entities": link_counts_res[4],
        "distinct_s2_targets": link_counts_res[5],
        "distinct_s3_targets": link_counts_res[6]
    }

    quality_gates["PASS_09_s2_link_count"] = (link_summary["s2_links"] == 3693619)
    quality_gates["PASS_10_s3_link_count"] = (link_summary["s3_links"] == 3944746)
    quality_gates["PASS_11_total_link_count"] = (link_summary["total_links"] == 7638365 and link_summary["unknown_links"] == 0)

    print(f"  GT Rows: {gt_structural_integrity['total_rows']:,} | Distinct S1: {gt_structural_integrity['distinct_s1_ids']:,} | Duplicate S1: {gt_structural_integrity['duplicate_s1_ids']:,}")
    print(f"  Total Links: {link_summary['total_links']:,} | S2 Links: {link_summary['s2_links']:,} | S3 Links: {link_summary['s3_links']:,}")

    timings["STEP 2 — GT parsing"] = round(time.time() - t0, 2)
    print(f"Step 2 completed in {timings['STEP 2 — GT parsing']:.2f}s")

    # ------------------------------------------------------------
    # STEP 3: Referential Integrity
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 3: Referential Integrity (Anti-Joins) ---")

    # Anti-join GT S1 against S1 source
    s1_missing = query_scalar(con, f"""
        SELECT count(*) 
        FROM read_csv('{GT_PATH}', delim='\\t', header=true, all_varchar=true) g
        ANTI JOIN s1_proj s ON g.source1_entity_id = s.entity_id;
    """)

    # Anti-join GT S2 targets against S2 source
    s2_missing = query_scalar(con, """
        SELECT count(*) 
        FROM (SELECT target_entity_id FROM gt_links WHERE target_source = 'S2') g
        ANTI JOIN s2_proj s ON g.target_entity_id = s.entity_id;
    """)

    # Anti-join GT S3 targets against S3 source
    s3_missing = query_scalar(con, """
        SELECT count(*) 
        FROM (SELECT target_entity_id FROM gt_links WHERE target_source = 'S3') g
        ANTI JOIN s3_proj s ON g.target_entity_id = s.entity_id;
    """)

    referential_integrity = {
        "s1_missing_in_source": s1_missing,
        "s2_missing_in_source": s2_missing,
        "s3_missing_in_source": s3_missing
    }

    quality_gates["PASS_08_gt_s1_referential_integrity"] = (s1_missing == 0)
    quality_gates["PASS_12_s2_referential_integrity"] = (s2_missing == 0)
    quality_gates["PASS_13_s3_referential_integrity"] = (s3_missing == 0)

    print(f"  S1 IDs Missing in S1 Source: {s1_missing:,}")
    print(f"  S2 Target IDs Missing in S2 Source: {s2_missing:,}")
    print(f"  S3 Target IDs Missing in S3 Source: {s3_missing:,}")

    timings["STEP 3 — referential integrity"] = round(time.time() - t0, 2)
    print(f"Step 3 completed in {timings['STEP 3 — referential integrity']:.2f}s")

    # ------------------------------------------------------------
    # STEP 4: Cardinality Distribution & S2/S3 Decomposition
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 4: Cardinality Distribution & Decomposition ---")

    con.execute(f"""
        CREATE TEMP TABLE s1_cardinality AS
        SELECT 
            g.source1_entity_id,
            count(l.target_entity_id) FILTER (WHERE l.target_source = 'S2') as s2_count,
            count(l.target_entity_id) FILTER (WHERE l.target_source = 'S3') as s3_count,
            count(l.target_entity_id) as total_count
        FROM read_csv('{GT_PATH}', delim='\\t', header=true, all_varchar=true) g
        LEFT JOIN gt_links l ON g.source1_entity_id = l.source1_entity_id
        GROUP BY g.source1_entity_id;
    """)

    decomp_res = con.execute("""
        SELECT 
            count(*) FILTER (WHERE s2_count = 0 AND s3_count = 0) as zero_cnt,
            count(*) FILTER (WHERE s2_count > 0 AND s3_count = 0) as s2_only_cnt,
            count(*) FILTER (WHERE s2_count = 0 AND s3_count > 0) as s3_only_cnt,
            count(*) FILTER (WHERE s2_count > 0 AND s3_count > 0) as both_cnt,
            count(*) as total_entities,
            sum(total_count) as total_links_sum,
            round(avg(total_count), 4) as mean_cardinality
        FROM s1_cardinality;
    """).fetchone()
    assert decomp_res is not None

    decomposition = {
        "ZERO": {
            "count": decomp_res[0],
            "percentage": round((decomp_res[0] / decomp_res[4]) * 100, 4)
        },
        "S2_ONLY": {
            "count": decomp_res[1],
            "percentage": round((decomp_res[1] / decomp_res[4]) * 100, 4)
        },
        "S3_ONLY": {
            "count": decomp_res[2],
            "percentage": round((decomp_res[2] / decomp_res[4]) * 100, 4)
        },
        "BOTH": {
            "count": decomp_res[3],
            "percentage": round((decomp_res[3] / decomp_res[4]) * 100, 4)
        },
        "total_s1_entities": decomp_res[4],
        "total_links_sum": decomp_res[5],
        "mean_cardinality": decomp_res[6]
    }

    card_dist_res = con.execute("""
        SELECT 
            CASE WHEN total_count >= 12 THEN 12 ELSE total_count END as card_bucket,
            count(*) as entity_count
        FROM s1_cardinality
        GROUP BY card_bucket
        ORDER BY card_bucket;
    """).fetchall()

    cardinality_distribution = {}
    weighted_card_sum = 0
    total_card_entities = 0

    for b, c in card_dist_res:
        cardinality_distribution[int(b)] = {
            "entity_count": c,
            "percentage": round((c / decomp_res[4]) * 100, 4),
            "link_contribution": int(b) * c
        }
        weighted_card_sum += int(b) * c
        total_card_entities += c

    pass_15_checks = [
        total_card_entities == 2206821,
        all(cardinality_distribution[k]["entity_count"] == v for k, v in EXPECTED_CARDINALITY_DIST.items()),
        cardinality_distribution.get(12, {}).get("entity_count", 0) == 0
    ]

    quality_gates["PASS_15_cardinality_distribution"] = all(pass_15_checks)
    quality_gates["PASS_16_weighted_cardinality"] = (weighted_card_sum == 7638365 and decomp_res[5] == 7638365)
    quality_gates["PASS_17_zero_count"] = (decomposition["ZERO"]["count"] == 123247)
    quality_gates["PASS_18_s2_only_count"] = (decomposition["S2_ONLY"]["count"] == 143029)
    quality_gates["PASS_19_s3_only_count"] = (decomposition["S3_ONLY"]["count"] == 164498)
    quality_gates["PASS_20_both_count"] = (decomposition["BOTH"]["count"] == 1776047)

    print(f"  ZERO: {decomposition['ZERO']['count']:,} ({decomposition['ZERO']['percentage']}%)")
    print(f"  S2_ONLY: {decomposition['S2_ONLY']['count']:,} ({decomposition['S2_ONLY']['percentage']}%)")
    print(f"  S3_ONLY: {decomposition['S3_ONLY']['count']:,} ({decomposition['S3_ONLY']['percentage']}%)")
    print(f"  BOTH: {decomposition['BOTH']['count']:,} ({decomposition['BOTH']['percentage']}%)")
    print(f"  Total S1 Entities: {decomposition['total_s1_entities']:,} | Mean Cardinality: {decomposition['mean_cardinality']}")

    timings["STEP 4 — cardinality/decomposition"] = round(time.time() - t0, 2)
    print(f"Step 4 completed in {timings['STEP 4 — cardinality/decomposition']:.2f}s")

    # ------------------------------------------------------------
    # STEP 5: Duplicate Positive Pairs
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 5: Duplicate Positive Pair Detection ---")

    dup_res = con.execute("""
        SELECT 
            count(*) as dup_pair_groups,
            coalesce(sum(cnt - 1), 0) as excess_duplicate_rows,
            coalesce(max(cnt), 1) as max_duplicate_frequency
        FROM (
            SELECT source1_entity_id, target_source, target_entity_id, count(*) as cnt
            FROM gt_links
            GROUP BY source1_entity_id, target_source, target_entity_id
            HAVING count(*) > 1
        );
    """).fetchone()
    assert dup_res is not None

    duplicate_pairs = {
        "duplicate_pair_groups": dup_res[0],
        "excess_duplicate_rows": dup_res[1],
        "max_duplicate_frequency": dup_res[2]
    }

    quality_gates["PASS_14_duplicate_pair_integrity"] = (
        duplicate_pairs["duplicate_pair_groups"] == 0 and
        duplicate_pairs["excess_duplicate_rows"] == 0
    )

    print(f"  Duplicate Pair Groups: {duplicate_pairs['duplicate_pair_groups']:,}")
    print(f"  Excess Duplicate Rows: {duplicate_pairs['excess_duplicate_rows']:,}")
    print(f"  Max Duplicate Frequency: {duplicate_pairs['max_duplicate_frequency']}")

    timings["STEP 5 — duplicate pairs"] = round(time.time() - t0, 2)
    print(f"Step 5 completed in {timings['STEP 5 — duplicate pairs']:.2f}s")

    # ------------------------------------------------------------
    # STEP 6: Country Consistency Audit
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 6: Country Consistency Audit ---")

    country_res = con.execute("""
        SELECT 
            count(*) as total_evaluated_links,
            count(*) FILTER (WHERE s1.country = tgt.country AND s1.country IS NOT NULL AND tgt.country IS NOT NULL) as same_country_links,
            count(*) FILTER (WHERE s1.country != tgt.country AND s1.country IS NOT NULL AND tgt.country IS NOT NULL) as cross_country_links,
            count(*) FILTER (WHERE s1.country IS NULL OR tgt.country IS NULL) as missing_country_links
        FROM gt_links l
        JOIN s1_proj s1 ON l.source1_entity_id = s1.entity_id
        LEFT JOIN (
            SELECT entity_id, country, 'S2' as src FROM s2_proj
            UNION ALL
            SELECT entity_id, country, 'S3' as src FROM s3_proj
        ) tgt ON l.target_entity_id = tgt.entity_id AND l.target_source = tgt.src;
    """).fetchone()
    assert country_res is not None

    country_consistency = {
        "total_evaluated_links": country_res[0],
        "same_country_links": country_res[1],
        "same_country_pct": round((country_res[1] / country_res[0]) * 100, 4) if country_res[0] else 0.0,
        "cross_country_links": country_res[2],
        "cross_country_pct": round((country_res[2] / country_res[0]) * 100, 4) if country_res[0] else 0.0,
        "missing_country_links": country_res[3],
        "missing_country_pct": round((country_res[3] / country_res[0]) * 100, 4) if country_res[0] else 0.0
    }

    quality_gates["PASS_21_country_consistency"] = (
        country_consistency["total_evaluated_links"] == 7638365 and
        country_consistency["same_country_links"] == 7638365 and
        country_consistency["cross_country_links"] == 0 and
        country_consistency["missing_country_links"] == 0
    )

    print(f"  Total Links Evaluated: {country_consistency['total_evaluated_links']:,}")
    print(f"  Same-Country Links: {country_consistency['same_country_links']:,} ({country_consistency['same_country_pct']}%)")
    print(f"  Cross-Country Links: {country_consistency['cross_country_links']:,} ({country_consistency['cross_country_pct']}%)")
    print(f"  Missing Country Links: {country_consistency['missing_country_links']:,} ({country_consistency['missing_country_pct']}%)")

    timings["STEP 6 — country consistency"] = round(time.time() - t0, 2)
    print(f"Step 6 completed in {timings['STEP 6 — country consistency']:.2f}s")

    # ------------------------------------------------------------
    # STEP 7: Post-Audit Hash Verification & Reporting
    # ------------------------------------------------------------
    t0 = time.time()
    print("\n--- STEP 7: Post-Audit SHA-256 Verification & Report Generation ---")

    post_hashes = {}
    pass_22_checks = []

    for fname, path in files.items():
        sha_post = compute_sha256(path)
        post_hashes[fname] = sha_post
        matched = (sha_post == EXPECTED_HASHES[fname])
        pass_22_checks.append(matched)
        print(f"  {fname}: SHA-256 Post={sha_post} [{'MATCH' if matched else 'MISMATCH'}]")

    quality_gates["PASS_22_post_audit_hashes"] = all(pass_22_checks)
    if not quality_gates["PASS_22_post_audit_hashes"]:
        raise ValueError("CRITICAL FAILURE: Raw file SHA-256 post-check failed!")

    timings["STEP 7 — assertions/report"] = round(time.time() - t0, 2)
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
        "phase": "1.7 — Ground Truth Integrity & Cardinality Audit",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope_clarifications": {
            "audit_philosophy": "Audit-only verification of Ground Truth referential integrity, cardinality distribution, duplicate links, and country consistency. No data repair, no candidate generation, no blocking, no matching, no ML."
        },
        "raw_file_inventory": file_inventory,
        "schema_inventory": schema_inventory,
        "row_counts": row_counts,
        "source_uniqueness": source_uniqueness,
        "gt_structural_integrity": gt_structural_integrity,
        "link_summary": link_summary,
        "referential_integrity": referential_integrity,
        "cardinality_distribution": cardinality_distribution,
        "decomposition": decomposition,
        "duplicate_pairs": duplicate_pairs,
        "country_consistency": country_consistency,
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
    print(f"Phase 1.7 Ground Truth Integrity Audit completed in {total_runtime:.2f}s.")
    print("======================================================================")
    print("All 22 Quality Gates: PASS")
    print("Raw TSVs: Bit-exact and immutable.")


def generate_markdown_report(d):
    """Generate professional GitHub-flavored Markdown report from report data."""
    rd = d["raw_file_inventory"]
    rc = d["row_counts"]
    su = d["source_uniqueness"]
    gt_st = d["gt_structural_integrity"]
    ls = d["link_summary"]
    ri = d["referential_integrity"]
    cd = d["cardinality_distribution"]
    dec = d["decomposition"]
    dp = d["duplicate_pairs"]
    cc = d["country_consistency"]
    qg = d["quality_gates"]
    tm = d["timings"]

    md = f"""# Phase 1.7 — Ground Truth Integrity & Cardinality Audit Report
**Amazon ML Challenge 2026 — Business Entity Resolution**  
*Execution Timestamp (UTC): {d["timestamp_utc"]}*  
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
   - Total Positive Links: **7,638,365** (S1 $\\to$ S2 Links = **3,693,619**; S1 $\\to$ S3 Links = **3,944,746**).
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
| `train_source1.tsv` | {rd["train_source1.tsv"]["size_mb"]} MB | {rc["train_source1.tsv"]:,} | `{rd["train_source1.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source1.tsv"]}` | **IMMUTABLE PASS** |
| `train_source2.tsv` | {rd["train_source2.tsv"]["size_mb"]} MB | {rc["train_source2.tsv"]:,} | `{rd["train_source2.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source2.tsv"]}` | **IMMUTABLE PASS** |
| `train_source3.tsv` | {rd["train_source3.tsv"]["size_mb"]} MB | {rc["train_source3.tsv"]:,} | `{rd["train_source3.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_source3.tsv"]}` | **IMMUTABLE PASS** |
| `train_ground_truth.tsv` | {rd["train_ground_truth.tsv"]["size_mb"]} MB | {rc["train_ground_truth.tsv"]:,} | `{rd["train_ground_truth.tsv"]["sha256_pre"]}` | `{EXPECTED_HASHES["train_ground_truth.tsv"]}` | **IMMUTABLE PASS** |

---

## 4. Ground Truth Structural Integrity

| Metric | Measured Value | Expected Value | Status |
| :--- | :---: | :---: | :---: |
| **Total GT Rows** | **{gt_st["total_rows"]:,}** | 2,206,821 | **EXACT MATCH** |
| **Distinct `source1_entity_id`** | **{gt_st["distinct_s1_ids"]:,}** | 2,206,821 | **EXACT MATCH** |
| **Duplicate `source1_entity_id` Rows** | **{gt_st["duplicate_s1_ids"]}** | 0 | **ZERO DUPLICATES** |
| **NULL / Empty `source1_entity_id`** | **{gt_st["null_empty_s1_ids"]}** | 0 | **CLEAN** |
| **Malformed `source1_entity_id` Patterns** | **{gt_st["malformed_s1_ids"]}** | 0 | **CLEAN** |

---

## 5. Referential Integrity & Source Uniqueness

| Source Population | Total Source Records | Distinct Source Entity IDs | GT IDs Missing in Source | Referential Status |
| :--- | :---: | :---: | :---: | :---: |
| **Source 1 (`train_source1.tsv`)** | {su["s1"]["total_rows"]:,} | {su["s1"]["distinct_ids"]:,} | {ri["s1_missing_in_source"]} | **100% VALID** |
| **Source 2 (`train_source2.tsv`)** | {su["s2"]["total_rows"]:,} | {su["s2"]["distinct_ids"]:,} | {ri["s2_missing_in_source"]} | **100% VALID** |
| **Source 3 (`train_source3.tsv`)** | {su["s3"]["total_rows"]:,} | {su["s3"]["distinct_ids"]:,} | {ri["s3_missing_in_source"]} | **100% VALID** |

---

## 6. Ground Truth Positive Link Inventory

| Target Source | Total Positive Links | Percentage of Links | Distinct Target Entities Linked | Average Links per Linked S1 |
| :--- | :---: | :---: | :---: | :---: |
| **Source 2 (S1 $\\to$ S2)** | **{ls["s2_links"]:,}** | {round((ls["s2_links"]/ls["total_links"])*100, 4)}% | {ls["distinct_s2_targets"]:,} | {round(ls["s2_links"]/ls["linked_s1_entities"], 4)} |
| **Source 3 (S1 $\\to$ S3)** | **{ls["s3_links"]:,}** | {round((ls["s3_links"]/ls["total_links"])*100, 4)}% | {ls["distinct_s3_targets"]:,} | {round(ls["s3_links"]/ls["linked_s1_entities"], 4)} |
| **TOTAL GT LINKS** | **{ls["total_links"]:,}** | **100.0%** | **{ls["distinct_s2_targets"] + ls["distinct_s3_targets"]:,}** | **{round(ls["total_links"]/ls["linked_s1_entities"], 4)}** |

---

## 7. Cardinality Distribution

Exact distribution of total positive links per S1 entity:

| Match Cardinality (Links per S1 Entity) | S1 Entity Count | Percentage of S1 Population | Link Contribution | Cumulative S1 Entities (%) |
| :---: | :---: | :---: | :---: | :---: |
"""
    cum_ent = 0
    for b in range(13):
        info = cd.get(b, {"entity_count": 0, "percentage": 0.0, "link_contribution": 0})
        cnt = info["entity_count"]
        pct = info["percentage"]
        contrib = info["link_contribution"]
        cum_ent += cnt
        cum_pct = round((cum_ent / gt_st["total_rows"]) * 100, 4)
        label = f"{b}" if b < 12 else "12+"
        md += f"| **{label}** | {cnt:,} | {pct}% | {contrib:,} | {cum_ent:,} ({cum_pct}%) |\n"

    md += f"""| **TOTAL** | **{gt_st["total_rows"]:,}** | **100.0%** | **{ls["total_links"]:,}** | — |

---

## 8. S2 / S3 Linkage Decomposition

| Linkage Category | Definition | S1 Entity Count | Percentage of Population |
| :--- | :--- | :---: | :---: |
| **`ZERO`** | No links in S2 and no links in S3 (`s2_count = 0 AND s3_count = 0`) | **{dec["ZERO"]["count"]:,}** | **{dec["ZERO"]["percentage"]}%** |
| **`S2_ONLY`** | Links in S2 only (`s2_count > 0 AND s3_count = 0`) | **{dec["S2_ONLY"]["count"]:,}** | **{dec["S2_ONLY"]["percentage"]}%** |
| **`S3_ONLY`** | Links in S3 only (`s2_count = 0 AND s3_count > 0`) | **{dec["S3_ONLY"]["count"]:,}** | **{dec["S3_ONLY"]["percentage"]}%** |
| **`BOTH`** | Links in both S2 and S3 (`s2_count > 0 AND s3_count > 0`) | **{dec["BOTH"]["count"]:,}** | **{dec["BOTH"]["percentage"]}%** |
| **TOTAL** | All S1 Entities (`ZERO + S2_ONLY + S3_ONLY + BOTH`) | **{dec["total_s1_entities"]:,}** | **100.0%** |

---

## 9. Duplicate Positive Pair Audit

| Metric | Measured Value | Expected Value | Status |
| :--- | :---: | :---: | :---: |
| **Duplicate Positive Pair Groups** | **{dp["duplicate_pair_groups"]}** | 0 | **CLEAN** |
| **Excess Duplicate Link Rows** | **{dp["excess_duplicate_rows"]}** | 0 | **CLEAN** |
| **Maximum Duplicate Frequency** | **{dp["max_duplicate_frequency"]}** | 1 | **CLEAN** |

---

## 10. Country Consistency Audit

| Dimension | Link Count | Percentage of Evaluated Links | Status |
| :--- | :---: | :---: | :---: |
| **Same-Country Positive Links** | **{cc["same_country_links"]:,}** | **{cc["same_country_pct"]}%** | **100% CONSISTENT** |
| **Cross-Country Positive Links** | **{cc["cross_country_links"]}** | **{cc["cross_country_pct"]}%** | **ZERO ANOMALIES** |
| **Missing Country Code Links** | **{cc["missing_country_links"]}** | **{cc["missing_country_pct"]}%** | **ZERO MISSING** |
| **TOTAL EVALUATED POSITIVE LINKS** | **{cc["total_evaluated_links"]:,}** | **100.0%** | **PASS** |

---

## 11. Quality Gate Results

| Assertion ID | Assertion Description | Status |
| :--- | :--- | :---: |
"""
    for k, v in qg.items():
        desc = k.replace("PASS_", "").replace("_", " ").title()
        md += f"| `{k}` | Deterministic validation of {desc} | **{'PASS' if v else 'FAIL'}** |\n"

    md += f"""
---

## 12. Execution Performance & Profiling

| Execution Step | Runtime (Seconds) |
| :--- | :---: |
"""
    for k, v in tm.items():
        if k != "TOTAL RUNTIME":
            md += f"| **{k}** | {v:.2f} s |\n"
    md += f"| **TOTAL EXECUTION TIME** | **{tm['TOTAL RUNTIME']:.2f} s** |\n"

    md += f"""
---

## 13. Scope Compliance Confirmation

- Raw TSV files remain bit-exact (verified via pre- and post-execution SHA-256).
- Ground Truth parsed in a single temporary DuckDB relation (`gt_links`) with zero permanent files created.
- No ground-truth modification, no candidate generation, no blocking, no fuzzy matching, and no ML performed.

---
*End of Phase 1.7 Ground Truth Integrity & Cardinality Audit Report.*
"""
    return md


if __name__ == "__main__":
    main()
