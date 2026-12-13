"""Evaluate Multi-Block Union and Complementarity for Phase 3 Candidate Generation."""
import argparse
import json
import sys
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views


def evaluate_union(sample_size: int = 20000):
    print("=" * 80)
    print(f"EVALUATING MULTI-BLOCK UNION COMPLEMENTARITY (Sample S1: {sample_size:,})")
    print("=" * 80)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    register_views(con, sample_s1_limit=sample_size if sample_size > 0 else None)
    
    total_gt = con.execute("""
        SELECT count(*) FROM gt_pairs gt
        JOIN s1 ON gt.source1_entity_id = s1.entity_id
    """).fetchone()[0]
    
    print(f"Baseline Ground Truth links in sample: {total_gt:,}")
    
    # 1. Block C: Compact Name
    print("Generating Block C (Compact Name)...")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE union_cands AS
        SELECT s1.entity_id AS s1_id, s2.entity_id AS target_id, 'S2' AS target_source, 'block_c' AS rule
        FROM s1
        JOIN s2 ON s1.country = s2.country AND s1.business_name_compact = s2.business_name_compact
        WHERE s1.business_name_compact != ''
        UNION ALL
        SELECT s1.entity_id AS s1_id, s3.entity_id AS target_id, 'S3' AS target_source, 'block_c' AS rule
        FROM s1
        JOIN s3 ON s1.country = s3.country AND s1.business_name_compact = s3.business_name_compact
        WHERE s1.business_name_compact != '';
    """)

    # 2. Block D2: Name Prefix 6 (Capped at 250 to avoid skew)
    print("Adding Block D2 (Name Prefix 6, Cap=250)...")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE s2_d2_valid AS
        SELECT country || '_' || substr(business_name_compact, 1, 6) AS k
        FROM s2 WHERE length(business_name_compact) >= 6
        GROUP BY 1 HAVING count(*) <= 250;
        
        CREATE OR REPLACE TEMP TABLE s3_d2_valid AS
        SELECT country || '_' || substr(business_name_compact, 1, 6) AS k
        FROM s3 WHERE length(business_name_compact) >= 6
        GROUP BY 1 HAVING count(*) <= 250;

        INSERT INTO union_cands
        SELECT s1.entity_id, s2.entity_id, 'S2', 'block_d2'
        FROM s1
        JOIN s2 ON s1.country = s2.country AND substr(s1.business_name_compact, 1, 6) = substr(s2.business_name_compact, 1, 6)
        JOIN s2_d2_valid v ON s2.country || '_' || substr(s2.business_name_compact, 1, 6) = v.k
        WHERE length(s1.business_name_compact) >= 6
        UNION ALL
        SELECT s1.entity_id, s3.entity_id, 'S3', 'block_d2'
        FROM s1
        JOIN s3 ON s1.country = s3.country AND substr(s1.business_name_compact, 1, 6) = substr(s3.business_name_compact, 1, 6)
        JOIN s3_d2_valid v ON s3.country || '_' || substr(s3.business_name_compact, 1, 6) = v.k
        WHERE length(s1.business_name_compact) >= 6;
    """)

    # 3. Block E1: Address Compact Prefix 10 (Capped at 100)
    print("Adding Block E1 (Address Prefix 10, Cap=100)...")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE s2_e1_valid AS
        SELECT country || '_' || substr(business_address_compact, 1, 10) AS k
        FROM s2 WHERE length(business_address_compact) >= 10
        GROUP BY 1 HAVING count(*) <= 100;
        
        CREATE OR REPLACE TEMP TABLE s3_e1_valid AS
        SELECT country || '_' || substr(business_address_compact, 1, 10) AS k
        FROM s3 WHERE length(business_address_compact) >= 10
        GROUP BY 1 HAVING count(*) <= 100;

        INSERT INTO union_cands
        SELECT s1.entity_id, s2.entity_id, 'S2', 'block_e1'
        FROM s1
        JOIN s2 ON s1.country = s2.country AND substr(s1.business_address_compact, 1, 10) = substr(s2.business_address_compact, 1, 10)
        JOIN s2_e1_valid v ON s2.country || '_' || substr(s2.business_address_compact, 1, 10) = v.k
        WHERE length(s1.business_address_compact) >= 10
        UNION ALL
        SELECT s1.entity_id, s3.entity_id, 'S3', 'block_e1'
        FROM s1
        JOIN s3 ON s1.country = s3.country AND substr(s1.business_address_compact, 1, 10) = substr(s3.business_address_compact, 1, 10)
        JOIN s3_e1_valid v ON s3.country || '_' || substr(s3.business_address_compact, 1, 10) = v.k
        WHERE length(s1.business_address_compact) >= 10;
    """)

    # 4. Block F1: Hybrid Name Pref 4 + Address Pref 6 (Uncapped)
    print("Adding Block F1 (Hybrid Name Pref 4 + Addr Pref 6)...")
    con.execute("""
        INSERT INTO union_cands
        SELECT s1.entity_id, s2.entity_id, 'S2', 'block_f1'
        FROM s1
        JOIN s2 ON s1.country = s2.country 
               AND substr(s1.business_name_compact, 1, 4) = substr(s2.business_name_compact, 1, 4)
               AND substr(s1.business_address_compact, 1, 6) = substr(s2.business_address_compact, 1, 6)
        WHERE length(s1.business_name_compact) >= 4 AND length(s1.business_address_compact) >= 6
        UNION ALL
        SELECT s1.entity_id, s3.entity_id, 'S3', 'block_f1'
        FROM s1
        JOIN s3 ON s1.country = s3.country 
               AND substr(s1.business_name_compact, 1, 4) = substr(s3.business_name_compact, 1, 4)
               AND substr(s1.business_address_compact, 1, 6) = substr(s3.business_address_compact, 1, 6)
        WHERE length(s1.business_name_compact) >= 4 AND length(s1.business_address_compact) >= 6;
    """)

    # Distinct Candidate Pairs in Union
    con.execute("""
        CREATE OR REPLACE TEMP TABLE distinct_union_cands AS
        SELECT s1_id, target_id, target_source, count(DISTINCT rule) AS num_matching_rules
        FROM union_cands
        GROUP BY s1_id, target_id, target_source;
    """)
    
    total_union_cands = con.execute("SELECT count(*) FROM distinct_union_cands").fetchone()[0]
    
    # Evaluate Union Recall
    captured_gt_union = con.execute("""
        SELECT count(*) 
        FROM distinct_union_cands c
        JOIN gt_pairs gt ON c.s1_id = gt.source1_entity_id AND c.target_id = gt.matched_entity_id;
    """).fetchone()[0]
    
    union_recall = captured_gt_union / total_gt if total_gt > 0 else 0.0
    
    # Candidate Statistics per S1
    cand_dist_df = con.execute("""
        SELECT s1.entity_id, COALESCE(cnt, 0) AS cand_count
        FROM s1
        LEFT JOIN (
            SELECT s1_id, count(*) AS cnt FROM distinct_union_cands GROUP BY s1_id
        ) c ON s1.entity_id = c.s1_id;
    """).df()
    
    mean_cands = float(cand_dist_df['cand_count'].mean())
    median_cands = float(cand_dist_df['cand_count'].median())
    p90_cands = float(cand_dist_df['cand_count'].quantile(0.90))
    p95_cands = float(cand_dist_df['cand_count'].quantile(0.95))
    p99_cands = float(cand_dist_df['cand_count'].quantile(0.99))
    max_cands = int(cand_dist_df['cand_count'].max())

    # Full GT capture per S1
    per_s1_union = con.execute("""
        WITH s1_gt AS (
            SELECT s1.entity_id AS s1_id, count(gt.matched_entity_id) AS gt_count
            FROM s1
            LEFT JOIN gt_pairs gt ON s1.entity_id = gt.source1_entity_id
            GROUP BY s1.entity_id
        ),
        s1_cap AS (
            SELECT s1.entity_id AS s1_id, count(DISTINCT gt.matched_entity_id) AS cap_count
            FROM s1
            JOIN gt_pairs gt ON s1.entity_id = gt.source1_entity_id
            JOIN distinct_union_cands c ON s1.entity_id = c.s1_id AND gt.matched_entity_id = c.target_id
            GROUP BY s1.entity_id
        )
        SELECT 
            g.s1_id,
            g.gt_count,
            COALESCE(c.cap_count, 0) AS cap_count
        FROM s1_gt g
        LEFT JOIN s1_cap c ON g.s1_id = c.s1_id
        WHERE g.gt_count > 0;
    """).df()
    
    full_captured_s1 = (per_s1_union['gt_count'] == per_s1_union['cap_count']).sum()
    any_captured_s1 = (per_s1_union['cap_count'] > 0).sum()
    pct_full_s1 = (full_captured_s1 / len(per_s1_union)) * 100.0
    pct_any_s1 = (any_captured_s1 / len(per_s1_union)) * 100.0

    print("=" * 80)
    print("MULTI-BLOCK UNION RESULTS:")
    print(f"Total Unique Candidates: {total_union_cands:,}")
    print(f"Total GT Links Captured: {captured_gt_union:,} / {total_gt:,}")
    print(f"Combined Union Recall: {union_recall:.4%}")
    print(f"Candidates per S1 -> Mean: {mean_cands:.2f}, Median: {median_cands:.0f}, P90: {p90_cands:.0f}, P95: {p95_cands:.0f}, P99: {p99_cands:.0f}, Max: {max_cands}")
    print(f"S1 with ANY match captured: {pct_any_s1:.2f}%")
    print(f"S1 with ALL matches captured: {pct_full_s1:.2f}%")
    print("=" * 80)

    union_summary = {
        "sample_size": sample_size,
        "total_union_candidates": total_union_cands,
        "captured_gt": captured_gt_union,
        "total_gt": total_gt,
        "union_recall": union_recall,
        "mean_candidates_per_s1": mean_cands,
        "median_candidates_per_s1": median_cands,
        "p95_candidates_per_s1": p95_cands,
        "p99_candidates_per_s1": p99_cands,
        "max_candidates_per_s1": max_cands,
        "pct_any_s1_covered": pct_any_s1,
        "pct_full_s1_covered": pct_full_s1
    }
    
    with open(RESULTS_DIR / "union_experiment_results.json", "w") as f:
        json.dump(union_summary, f, indent=2)
        
    return union_summary


if __name__ == "__main__":
    evaluate_union(sample_size=20000)
