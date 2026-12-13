"""Deterministic S1-entity-level train/validation dataset splitting with cardinality preservation."""
import hashlib
from typing import Dict, Any, Tuple
import duckdb
import pandas as pd


def create_entity_split_view(
    con: duckdb.DuckDBPyConnection,
    val_fraction: float = 0.20,
    seed: int = 42,
    s1_table: str = "s1",
    gt_table: str = "gt_pairs"
) -> Dict[str, Any]:
    """
    Partition S1 entities into TRAIN (1-val_fraction) and VAL (val_fraction) groups
    using MD5 hashing of entity_id and random seed.
    All candidate pairs for a given S1 remain together in the same split.
    """
    # 1. Annotate S1 entities with ground truth cardinality classes
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE s1_cardinality_annotated AS
        WITH gt_summary AS (
            SELECT 
                source1_entity_id AS s1_id,
                count(CASE WHEN matched_source = 'S2' THEN 1 END) AS s2_match_cnt,
                count(CASE WHEN matched_source = 'S3' THEN 1 END) AS s3_match_cnt
            FROM {gt_table}
            GROUP BY source1_entity_id
        )
        SELECT 
            s.entity_id AS s1_id,
            s.country,
            COALESCE(gt.s2_match_cnt, 0) AS s2_matches,
            COALESCE(gt.s3_match_cnt, 0) AS s3_matches,
            CASE 
                WHEN COALESCE(gt.s2_match_cnt, 0) = 0 AND COALESCE(gt.s3_match_cnt, 0) = 0 THEN 'ZERO'
                WHEN COALESCE(gt.s2_match_cnt, 0) > 0 AND COALESCE(gt.s3_match_cnt, 0) = 0 THEN 'S2_ONLY'
                WHEN COALESCE(gt.s2_match_cnt, 0) = 0 AND COALESCE(gt.s3_match_cnt, 0) > 0 THEN 'S3_ONLY'
                ELSE 'BOTH'
            END AS cardinality_class,
            -- Deterministic hash-based split between 0.0 and 1.0
            (abs(hash(s.entity_id || '_{seed}')) % 1000000) / 1000000.0 AS split_hash
        FROM {s1_table} s
        LEFT JOIN gt_summary gt ON s.entity_id = gt.s1_id;
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE s1_entity_splits AS
        SELECT 
            s1_id,
            country,
            cardinality_class,
            CASE WHEN split_hash < {val_fraction} THEN 'VAL' ELSE 'TRAIN' END AS split_group
        FROM s1_cardinality_annotated;
    """)

    summary_df = con.execute("""
        SELECT 
            split_group,
            cardinality_class,
            count(*) AS entity_count,
            round(count(*) * 100.0 / sum(count(*)) OVER (PARTITION BY split_group), 2) AS pct_within_split
        FROM s1_entity_splits
        GROUP BY split_group, cardinality_class
        ORDER BY split_group, cardinality_class;
    """).df()

    total_train = con.execute("SELECT count(*) FROM s1_entity_splits WHERE split_group = 'TRAIN'").fetchone()[0]
    total_val = con.execute("SELECT count(*) FROM s1_entity_splits WHERE split_group = 'VAL'").fetchone()[0]

    return {
        "val_fraction": val_fraction,
        "seed": seed,
        "total_train_s1": total_train,
        "total_val_s1": total_val,
        "summary_df": summary_df
    }
