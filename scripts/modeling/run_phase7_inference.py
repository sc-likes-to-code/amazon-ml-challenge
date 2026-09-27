"""Phase 7: Full-Scale Inference Pipeline, Submission Generation, and Official Validation.

Usage:
    python experiments/run_phase7_inference.py [--smoke-test] [--chunk-size 50000]
"""
from typing import Any, Dict, List, Tuple, Optional
import sys
import time
import pickle
import argparse
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    TEST_S1_PATH,
    TEST_S2_PATH,
    TEST_S3_PATH,
    TEST_DIR,
    OUTPUT_DIR,
    MATCHING_RESULTS_PATH,
    CANDIDATE_PAIRS_PATH,
    VALIDATOR_PATH,
    PHASE6_MODEL_PATH,
    BASELINE_MODEL_PATH,
    TH_S2,
    TH_S3,
)
from src.features.feature_pipeline import PairwiseFeaturePipeline
from src.features.feature_schema import get_feature_column_names


def parse_args():
    parser = argparse.ArgumentParser(description="Run Phase 7 Inference and Submission Generation")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast smoke test on first 5,000 S1 entities")
    parser.add_argument("--chunk-size", type=int, default=50000, help="Number of S1 entities per inference chunk")
    return parser.parse_args()


def load_matching_model():
    model_path = PHASE6_MODEL_PATH if PHASE6_MODEL_PATH.exists() else BASELINE_MODEL_PATH
    if not model_path.exists():
        raise FileNotFoundError(f"No trained matching model found at {model_path}")
    print(f"Loading champion matching model from: {model_path}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(f"Loaded model architecture: {type(model).__name__}")
    return model


def prepare_target_tables(con: duckdb.DuckDBPyConnection):
    """Load S2 and S3 test datasets into DuckDB and build normalized blocking tables."""
    print("Loading test_source2.tsv and test_source3.tsv into DuckDB...")
    start_time = time.time()
    
    con.execute(f"CREATE OR REPLACE TABLE s2_raw AS SELECT * FROM read_csv('{TEST_S2_PATH}', sep='\\t', header=True, auto_detect=True)")
    con.execute(f"CREATE OR REPLACE TABLE s3_raw AS SELECT * FROM read_csv('{TEST_S3_PATH}', sep='\\t', header=True, auto_detect=True)")

    s2_count = con.execute("SELECT count(*) FROM s2_raw").fetchone()[0]
    s3_count = con.execute("SELECT count(*) FROM s3_raw").fetchone()[0]
    print(f"Loaded S2 ({s2_count:,} rows) and S3 ({s3_count:,} rows) in {time.time() - start_time:.2f}s.")

    print("Pre-computing text normalization and blocking keys for target entities...")
    start_time = time.time()

    con.execute("""
        CREATE OR REPLACE TABLE s2_prepared AS
        SELECT 
            entity_id,
            business_name,
            lower(COALESCE(business_name, '')) AS business_name_norm,
            lower(regexp_replace(COALESCE(business_name, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_name_compact,
            business_address,
            lower(COALESCE(business_address, '')) AS business_address_norm,
            lower(regexp_replace(COALESCE(business_address, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_address_compact,
            country
        FROM s2_raw;

        CREATE OR REPLACE TABLE s3_prepared AS
        SELECT 
            entity_id,
            business_name,
            lower(COALESCE(business_name, '')) AS business_name_norm,
            lower(regexp_replace(COALESCE(business_name, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_name_compact,
            business_address,
            lower(COALESCE(business_address, '')) AS business_address_norm,
            lower(regexp_replace(COALESCE(business_address, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_address_compact,
            country
        FROM s3_raw;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE target_prepared AS
        WITH raw_target AS (
            SELECT 
                entity_id,
                'S2' AS source,
                business_name,
                business_name_norm,
                business_name_compact,
                business_address,
                business_address_norm,
                business_address_compact,
                country
            FROM s2_prepared
            UNION ALL
            SELECT 
                entity_id,
                'S3' AS source,
                business_name,
                business_name_norm,
                business_name_compact,
                business_address,
                business_address_norm,
                business_address_compact,
                country
            FROM s3_prepared
        )
        SELECT 
            *,
            CASE WHEN business_name_compact IS NOT NULL AND business_name_compact != '' THEN business_name_compact END AS key_compact_name,
            CASE WHEN length(business_name_compact) >= 6 THEN substr(business_name_compact, 1, 6) END AS key_name_p6,
            CASE WHEN length(COALESCE(business_address_compact, '')) >= 10 THEN substr(business_address_compact, 1, 10) END AS key_addr_p10,
            CASE WHEN length(business_name_compact) >= 4 AND length(COALESCE(business_address_compact, '')) >= 6 
                 THEN substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6) END AS key_hybrid_name4_addr6,
            CASE WHEN length(business_name_compact) >= 6 AND length(regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 THEN substr(business_name_compact, 1, 6) || '_' || regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g') END AS key_hybrid_name6_digits
        FROM raw_target;
    """)

    # Pre-compute block size caps (<= 500 entities)
    con.execute("""
        CREATE OR REPLACE TABLE valid_name_p6_blocks AS
        SELECT key_name_p6 FROM target_prepared 
        WHERE key_name_p6 IS NOT NULL 
        GROUP BY key_name_p6 HAVING count(*) <= 500;

        CREATE OR REPLACE TABLE valid_addr_p10_blocks AS
        SELECT key_addr_p10 FROM target_prepared 
        WHERE key_addr_p10 IS NOT NULL 
        GROUP BY key_addr_p10 HAVING count(*) <= 500;
    """)

    print(f"Target preparation complete in {time.time() - start_time:.2f}s.")


def process_chunk(
    con: duckdb.DuckDBPyConnection,
    df_s1_chunk: pd.DataFrame,
    feat_pipeline: PairwiseFeaturePipeline,
    model: Any,
    feature_cols: List[str]
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], int, int]:
    """Process a single S1 chunk: blocking, feature extraction, model scoring, thresholding."""
    s1_ids = df_s1_chunk["entity_id"].tolist()
    
    # 1. Register S1 chunk into DuckDB and compute normalized columns
    con.register("s1_chunk_raw", df_s1_chunk)
    
    con.execute("""
        CREATE OR REPLACE TEMP TABLE s1_prepared AS
        WITH raw_s1 AS (
            SELECT 
                entity_id,
                business_name,
                lower(COALESCE(business_name, '')) AS business_name_norm,
                lower(regexp_replace(COALESCE(business_name, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_name_compact,
                business_address,
                lower(COALESCE(business_address, '')) AS business_address_norm,
                lower(regexp_replace(COALESCE(business_address, ''), '[^a-zA-Z0-9]', '', 'g')) AS business_address_compact,
                country
            FROM s1_chunk_raw
        )
        SELECT 
            *,
            CASE WHEN business_name_compact IS NOT NULL AND business_name_compact != '' THEN business_name_compact END AS key_compact_name,
            CASE WHEN length(business_name_compact) >= 6 THEN substr(business_name_compact, 1, 6) END AS key_name_p6,
            CASE WHEN length(COALESCE(business_address_compact, '')) >= 10 THEN substr(business_address_compact, 1, 10) END AS key_addr_p10,
            CASE WHEN length(business_name_compact) >= 4 AND length(COALESCE(business_address_compact, '')) >= 6 
                 THEN substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6) END AS key_hybrid_name4_addr6,
            CASE WHEN length(business_name_compact) >= 6 AND length(regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 THEN substr(business_name_compact, 1, 6) || '_' || regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g') END AS key_hybrid_name6_digits
        FROM raw_s1;
    """)

    # 2. Multi-blocking candidate generation
    con.execute("""
        CREATE OR REPLACE TEMP TABLE raw_candidate_rules AS
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_compact_name' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_compact_name = t.key_compact_name
        WHERE s1.key_compact_name IS NOT NULL
        
        UNION ALL
        
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_name_prefix_6' AS rule_name
        FROM s1_prepared s1 
        JOIN target_prepared t ON s1.key_name_p6 = t.key_name_p6
        JOIN valid_name_p6_blocks vb ON t.key_name_p6 = vb.key_name_p6
        WHERE s1.key_name_p6 IS NOT NULL
        
        UNION ALL
        
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_addr_prefix_10' AS rule_name
        FROM s1_prepared s1 
        JOIN target_prepared t ON s1.key_addr_p10 = t.key_addr_p10
        JOIN valid_addr_p10_blocks vb ON t.key_addr_p10 = vb.key_addr_p10
        WHERE s1.key_addr_p10 IS NOT NULL
        
        UNION ALL
        
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_hybrid_name4_addr6' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_hybrid_name4_addr6 = t.key_hybrid_name4_addr6
        WHERE s1.key_hybrid_name4_addr6 IS NOT NULL
        
        UNION ALL
        
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_hybrid_name6_digits' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_hybrid_name6_digits = t.key_hybrid_name6_digits
        WHERE s1.key_hybrid_name6_digits IS NOT NULL;

        CREATE OR REPLACE TEMP TABLE final_candidates AS
        SELECT 
            s1_id,
            candidate_id,
            candidate_source,
            count(DISTINCT rule_name) AS rule_count,
            string_agg(rule_name, ',') AS matched_rules
        FROM raw_candidate_rules
        GROUP BY s1_id, candidate_id, candidate_source;
    """)

    num_candidates = con.execute("SELECT count(*) FROM final_candidates").fetchone()[0]

    cands_by_s1: Dict[str, List[str]] = {s1_id: [] for s1_id in s1_ids}
    matches_by_s1: Dict[str, List[str]] = {s1_id: [] for s1_id in s1_ids}
    num_matches = 0

    if num_candidates > 0:
        # 3. Extract pairwise features
        feat_pipeline.build_feature_table(
            candidate_table_name="final_candidates",
            s1_table_name="s1_prepared",
            s2_table_name="s2_prepared",
            s3_table_name="s3_prepared",
            gt_table_name=None,
            output_table_name="feature_matrix"
        )

        # 4. Extract feature matrix for model scoring
        query_cols = ["s1_id", "candidate_id", "candidate_source"] + feature_cols
        df_feats = con.execute(f"SELECT {', '.join(query_cols)} FROM feature_matrix").df()

        X = df_feats[feature_cols].to_numpy(dtype=np.float32)
        probs = model.predict_proba(X)[:, 1]
        df_feats["prob"] = probs

        # 5. Apply source-specific decision thresholds
        df_feats["is_match"] = (
            ((df_feats["candidate_source"] == "S2") & (df_feats["prob"] >= TH_S2)) |
            ((df_feats["candidate_source"] == "S3") & (df_feats["prob"] >= TH_S3))
        )

        num_matches = int(df_feats["is_match"].sum())

        # Group candidates and matches per S1 entity
        for s1_id, group in df_feats.groupby("s1_id"):
            cands_by_s1[s1_id] = group["candidate_id"].tolist()
            matched_group = group[group["is_match"]]
            if not matched_group.empty:
                matches_by_s1[s1_id] = matched_group["candidate_id"].tolist()

    con.unregister("s1_chunk_raw")
    return cands_by_s1, matches_by_s1, num_candidates, num_matches


def main():
    args = parse_args()
    smoke_test = args.smoke_test
    chunk_size = 5000 if smoke_test else args.chunk_size

    print("=" * 80)
    print(f"PHASE 7: INFERENCE PIPELINE & SUBMISSION GENERATION (Smoke Test: {smoke_test})")
    print(f"Thresholds: S2 = {TH_S2}, S3 = {TH_S3} | Chunk Size: {chunk_size:,}")
    print("=" * 80)

    start_total_time = time.time()

    # 1. Load trained matching model
    model = load_matching_model()
    feature_cols = get_feature_column_names()

    # 2. Connect DuckDB and prepare target datasets
    con = duckdb.connect()
    prepare_target_tables(con)
    feat_pipeline = PairwiseFeaturePipeline(con)

    # 3. Prepare output paths and streaming handles
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 4. Read S1 Entities in Chunks
    print(f"Streaming S1 entities from {TEST_S1_PATH}...")
    chunk_reader = pd.read_csv(TEST_S1_PATH, sep="\t", chunksize=chunk_size)

    total_s1_processed = 0
    total_candidates_gen = 0
    total_matches_gen = 0

    with open(MATCHING_RESULTS_PATH, "w", encoding="utf-8") as f_match, \
         open(CANDIDATE_PAIRS_PATH, "w", encoding="utf-8") as f_cand:
        
        # Write headers
        f_match.write("source1_entity_id\tmatched_entity_ids\n")
        f_cand.write("source1_entity_id\tcandidate_entity_ids\n")

        for chunk_idx, df_s1_chunk in enumerate(chunk_reader, start=1):
            chunk_start = time.time()
            chunk_s1_count = len(df_s1_chunk)

            cands_map, matches_map, chunk_cands, chunk_matches = process_chunk(
                con, df_s1_chunk, feat_pipeline, model, feature_cols
            )

            # Write chunk rows to disk
            for s1_id in df_s1_chunk["entity_id"]:
                c_str = ",".join(cands_map.get(s1_id, []))
                m_str = ",".join(matches_map.get(s1_id, []))
                f_cand.write(f"{s1_id}\t{c_str}\n")
                f_match.write(f"{s1_id}\t{m_str}\n")

            total_s1_processed += chunk_s1_count
            total_candidates_gen += chunk_cands
            total_matches_gen += chunk_matches

            chunk_elapsed = time.time() - chunk_start
            cand_ratio = chunk_cands / chunk_s1_count if chunk_s1_count > 0 else 0
            match_ratio = chunk_matches / chunk_s1_count if chunk_s1_count > 0 else 0

            print(
                f"Chunk {chunk_idx:3d} | S1 Processed: {total_s1_processed:9,d} | "
                f"Candidates: {chunk_cands:7,d} ({cand_ratio:.2f}/S1) | "
                f"Matches: {chunk_matches:6,d} ({match_ratio:.3f}/S1) | "
                f"Time: {chunk_elapsed:.2f}s"
            )

            if smoke_test:
                print("Smoke test complete (stopping after 1 chunk).")
                break

    total_elapsed = time.time() - start_total_time
    print("=" * 80)
    print("INFERENCE SUMMARY:")
    print(f"Total S1 Entities Processed : {total_s1_processed:,}")
    print(f"Total Candidate Pairs       : {total_candidates_gen:,} ({total_candidates_gen / total_s1_processed:.2f} per S1)")
    print(f"Total Matches Found         : {total_matches_gen:,} ({total_matches_gen / total_s1_processed:.3f} per S1)")
    print(f"Total Elapsed Time          : {total_elapsed:.2f}s ({total_s1_processed / total_elapsed:.1f} S1/sec)")
    print(f"Matching Results File       : {MATCHING_RESULTS_PATH}")
    print(f"Candidate Pairs File        : {CANDIDATE_PAIRS_PATH}")
    print("=" * 80)

    # 5. Run Official Submission Validator
    print("\nRunning Official Submission Validator...")
    val_dir = TEST_DIR
    if smoke_test:
        # Create temp dir with trimmed test_source1.tsv for smoke test validation
        temp_smoke_dir = OUTPUT_DIR / "smoke_test_dataset"
        temp_smoke_dir.mkdir(parents=True, exist_ok=True)
        smoke_s1 = pd.read_csv(TEST_S1_PATH, sep="\t", nrows=total_s1_processed)
        smoke_s1.to_csv(temp_smoke_dir / "test_source1.tsv", sep="\t", index=False)
        val_dir = temp_smoke_dir

    val_cmd = [
        sys.executable,
        str(VALIDATOR_PATH),
        "--matching", str(MATCHING_RESULTS_PATH),
        "--candidate", str(CANDIDATE_PAIRS_PATH),
        "--test-dir", str(val_dir)
    ]

    val_result = subprocess.run(val_cmd, capture_output=True, text=True)
    print(val_result.stdout)
    if val_result.stderr:
        print(val_result.stderr)

    if val_result.returncode == 0:
        print("VALIDATION SUCCESSFUL: Submission files meet all official requirements.")
    else:
        print("VALIDATION FAILED: Please fix reported errors before submitting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
