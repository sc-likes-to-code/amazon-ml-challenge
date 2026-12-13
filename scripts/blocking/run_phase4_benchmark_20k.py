"""Checkpoint 3: Feature engineering benchmark on 20,000 S1 entities using CONFIG_B_BALANCED."""
import sys
import json
import time
import psutil
import os
from pathlib import Path
import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import FEATURE_RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.candidate_generation.registry import CONFIG_B_BALANCED
from src.candidate_generation.generator import MultiBlockCandidateGenerator
from src.features.feature_pipeline import PairwiseFeaturePipeline
from src.features.validation_split import create_entity_split_view
from src.features.feature_schema import get_feature_column_names


def run_benchmark_20k():
    print("=" * 85)
    print("PHASE 4 — CHECKPOINT 3: 20K-S1 FEATURE ENGINEERING BENCHMARK (CONFIG_B_BALANCED)")
    print("=" * 85)

    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)

    con = get_duckdb_connection(memory_limit="8GB", threads=6)
    register_views(con, sample_s1_limit=20000)

    # 1. Candidate Generation
    print("Step 1: Generating candidate pairs for 20,000 S1 entities...")
    t0 = time.time()
    generator = MultiBlockCandidateGenerator(con)
    gen_result, _ = generator.generate_candidates(CONFIG_B_BALANCED, sample_s1_size=20000)
    cand_gen_time = time.time() - t0
    print(f"Generated {gen_result.total_unique_candidates:,} candidate pairs in {cand_gen_time:.2f}s")
    print(f"Pairwise Ground Truth Recall: {gen_result.recall_overall:.2%}")

    # 2. Pairwise Feature Extraction
    print("\nStep 2: Vectorized Pairwise Feature Engineering...")
    t1 = time.time()
    pipeline = PairwiseFeaturePipeline(con)
    feat_result = pipeline.build_feature_table(
        candidate_table_name="final_candidates",
        s1_table_name="s1",
        s2_table_name="s2",
        s3_table_name="s3",
        gt_table_name="gt_pairs",
        output_table_name="feature_matrix_20k"
    )
    feat_gen_time = time.time() - t1
    print(f"Extracted {feat_result['num_features']} features for {feat_result['total_candidate_pairs']:,} pairs in {feat_gen_time:.2f}s")
    print(f"Throughput: {feat_result['throughput_pairs_per_sec']:,.1f} pairs/second")

    mem_after = process.memory_info().rss / (1024 * 1024)
    print(f"Memory RSS: {mem_after:.1f} MB (Delta: {mem_after - mem_before:.1f} MB)")

    # 3. Entity-Level Validation Split
    print("\nStep 3: Creating Entity-Level Train/Validation Partition (80/20)...")
    split_info = create_entity_split_view(con, val_fraction=0.20, seed=42, s1_table="s1", gt_table="gt_pairs")
    print(f"Train S1 Entities: {split_info['total_train_s1']:,} | Val S1 Entities: {split_info['total_val_s1']:,}")

    # Join split group into feature table
    con.execute("""
        CREATE OR REPLACE TEMP TABLE feature_matrix_with_split AS
        SELECT 
            f.*,
            s.split_group,
            s.cardinality_class
        FROM feature_matrix_20k f
        JOIN s1_entity_splits s ON f.s1_id = s.s1_id;
    """)

    split_counts = con.execute("""
        SELECT 
            split_group,
            count(*) AS candidate_count,
            sum(label) AS positive_count,
            count(*) - sum(label) AS negative_count,
            round(sum(label) * 100.0 / count(*), 2) AS positive_rate_pct
        FROM feature_matrix_with_split
        GROUP BY split_group;
    """).df()
    print("\nSplit Distribution:")
    print(split_counts.to_string(index=False))

    # 4. Feature Statistics & Distribution Separation
    print("\nStep 4: Computing Descriptive Statistics & Separation Metrics...")
    stats_df = pipeline.compute_feature_statistics("feature_matrix_20k")
    
    # Export CSV and JSON results
    out_dir = FEATURE_RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = out_dir / "feature_statistics_20k.csv"
    stats_df.to_csv(csv_path, index=False)
    print(f"Saved feature statistics to: {csv_path}")

    # Cardinality Breakdown
    card_df = con.execute("""
        SELECT 
            cardinality_class,
            count(DISTINCT s1_id) AS s1_count,
            count(*) AS total_candidates,
            sum(label) AS positive_matches,
            round(count(*) * 1.0 / count(DISTINCT s1_id), 1) AS mean_cands_per_s1,
            round(sum(label) * 100.0 / count(*), 2) AS positive_rate_pct
        FROM feature_matrix_with_split
        GROUP BY cardinality_class
        ORDER BY cardinality_class;
    """).df()
    print("\nCardinality Class Breakdown:")
    print(card_df.to_string(index=False))

    results_summary = {
        "sample_s1_size": 20000,
        "config_name": CONFIG_B_BALANCED.name,
        "total_candidate_pairs": feat_result['total_candidate_pairs'],
        "positive_pairs": feat_result['positive_pairs'],
        "negative_pairs": feat_result['negative_pairs'],
        "positive_rate_pct": feat_result['positive_rate_pct'],
        "num_features": feat_result['num_features'],
        "candidate_generation_time_s": round(cand_gen_time, 2),
        "feature_extraction_time_s": round(feat_gen_time, 2),
        "total_runtime_s": round(cand_gen_time + feat_gen_time, 2),
        "feature_throughput_pairs_per_sec": feat_result['throughput_pairs_per_sec'],
        "estimated_time_per_million_pairs_s": round(1000000.0 / feat_result['throughput_pairs_per_sec'], 2),
        "memory_rss_mb": round(mem_after, 1),
        "gt_pairwise_recall_pct": round(gen_result.recall_overall * 100.0, 2),
        "s1_at_least_one_coverage_pct": round(gen_result.s1_pct_any_match, 2),
        "s1_full_match_coverage_pct": round(gen_result.s1_pct_full_match, 2),
        "train_candidate_pairs": int(split_counts[split_counts['split_group'] == 'TRAIN']['candidate_count'].iloc[0]),
        "val_candidate_pairs": int(split_counts[split_counts['split_group'] == 'VAL']['candidate_count'].iloc[0]),
        "train_positives": int(split_counts[split_counts['split_group'] == 'TRAIN']['positive_count'].iloc[0]),
        "val_positives": int(split_counts[split_counts['split_group'] == 'VAL']['positive_count'].iloc[0])
    }

    json_path = out_dir / "feature_engineering_20k_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Saved benchmark summary to: {json_path}")

    # Top Features by Separation
    print("\n" + "=" * 85)
    print("TOP MOST SEPARATIVE FEATURES (Positive Mean vs Negative Mean):")
    print("=" * 85)
    stats_df['separation_ratio'] = (stats_df['pos_mean'] + 1e-5) / (stats_df['neg_mean'] + 1e-5)
    sorted_stats = stats_df.sort_values(by='separation_ratio', ascending=False)
    print(sorted_stats[['feature_name', 'mean_val', 'pos_mean', 'neg_mean', 'separation_ratio']].head(15).to_string(index=False))

    print("\n" + "=" * 85)
    print("CHECKPOINT 3 BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 85)
    return True


if __name__ == "__main__":
    success = run_benchmark_20k()
    if not success:
        sys.exit(1)
