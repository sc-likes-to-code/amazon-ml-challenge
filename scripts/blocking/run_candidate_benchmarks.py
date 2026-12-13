"""Benchmark preset candidate generation configurations across sample and full-scale datasets."""
import sys
import json
import argparse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.candidate_generation.registry import (
    CONFIG_A_CONSERVATIVE,
    CONFIG_B_BALANCED,
    CONFIG_C_HIGH_RECALL,
    PRESET_CONFIGURATIONS
)
from src.candidate_generation.generator import MultiBlockCandidateGenerator


def run_candidate_benchmarks(sample_size: int = 20000, suffix: str = "sample_20k"):
    print("=" * 85)
    print(f"RUNNING CANDIDATE GENERATION BENCHMARKS (Sample S1: {'FULL' if sample_size == 0 else f'{sample_size:,}'})")
    print("=" * 85)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    register_views(con, sample_s1_limit=sample_size if sample_size > 0 else None)
    
    generator = MultiBlockCandidateGenerator(con)
    
    configs = [
        CONFIG_A_CONSERVATIVE,
        CONFIG_B_BALANCED,
        CONFIG_C_HIGH_RECALL
    ]
    
    results = []
    
    for cfg in configs:
        print(f"\n--> Running Candidate Configuration: {cfg.name.upper()} ({cfg.description})...")
        res, _ = generator.generate_candidates(cfg, sample_s1_size=sample_size)
        results.append(res)
        
        print(f"    Done in {res.runtime_seconds}s | QC Passed: {res.qc_passed} (0 Cross-Country, 0 Dups)")
        print(f"    Overall Recall: {res.recall_overall:.2%} (S2: {res.recall_s2:.2%}, S3: {res.recall_s3:.2%})")
        print(f"    Candidates: {res.total_unique_candidates:,} (Raw: {res.raw_candidates_before_dedup:,}, Dedup: {res.deduplication_ratio_pct:.1f}%)")
        print(f"    Candidates/S1 -> Mean: {res.mean_candidates_per_s1:.2f}, Median: {res.median_candidates_per_s1:.0f}, P95: {res.p95_candidates_per_s1:.0f}, Max: {res.max_candidates_per_s1}")
        print(f"    S1 Coverage -> At Least One: {res.s1_pct_any_match:.2f}%, Full Match: {res.s1_pct_full_match:.2f}%")
        print(f"    Cardinality Cov -> S2_ONLY: {res.s2_only_full_cov_pct:.1f}%, S3_ONLY: {res.s3_only_full_cov_pct:.1f}%, BOTH: {res.both_full_cov_pct:.1f}%")
        print(f"    ZERO S1 entities -> {res.zero_s1_with_cands_pct:.1f}% have candidates (Mean: {res.zero_s1_mean_cands:.1f}, P95: {res.zero_s1_p95_cands:.0f})")

    summary_dicts = [r.to_dict() for r in results]
    df_summary = pd.DataFrame(summary_dicts)
    
    json_path = RESULTS_DIR / f"candidate_benchmarks_{suffix}.json"
    csv_path = RESULTS_DIR / f"candidate_benchmarks_{suffix}.csv"
    
    with open(json_path, "w") as f:
        json.dump(summary_dicts, f, indent=2)
    df_summary.to_csv(csv_path, index=False)
    
    print("\n" + "=" * 85)
    print("CANDIDATE GENERATION PRESET CONFIGURATION SUMMARY:")
    print("=" * 85)
    cols_to_show = [
        "config_name", "recall_overall", "recall_s2", "recall_s3",
        "total_unique_candidates", "mean_candidates_per_s1", "p95_candidates_per_s1",
        "s1_pct_any_match", "s1_pct_full_match", "reduction_ratio_overall", "runtime_seconds"
    ]
    print(df_summary[cols_to_show].to_markdown(index=False))
    return df_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=20000, help="S1 sample limit (0 for full)")
    parser.add_argument("--suffix", type=str, default="sample_20k", help="Output filename suffix")
    args = parser.parse_args()
    
    run_candidate_benchmarks(sample_size=args.sample_size, suffix=args.suffix)
