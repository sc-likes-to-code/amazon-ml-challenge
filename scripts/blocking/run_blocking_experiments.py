"""Master blocking experiment runner."""
import argparse
import json
import sys
import time
from pathlib import Path
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.blocking.key_generators import BLOCKING_STRATEGIES, BlockingStrategy
from src.blocking.indexer import BlockingEngine
from src.evaluation.analyzer import BlockSkewAnalyzer


def run_experiments(
    sample_s1_size: int = 50000,
    run_capping: bool = True,
    output_suffix: str = "sample"
):
    print("=" * 80)
    print(f"RUNNING BLOCKING EXPERIMENTS (Sample S1 size: {'FULL' if sample_s1_size == 0 else sample_s1_size:,})")
    print("=" * 80)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    
    print("Registering Parquet views into DuckDB...")
    register_views(con, sample_s1_limit=sample_s1_size if sample_s1_size > 0 else None)
    
    s1_cnt = con.execute("SELECT count(*) FROM s1").fetchone()[0]
    s2_cnt = con.execute("SELECT count(*) FROM s2").fetchone()[0]
    s3_cnt = con.execute("SELECT count(*) FROM s3").fetchone()[0]
    gt_cnt = con.execute("SELECT count(*) FROM gt_pairs").fetchone()[0]
    
    print(f"Loaded records -> S1: {s1_cnt:,}, S2: {s2_cnt:,}, S3: {s3_cnt:,}, Ground Truth pairs: {gt_cnt:,}")
    print("-" * 80)

    engine = BlockingEngine(con)
    analyzer = BlockSkewAnalyzer(con)
    
    results = []
    
    for strategy in BLOCKING_STRATEGIES:
        # Skip purely country blocking on full data because full country cartesian is 22 trillion comparisons
        if strategy.name == "block_a_country" and (sample_s1_size == 0 or sample_s1_size > 1000):
            print(f"Skipping direct materialization of {strategy.name} (Search space = 22 Trillion pairs, Recall = 1.0 based on 100% same-country GT proof)")
            continue
            
        print(f"--> Evaluating strategy: {strategy.name} ({strategy.description})...")
        try:
            res = engine.evaluate_strategy(strategy, sample_s1_size=sample_s1_size)
            results.append(res)
            print(f"    Done in {res.runtime_seconds}s | Recall Overall: {res.recall_overall:.4f} (S2: {res.recall_s2:.4f}, S3: {res.recall_s3:.4f}) | Total Cands: {res.total_candidates_combined:,} | Mean Cands/S1: {res.mean_candidates_per_s1:.2f} | Reduction: {res.reduction_ratio_overall:.6%}")
        except Exception as e:
            print(f"    ERROR evaluating {strategy.name}: {e}")

    # Build Summary DataFrame
    summary_data = [r.to_dict() for r in results]
    df_summary = pd.DataFrame(summary_data)
    
    # Save results
    json_path = RESULTS_DIR / f"blocking_results_{output_suffix}.json"
    csv_path = RESULTS_DIR / f"blocking_results_{output_suffix}.csv"
    
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    df_summary.to_csv(csv_path, index=False)
    
    print("=" * 80)
    print(f"Summary saved to {json_path} and {csv_path}")
    
    # Print formatted markdown table
    cols_to_show = [
        "strategy_name", "key_category", "recall_overall", "recall_s2", "recall_s3",
        "total_candidates_combined", "mean_candidates_per_s1", "p95_candidates_per_s1",
        "s1_pct_full_match_captured", "reduction_ratio_overall", "runtime_seconds"
    ]
    if not df_summary.empty:
        print("\n" + df_summary[cols_to_show].to_markdown(index=False))

    # Capping evaluation for select high-recall strategies
    if run_capping:
        print("\n" + "=" * 80)
        print("RUNNING BLOCK CAPPING & SKEW ANALYSIS FOR TOP STRATEGIES")
        print("=" * 80)
        
        cap_results = []
        for strat_name in ["block_c_compact_name", "block_d1_name_prefix_4", "block_d4_name_first_token"]:
            strat = next((s for s in BLOCKING_STRATEGIES if s.name == strat_name), None)
            if strat:
                print(f"Analyzing block distribution for {strat.name}...")
                df_top_blocks = analyzer.analyze_block_distribution(strat, source_name="s2", top_k=10)
                print("Top 10 largest blocks in S2:")
                print(df_top_blocks.to_string(index=False))
                
                print(f"Evaluating capping curve for {strat.name}...")
                df_cap = analyzer.evaluate_capping_curve(strat, caps=[20, 50, 100, 250, 500, 1000])
                cap_results.append(df_cap)
                print(df_cap.to_markdown(index=False))
                print("-" * 60)
                
        if cap_results:
            df_all_caps = pd.concat(cap_results, ignore_index=True)
            df_all_caps.to_csv(RESULTS_DIR / f"capping_results_{output_suffix}.csv", index=False)

    return df_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Blocking Experiments")
    parser.add_argument("--sample-size", type=int, default=50000, help="Number of S1 records to sample (0 for full)")
    parser.add_argument("--no-capping", action="store_true", help="Disable block capping evaluation")
    parser.add_argument("--suffix", type=str, default="sample_50k", help="Output filename suffix")
    
    args = parser.parse_args()
    run_experiments(
        sample_s1_size=args.sample_size,
        run_capping=not args.no_capping,
        output_suffix=args.suffix
    )
