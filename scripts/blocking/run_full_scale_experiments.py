"""Full-scale benchmark over all 2,206,821 S1 records."""
import sys
import time
import json
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.blocking.key_generators import BlockingStrategy, BLOCKING_STRATEGIES
from src.blocking.indexer import BlockingEngine


def run_full_scale():
    print("=" * 80)
    print("RUNNING FULL-SCALE BENCHMARK ACROSS ALL 2,206,821 S1 RECORDS")
    print("=" * 80)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    register_views(con, sample_s1_limit=None)  # Full dataset
    
    s1_cnt = con.execute("SELECT count(*) FROM s1").fetchone()[0]
    s2_cnt = con.execute("SELECT count(*) FROM s2").fetchone()[0]
    s3_cnt = con.execute("SELECT count(*) FROM s3").fetchone()[0]
    gt_cnt = con.execute("SELECT count(*) FROM gt_pairs").fetchone()[0]
    
    print(f"Full Dataset -> S1: {s1_cnt:,}, S2: {s2_cnt:,}, S3: {s3_cnt:,}, Ground Truth: {gt_cnt:,}")
    print("-" * 80)
    
    engine = BlockingEngine(con)
    
    # Selective high-precision and hybrid strategies for full-scale measurement
    full_strats = [
        "block_b_exact_name_norm",
        "block_c_compact_name",
        "block_e2_addr_prefix_15",
        "block_f1_name_pref4_addr_pref6",
        "block_f2_name_pref6_addr_digits"
    ]
    
    results = []
    for strat_name in full_strats:
        strategy = next(s for s in BLOCKING_STRATEGIES if s.name == strat_name)
        print(f"--> [FULL-SCALE] Evaluating {strategy.name}...")
        res = engine.evaluate_strategy(strategy, sample_s1_size=0)
        results.append(res)
        print(f"    Done in {res.runtime_seconds}s | Recall Overall: {res.recall_overall:.4f} (S2: {res.recall_s2:.4f}, S3: {res.recall_s3:.4f}) | Total Cands: {res.total_candidates_combined:,} | Mean Cands/S1: {res.mean_candidates_per_s1:.2f} | Reduction: {res.reduction_ratio_overall:.6%}")
        
    summary_data = [r.to_dict() for r in results]
    df_summary = pd.DataFrame(summary_data)
    
    json_path = RESULTS_DIR / "blocking_results_full_scale.json"
    csv_path = RESULTS_DIR / "blocking_results_full_scale.csv"
    
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    df_summary.to_csv(csv_path, index=False)
    
    print("=" * 80)
    cols_to_show = [
        "strategy_name", "key_category", "recall_overall", "recall_s2", "recall_s3",
        "total_candidates_combined", "mean_candidates_per_s1", "p95_candidates_per_s1",
        "s1_pct_full_match_captured", "reduction_ratio_overall", "runtime_seconds"
    ]
    print(df_summary[cols_to_show].to_markdown(index=False))
    return df_summary


if __name__ == "__main__":
    run_full_scale()
