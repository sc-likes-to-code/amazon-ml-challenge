"""Incremental multi-block union experiment: measuring marginal gain and efficiency."""
import sys
import json
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.candidate_generation.registry import (
    RULE_COMPACT_NAME,
    RULE_HYBRID_NAME6_DIGITS,
    RULE_HYBRID_NAME4_ADDR6,
    RULE_ADDR_PREFIX_15,
    RULE_ADDR_PREFIX_10_CAP100,
    RULE_NAME_PREFIX_6_CAP250,
    RULE_ADDR_DIGITS_CAP250,
    CandidateConfig
)
from src.candidate_generation.generator import MultiBlockCandidateGenerator


def run_incremental_experiment(sample_size: int = 20000):
    print("=" * 85)
    print(f"RUNNING INCREMENTAL MULTI-BLOCK UNION EXPERIMENT (Sample S1: {sample_size:,})")
    print("=" * 85)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    register_views(con, sample_s1_limit=sample_size if sample_size > 0 else None)
    
    generator = MultiBlockCandidateGenerator(con)
    
    # Sequence of rules to incrementally add based on Phase 2 precision-to-recall ranking
    ordered_rules = [
        ("Step 1: Compact Name", RULE_COMPACT_NAME),
        ("Step 2: + Hybrid Name6+Digits", RULE_HYBRID_NAME6_DIGITS),
        ("Step 3: + Hybrid Name4+Addr6", RULE_HYBRID_NAME4_ADDR6),
        ("Step 4: + Address Prefix 15", RULE_ADDR_PREFIX_15),
        ("Step 5: + Address Prefix 10 (Cap=100)", RULE_ADDR_PREFIX_10_CAP100),
        ("Step 6: + Name Prefix 6 (Cap=250)", RULE_NAME_PREFIX_6_CAP250),
        ("Step 7: + Address Digits (Cap=250)", RULE_ADDR_DIGITS_CAP250),
    ]

    incremental_results = []
    active_rules = []
    
    prev_cands = 0
    prev_captured_gt = 0
    prev_recall = 0.0
    
    for step_label, new_rule in ordered_rules:
        active_rules.append(new_rule)
        cfg = CandidateConfig(
            name=f"union_step_{len(active_rules)}",
            description=step_label,
            rules=list(active_rules),
            global_max_candidates_per_s1=None  # unconstrained to measure natural union
        )
        
        print(f"Evaluating {step_label}...")
        res, _ = generator.generate_candidates(cfg, sample_s1_size=sample_size)
        
        incr_cands = res.total_unique_candidates - prev_cands
        incr_gt = res.captured_gt_links_overall - prev_captured_gt
        incr_recall = res.recall_overall - prev_recall
        efficiency = (incr_gt / incr_cands * 100.0) if incr_cands > 0 else 0.0
        
        row = {
            "step": step_label,
            "rule_added": new_rule.name,
            "total_candidates": res.total_unique_candidates,
            "incremental_candidates": incr_cands,
            "total_gt_captured": res.captured_gt_links_overall,
            "incremental_gt_captured": incr_gt,
            "overall_recall": round(res.recall_overall * 100.0, 3),
            "incremental_recall_pct": round(incr_recall * 100.0, 3),
            "marginal_efficiency_pct": round(efficiency, 3),
            "mean_cands_per_s1": res.mean_candidates_per_s1,
            "p95_cands_per_s1": res.p95_candidates_per_s1,
            "s1_any_match_cov_pct": res.s1_pct_any_match,
            "s1_full_match_cov_pct": res.s1_pct_full_match,
            "runtime_seconds": res.runtime_seconds
        }
        incremental_results.append(row)
        
        prev_cands = res.total_unique_candidates
        prev_captured_gt = res.captured_gt_links_overall
        prev_recall = res.recall_overall
        
        print(f"    Total Cands: {res.total_unique_candidates:,} (+{incr_cands:,}) | Recall: {res.recall_overall:.2%} (+{incr_recall:.2%}) | Efficiency: {efficiency:.2f}% | Mean/S1: {res.mean_candidates_per_s1:.1f}")

    df_incr = pd.DataFrame(incremental_results)
    
    # Save results
    json_path = RESULTS_DIR / "incremental_union_results.json"
    csv_path = RESULTS_DIR / "incremental_union_results.csv"
    
    with open(json_path, "w") as f:
        json.dump(incremental_results, f, indent=2)
    df_incr.to_csv(csv_path, index=False)
    
    print("\n" + "=" * 85)
    print("INCREMENTAL MULTI-BLOCK UNION SUMMARY TABLE:")
    print("=" * 85)
    cols_to_print = [
        "step", "total_candidates", "incremental_candidates", "overall_recall",
        "incremental_recall_pct", "marginal_efficiency_pct", "mean_cands_per_s1",
        "p95_cands_per_s1", "s1_any_match_cov_pct"
    ]
    print(df_incr[cols_to_print].to_markdown(index=False))
    return df_incr


if __name__ == "__main__":
    run_incremental_experiment(sample_size=20000)
