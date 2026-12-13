"""Evaluation metrics for blocking experiments."""
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


@dataclass
class BlockingResult:
    experiment_name: str
    strategy_name: str
    key_category: str
    sample_size: int
    runtime_seconds: float
    
    # Global Candidate Counts
    total_candidates_s2: int
    total_candidates_s3: int
    total_candidates_combined: int
    
    # Reduction Ratios
    reduction_ratio_s2: float
    reduction_ratio_s3: float
    reduction_ratio_overall: float
    
    # Recall Metrics (Overall & Per Source)
    total_gt_links_s2: int
    captured_gt_links_s2: int
    recall_s2: float
    
    total_gt_links_s3: int
    captured_gt_links_s3: int
    recall_s3: float
    
    total_gt_links_overall: int
    captured_gt_links_overall: int
    recall_overall: float
    
    # Per-S1 Candidate Distribution
    mean_candidates_per_s1: float
    median_candidates_per_s1: float
    p90_candidates_per_s1: float
    p95_candidates_per_s1: float
    p99_candidates_per_s1: float
    max_candidates_per_s1: int
    
    # Per-S1 Coverage Metrics
    s1_count_with_any_match: int
    s1_pct_any_match_captured: float
    s1_count_full_match: int
    s1_pct_full_match_captured: float
    
    # Cardinality Breakdown Coverage
    s2_only_full_coverage_pct: float
    s3_only_full_coverage_pct: float
    both_full_coverage_pct: float
    
    # Block Skew Metrics
    max_block_size_s2: int
    max_block_size_s3: int
    unique_blocks_s2: int
    unique_blocks_s3: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_distribution_stats(counts: pd.Series) -> Dict[str, float]:
    """Calculate mean, median, p90, p95, p99, max from a series of counts."""
    if counts.empty:
        return {
            "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0
        }
    return {
        "mean": float(counts.mean()),
        "median": float(counts.median()),
        "p90": float(np.percentile(counts, 90)),
        "p95": float(np.percentile(counts, 95)),
        "p99": float(np.percentile(counts, 99)),
        "max": int(counts.max())
    }
