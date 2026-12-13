"""Block overlap, redundancy, and unique link contribution analysis."""
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import BLOCKING_RESULTS_DIR as RESULTS_DIR
from src.data.loader import get_duckdb_connection, register_views
from src.candidate_generation.registry import (
    RULE_COMPACT_NAME,
    RULE_NAME_PREFIX_6_CAP250,
    RULE_ADDR_PREFIX_10_CAP100,
    RULE_ADDR_PREFIX_15,
    RULE_HYBRID_NAME4_ADDR6,
    RULE_HYBRID_NAME6_DIGITS,
    CandidateConfig
)
from src.candidate_generation.generator import MultiBlockCandidateGenerator


def run_overlap_analysis(sample_size: int = 20000):
    print("=" * 85)
    print(f"RUNNING BLOCK OVERLAP & UNIQUE CONTRIBUTION ANALYSIS (Sample S1: {sample_size:,})")
    print("=" * 85)
    
    con = get_duckdb_connection(memory_limit="10GB", threads=6)
    register_views(con, sample_s1_limit=sample_size if sample_size > 0 else None)
    
    generator = MultiBlockCandidateGenerator(con)
    
    rules = [
        RULE_COMPACT_NAME,
        RULE_NAME_PREFIX_6_CAP250,
        RULE_ADDR_PREFIX_10_CAP100,
        RULE_ADDR_PREFIX_15,
        RULE_HYBRID_NAME4_ADDR6,
        RULE_HYBRID_NAME6_DIGITS
    ]
    
    cfg = CandidateConfig(
        name="overlap_eval_config",
        description="Full candidate set with all core rules for overlap analysis",
        rules=rules,
        global_max_candidates_per_s1=None
    )
    
    res, _ = generator.generate_candidates(cfg, sample_s1_size=sample_size)
    
    print("Extracting candidate overlap matrix and unique Ground Truth contributions...")
    
    # 1. Total Ground Truth baseline
    total_gt = con.execute("""
        SELECT count(*) FROM gt_pairs gt
        JOIN s1 ON gt.source1_entity_id = s1.entity_id;
    """).fetchone()[0]

    # 2. Unique GT links captured EXCLUSIVELY by each rule
    unique_gt_contributions = []
    for r in rules:
        q_exclusive = f"""
            WITH gt_matches AS (
                SELECT 
                    c.s1_id,
                    c.candidate_id,
                    c.candidate_source,
                    c.has_{r.rule_id} AS has_cur_rule,
                    (c.rule_count - c.has_{r.rule_id}) AS other_rules_count
                FROM final_candidates c
                JOIN gt_pairs gt 
                  ON c.s1_id = gt.source1_entity_id 
                 AND c.candidate_id = gt.matched_entity_id
            )
            SELECT 
                count(CASE WHEN has_cur_rule = 1 THEN 1 END) AS total_gt_by_rule,
                count(CASE WHEN has_cur_rule = 1 AND other_rules_count = 0 THEN 1 END) AS exclusive_gt_by_rule
            FROM gt_matches;
        """
        row_gt = con.execute(q_exclusive).fetchone()
        tot_rule_gt = row_gt[0]
        excl_rule_gt = row_gt[1]
        
        unique_gt_contributions.append({
            "rule_id": r.rule_id,
            "rule_name": r.name,
            "total_gt_captured": tot_rule_gt,
            "exclusive_unique_gt_captured": excl_rule_gt,
            "pct_of_total_gt_exclusive": round(excl_rule_gt / total_gt * 100.0, 3) if total_gt > 0 else 0.0
        })

    df_unique_gt = pd.DataFrame(unique_gt_contributions)
    
    # 3. Pairwise Candidate Jaccard Overlap Matrix
    n_rules = len(rules)
    jaccard_matrix = np.zeros((n_rules, n_rules))
    rule_names = [r.name for r in rules]
    
    for i, r1 in enumerate(rules):
        for j, r2 in enumerate(rules):
            if i == j:
                jaccard_matrix[i, j] = 1.0
            else:
                inter_cnt = con.execute(f"""
                    SELECT count(*) FROM final_candidates 
                    WHERE has_{r1.rule_id} = 1 AND has_{r2.rule_id} = 1;
                """).fetchone()[0]
                
                union_cnt = con.execute(f"""
                    SELECT count(*) FROM final_candidates 
                    WHERE has_{r1.rule_id} = 1 OR has_{r2.rule_id} = 1;
                """).fetchone()[0]
                
                jaccard_matrix[i, j] = round(inter_cnt / union_cnt, 4) if union_cnt > 0 else 0.0

    df_jaccard = pd.DataFrame(jaccard_matrix, index=rule_names, columns=rule_names)
    
    # Save artifacts
    df_unique_gt.to_csv(RESULTS_DIR / "unique_gt_contributions.csv", index=False)
    df_jaccard.to_csv(RESULTS_DIR / "rule_jaccard_overlap_matrix.csv")
    
    print("\n" + "=" * 85)
    print("EXCLUSIVE GROUND TRUTH CONTRIBUTIONS PER RULE:")
    print("=" * 85)
    print(df_unique_gt.to_markdown(index=False))
    
    print("\n" + "=" * 85)
    print("PAIRWISE CANDIDATE JACCARD SIMILARITY MATRIX:")
    print("=" * 85)
    print(df_jaccard.to_markdown())
    
    return df_unique_gt, df_jaccard


if __name__ == "__main__":
    run_overlap_analysis(sample_size=20000)
