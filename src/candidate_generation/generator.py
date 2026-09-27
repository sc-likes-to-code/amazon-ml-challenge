"""Modular, high-performance Multi-Block Candidate Generation Engine using DuckDB."""
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple
import duckdb
import pandas as pd

from src.candidate_generation.registry import CandidateConfig, BlockRule
from src.candidate_generation.provenance import get_provenance_aggregation_sql
from src.candidate_generation.safeguards import CandidateSafeguards
from src.evaluation.metrics import compute_distribution_stats


@dataclass
class CandidateGenerationResult:
    config_name: str
    description: str
    sample_size: int
    runtime_seconds: float
    
    # Candidate Volume & Deduplication
    raw_candidates_before_dedup: int
    unique_candidates_s2: int
    unique_candidates_s3: int
    total_unique_candidates: int
    deduplication_ratio_pct: float
    reduction_ratio_overall: float
    
    # Recall Metrics
    total_gt_links_overall: int
    captured_gt_links_overall: int
    recall_overall: float
    
    total_gt_links_s2: int
    captured_gt_links_s2: int
    recall_s2: float
    
    total_gt_links_s3: int
    captured_gt_links_s3: int
    recall_s3: float
    
    # Per-S1 Candidate Distribution
    mean_candidates_per_s1: float
    median_candidates_per_s1: float
    p90_candidates_per_s1: float
    p95_candidates_per_s1: float
    p99_candidates_per_s1: float
    max_candidates_per_s1: int
    
    # Per-S1 Coverage
    s1_count_any_match: int
    s1_pct_any_match: float
    s1_count_full_match: int
    s1_pct_full_match: float
    
    # Cardinality Group Breakdown
    zero_s1_with_cands_pct: float
    zero_s1_mean_cands: float
    zero_s1_p95_cands: float
    s2_only_full_cov_pct: float
    s3_only_full_cov_pct: float
    both_full_cov_pct: float
    
    # Quality Control
    qc_passed: bool
    cross_country_count: int
    duplicate_count: int
    
    # Block Rule Provenance Breakdown
    rule_contributions: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MultiBlockCandidateGenerator:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        self.safeguards = CandidateSafeguards(con)

    def generate_candidates(
        self,
        config: CandidateConfig,
        sample_s1_size: int = 0
    ) -> Tuple[CandidateGenerationResult, pd.DataFrame]:
        """
        Execute multi-block candidate retrieval, deduplication, provenance tracking, and evaluation.
        """
        start_time = time.time()
        
        # 1. Total counts & GT baseline
        s1_count = self.con.execute("SELECT count(*) FROM s1").fetchone()[0]
        s2_count = self.con.execute("SELECT count(*) FROM s2").fetchone()[0]
        s3_count = self.con.execute("SELECT count(*) FROM s3").fetchone()[0]
        
        total_gt_s2 = self.con.execute("""
            SELECT count(*) FROM gt_pairs gt
            JOIN s1 ON gt.source1_entity_id = s1.entity_id
            WHERE gt.matched_source = 'S2';
        """).fetchone()[0]
        
        total_gt_s3 = self.con.execute("""
            SELECT count(*) FROM gt_pairs gt
            JOIN s1 ON gt.source1_entity_id = s1.entity_id
            WHERE gt.matched_source = 'S3';
        """).fetchone()[0]
        
        total_gt_overall = total_gt_s2 + total_gt_s3

        # 2. Initialize raw union table
        self.con.execute("""
            CREATE OR REPLACE TEMP TABLE raw_rule_candidates (
                s1_id VARCHAR,
                candidate_id VARCHAR,
                candidate_source VARCHAR,
                rule_id VARCHAR
            );
        """)

        rule_counts = {}
        rule_ids = [r.rule_id for r in config.rules]

        # 3. Execute each block rule
        for rule in config.rules:
            s1_filter = f"WHERE {rule.filter_condition}" if rule.filter_condition else ""
            target_filter = f"WHERE {rule.filter_condition}" if rule.filter_condition else ""

            # S1 keys
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE cur_s1_keys AS
                SELECT entity_id AS s1_id, country, {rule.s1_key_sql} AS block_key
                FROM s1 {s1_filter};
            """)

            # S2 keys
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE cur_s2_keys AS
                SELECT entity_id AS s2_id, country, {rule.target_key_sql} AS block_key
                FROM s2 {target_filter};
            """)

            # S3 keys
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE cur_s3_keys AS
                SELECT entity_id AS s3_id, country, {rule.target_key_sql} AS block_key
                FROM s3 {target_filter};
            """)

            s2_extra_join = ""
            s3_extra_join = ""

            if rule.max_block_size is not None and rule.max_block_size > 0:
                self.con.execute(f"""
                    CREATE OR REPLACE TEMP TABLE valid_s2_b AS
                    SELECT block_key FROM cur_s2_keys GROUP BY block_key HAVING count(*) <= {rule.max_block_size};
                    
                    CREATE OR REPLACE TEMP TABLE valid_s3_b AS
                    SELECT block_key FROM cur_s3_keys GROUP BY block_key HAVING count(*) <= {rule.max_block_size};
                """)
                s2_extra_join = "JOIN valid_s2_b ON cur_s2_keys.block_key = valid_s2_b.block_key"
                s3_extra_join = "JOIN valid_s3_b ON cur_s3_keys.block_key = valid_s3_b.block_key"

            # Insert S2 pairs
            self.con.execute(f"""
                INSERT INTO raw_rule_candidates
                SELECT 
                    cur_s1_keys.s1_id,
                    cur_s2_keys.s2_id AS candidate_id,
                    'S2' AS candidate_source,
                    '{rule.rule_id}' AS rule_id
                FROM cur_s1_keys
                JOIN cur_s2_keys 
                  ON cur_s1_keys.country = cur_s2_keys.country 
                 AND cur_s1_keys.block_key = cur_s2_keys.block_key
                {s2_extra_join}
                WHERE cur_s1_keys.block_key IS NOT NULL AND cur_s1_keys.block_key != '';
            """)

            # Insert S3 pairs
            self.con.execute(f"""
                INSERT INTO raw_rule_candidates
                SELECT 
                    cur_s1_keys.s1_id,
                    cur_s3_keys.s3_id AS candidate_id,
                    'S3' AS candidate_source,
                    '{rule.rule_id}' AS rule_id
                FROM cur_s1_keys
                JOIN cur_s3_keys 
                  ON cur_s1_keys.country = cur_s3_keys.country 
                 AND cur_s1_keys.block_key = cur_s3_keys.block_key
                {s3_extra_join}
                WHERE cur_s1_keys.block_key IS NOT NULL AND cur_s1_keys.block_key != '';
            """)

            cur_cnt = self.con.execute(f"SELECT count(*) FROM raw_rule_candidates WHERE rule_id = '{rule.rule_id}'").fetchone()[0]
            rule_counts[rule.rule_id] = cur_cnt

        raw_total_cands = self.con.execute("SELECT count(*) FROM raw_rule_candidates").fetchone()[0]

        # 4. Deduplication & Provenance Aggregation
        prov_sql = get_provenance_aggregation_sql(rule_ids)
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE deduplicated_candidates AS
            SELECT 
                {prov_sql}
            FROM raw_rule_candidates
            GROUP BY s1_id, candidate_id, candidate_source;
        """)

        # Optional global candidate cap per S1
        if config.global_max_candidates_per_s1 is not None and config.global_max_candidates_per_s1 > 0:
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE final_candidates AS
                WITH ranked_cands AS (
                    SELECT 
                        *,
                        ROW_NUMBER() OVER (PARTITION BY s1_id ORDER BY rule_count DESC, candidate_id ASC) AS rank_in_s1
                    FROM deduplicated_candidates
                )
                SELECT * EXCLUDE(rank_in_s1)
                FROM ranked_cands
                WHERE rank_in_s1 <= {config.global_max_candidates_per_s1};
            """)
        else:
            self.con.execute("""
                CREATE OR REPLACE TEMP TABLE final_candidates AS
                SELECT * FROM deduplicated_candidates;
            """)

        total_unique_cands = self.con.execute("SELECT count(*) FROM final_candidates").fetchone()[0]
        unique_s2_cands = self.con.execute("SELECT count(*) FROM final_candidates WHERE candidate_source = 'S2'").fetchone()[0]
        unique_s3_cands = self.con.execute("SELECT count(*) FROM final_candidates WHERE candidate_source = 'S3'").fetchone()[0]

        dedup_pct = ((raw_total_cands - total_unique_cands) / raw_total_cands * 100.0) if raw_total_cands > 0 else 0.0

        # 5. Quality Control Verification
        qc_result = self.safeguards.verify_quality_control("final_candidates")

        # 6. Evaluate Captured Ground Truth Links
        captured_gt_s2 = self.con.execute("""
            SELECT count(*) 
            FROM final_candidates c
            JOIN gt_pairs gt 
              ON c.s1_id = gt.source1_entity_id 
             AND c.candidate_id = gt.matched_entity_id
            WHERE gt.matched_source = 'S2';
        """).fetchone()[0]

        captured_gt_s3 = self.con.execute("""
            SELECT count(*) 
            FROM final_candidates c
            JOIN gt_pairs gt 
              ON c.s1_id = gt.source1_entity_id 
             AND c.candidate_id = gt.matched_entity_id
            WHERE gt.matched_source = 'S3';
        """).fetchone()[0]

        captured_gt_overall = captured_gt_s2 + captured_gt_s3

        recall_s2 = captured_gt_s2 / total_gt_s2 if total_gt_s2 > 0 else 0.0
        recall_s3 = captured_gt_s3 / total_gt_s3 if total_gt_s3 > 0 else 0.0
        recall_overall = captured_gt_overall / total_gt_overall if total_gt_overall > 0 else 0.0

        # Reduction Ratio
        total_possible = s1_count * (s2_count + s3_count)
        red_ratio = 1.0 - (total_unique_cands / total_possible) if total_possible > 0 else 1.0

        # 7. Candidate Distribution per S1
        cand_counts_df = self.con.execute("""
            WITH s1_all AS (SELECT entity_id AS s1_id FROM s1),
                 s1_cands AS (SELECT s1_id, count(*) AS cnt FROM final_candidates GROUP BY s1_id)
            SELECT s1_all.s1_id, COALESCE(s1_cands.cnt, 0) AS cand_count
            FROM s1_all
            LEFT JOIN s1_cands ON s1_all.s1_id = s1_cands.s1_id;
        """).df()

        dist_stats = compute_distribution_stats(cand_counts_df['cand_count'])

        # 8. Per-S1 Ground Truth Completeness & Cardinality Breakdown
        per_s1_eval_df = self.con.execute("""
            WITH s1_gt_counts AS (
                SELECT 
                    s1.entity_id AS s1_id,
                    count(gt.matched_entity_id) AS total_gt_matches,
                    count(CASE WHEN gt.matched_source = 'S2' THEN 1 END) AS gt_s2_matches,
                    count(CASE WHEN gt.matched_source = 'S3' THEN 1 END) AS gt_s3_matches
                FROM s1
                LEFT JOIN gt_pairs gt ON s1.entity_id = gt.source1_entity_id
                GROUP BY s1.entity_id
            ),
            s1_captured_counts AS (
                SELECT 
                    s1.entity_id AS s1_id,
                    count(DISTINCT CASE WHEN c.candidate_source = 'S2' AND c.candidate_id = gt.matched_entity_id THEN gt.matched_entity_id END) AS captured_s2,
                    count(DISTINCT CASE WHEN c.candidate_source = 'S3' AND c.candidate_id = gt.matched_entity_id THEN gt.matched_entity_id END) AS captured_s3,
                    count(c.candidate_id) AS cand_volume
                FROM s1
                LEFT JOIN final_candidates c ON s1.entity_id = c.s1_id
                LEFT JOIN gt_pairs gt ON s1.entity_id = gt.source1_entity_id AND c.candidate_id = gt.matched_entity_id
                GROUP BY s1.entity_id
            )
            SELECT 
                g.s1_id,
                g.total_gt_matches,
                g.gt_s2_matches,
                g.gt_s3_matches,
                (COALESCE(c.captured_s2, 0) + COALESCE(c.captured_s3, 0)) AS captured_total,
                COALESCE(c.cand_volume, 0) AS cand_volume,
                CASE 
                    WHEN g.total_gt_matches = 0 THEN 'ZERO'
                    WHEN g.gt_s2_matches > 0 AND g.gt_s3_matches = 0 THEN 'S2_ONLY'
                    WHEN g.gt_s2_matches = 0 AND g.gt_s3_matches > 0 THEN 'S3_ONLY'
                    ELSE 'BOTH'
                END AS s1_category
            FROM s1_gt_counts g
            JOIN s1_captured_counts c ON g.s1_id = c.s1_id;
        """).df()

        has_gt = per_s1_eval_df[per_s1_eval_df['total_gt_matches'] > 0]
        any_captured = (has_gt['captured_total'] > 0).sum()
        full_captured = (has_gt['captured_total'] == has_gt['total_gt_matches']).sum()

        pct_any = (any_captured / len(has_gt) * 100.0) if len(has_gt) > 0 else 100.0
        pct_full = (full_captured / len(has_gt) * 100.0) if len(has_gt) > 0 else 100.0

        # Cardinality Categories
        zero_grp = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'ZERO']
        s2_only = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'S2_ONLY']
        s3_only = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'S3_ONLY']
        both = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'BOTH']

        zero_with_cands_pct = (zero_grp['cand_volume'] > 0).sum() / len(zero_grp) * 100.0 if len(zero_grp) > 0 else 0.0
        zero_mean_cands = float(zero_grp['cand_volume'].mean()) if len(zero_grp) > 0 else 0.0
        zero_p95_cands = float(zero_grp['cand_volume'].quantile(0.95)) if len(zero_grp) > 0 else 0.0

        s2_only_pct = ((s2_only['captured_total'] == s2_only['total_gt_matches']).sum() / len(s2_only) * 100.0) if len(s2_only) > 0 else 0.0
        s3_only_pct = ((s3_only['captured_total'] == s3_only['total_gt_matches']).sum() / len(s3_only) * 100.0) if len(s3_only) > 0 else 0.0
        both_pct = ((both['captured_total'] == both['total_gt_matches']).sum() / len(both) * 100.0) if len(both) > 0 else 0.0

        runtime = time.time() - start_time

        result_obj = CandidateGenerationResult(
            config_name=config.name,
            description=config.description,
            sample_size=s1_count,
            runtime_seconds=round(runtime, 2),
            raw_candidates_before_dedup=raw_total_cands,
            unique_candidates_s2=unique_s2_cands,
            unique_candidates_s3=unique_s3_cands,
            total_unique_candidates=total_unique_cands,
            deduplication_ratio_pct=round(dedup_pct, 3),
            reduction_ratio_overall=red_ratio,
            total_gt_links_overall=total_gt_overall,
            captured_gt_links_overall=captured_gt_overall,
            recall_overall=recall_overall,
            total_gt_links_s2=total_gt_s2,
            captured_gt_links_s2=captured_gt_s2,
            recall_s2=recall_s2,
            total_gt_links_s3=total_gt_s3,
            captured_gt_links_s3=captured_gt_s3,
            recall_s3=recall_s3,
            mean_candidates_per_s1=round(dist_stats['mean'], 2),
            median_candidates_per_s1=dist_stats['median'],
            p90_candidates_per_s1=dist_stats['p90'],
            p95_candidates_per_s1=dist_stats['p95'],
            p99_candidates_per_s1=dist_stats['p99'],
            max_candidates_per_s1=dist_stats['max'],
            s1_count_any_match=int(any_captured),
            s1_pct_any_match=round(pct_any, 3),
            s1_count_full_match=int(full_captured),
            s1_pct_full_match=round(pct_full, 3),
            zero_s1_with_cands_pct=round(zero_with_cands_pct, 3),
            zero_s1_mean_cands=round(zero_mean_cands, 2),
            zero_s1_p95_cands=round(zero_p95_cands, 2),
            s2_only_full_cov_pct=round(s2_only_pct, 3),
            s3_only_full_cov_pct=round(s3_only_pct, 3),
            both_full_cov_pct=round(both_pct, 3),
            qc_passed=qc_result['all_checks_passed'],
            cross_country_count=qc_result['cross_country_pairs_count'],
            duplicate_count=qc_result['duplicate_pairs_count'],
            rule_contributions=rule_counts
        )

        return result_obj, per_s1_eval_df
