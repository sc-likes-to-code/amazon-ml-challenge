"""High-performance blocking and candidate evaluation engine using DuckDB."""
import time
from typing import Dict, Any, Tuple, Optional
import duckdb
import pandas as pd

from src.blocking.key_generators import BlockingStrategy
from src.evaluation.metrics import BlockingResult, compute_distribution_stats


class BlockingEngine:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        
    def evaluate_strategy(
        self,
        strategy: BlockingStrategy,
        sample_s1_size: int = 0,
        max_block_size: Optional[int] = None
    ) -> BlockingResult:
        """
        Evaluate a blocking strategy over S1 vs S2 and S1 vs S3.
        Calculates exact recall, reduction ratio, candidate statistics, and per-S1 coverage.
        """
        start_time = time.time()
        
        # 1. Total records and ground truth baselines
        s1_count = self.con.execute("SELECT count(*) FROM s1").fetchone()[0]
        s2_count = self.con.execute("SELECT count(*) FROM s2").fetchone()[0]
        s3_count = self.con.execute("SELECT count(*) FROM s3").fetchone()[0]
        
        total_gt_s2 = self.con.execute("""
            SELECT count(*) FROM gt_pairs gt
            JOIN s1 ON gt.source1_entity_id = s1.entity_id
            WHERE gt.matched_source = 'S2'
        """).fetchone()[0]
        
        total_gt_s3 = self.con.execute("""
            SELECT count(*) FROM gt_pairs gt
            JOIN s1 ON gt.source1_entity_id = s1.entity_id
            WHERE gt.matched_source = 'S3'
        """).fetchone()[0]
        
        total_gt_overall = total_gt_s2 + total_gt_s3

        # 2. Build S1 keys table
        s1_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE s1_keys AS
            SELECT 
                entity_id AS s1_id,
                country,
                {strategy.s1_key_sql} AS block_key
            FROM s1
            {s1_filter};
        """)
        
        # 3. Build S2 keys table
        s2_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE s2_keys AS
            SELECT 
                entity_id AS s2_id,
                country,
                {strategy.target_key_sql} AS block_key
            FROM s2
            {s2_filter};
        """)

        # 4. Build S3 keys table
        s3_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE s3_keys AS
            SELECT 
                entity_id AS s3_id,
                country,
                {strategy.target_key_sql} AS block_key
            FROM s3
            {s3_filter};
        """)

        # 5. Measure Block Skew metrics on target tables
        block_stats_s2 = self.con.execute("""
            SELECT count(DISTINCT block_key), max(cnt)
            FROM (SELECT block_key, count(*) AS cnt FROM s2_keys WHERE block_key != '' GROUP BY block_key)
        """).fetchone()
        
        block_stats_s3 = self.con.execute("""
            SELECT count(DISTINCT block_key), max(cnt)
            FROM (SELECT block_key, count(*) AS cnt FROM s3_keys WHERE block_key != '' GROUP BY block_key)
        """).fetchone()

        max_bs_s2 = block_stats_s2[1] if block_stats_s2 and block_stats_s2[1] else 0
        max_bs_s3 = block_stats_s3[1] if block_stats_s3 and block_stats_s3[1] else 0
        uniq_b_s2 = block_stats_s2[0] if block_stats_s2 and block_stats_s2[0] else 0
        uniq_b_s3 = block_stats_s3[0] if block_stats_s3 and block_stats_s3[0] else 0

        # Optional block size capping
        cap_val = max_block_size or strategy.default_max_block_size
        s2_join_clause = "s1_keys.block_key = s2_keys.block_key"
        s3_join_clause = "s1_keys.block_key = s3_keys.block_key"
        
        if cap_val is not None and cap_val > 0:
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE valid_s2_blocks AS
                SELECT block_key FROM s2_keys GROUP BY block_key HAVING count(*) <= {cap_val};
            """)
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE valid_s3_blocks AS
                SELECT block_key FROM s3_keys GROUP BY block_key HAVING count(*) <= {cap_val};
            """)
            s2_join_clause += " AND s2_keys.block_key IN (SELECT block_key FROM valid_s2_blocks)"
            s3_join_clause += " AND s3_keys.block_key IN (SELECT block_key FROM valid_s3_blocks)"

        # 6. Candidate table generation
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE cand_s2 AS
            SELECT s1_keys.s1_id, s2_keys.s2_id
            FROM s1_keys
            JOIN s2_keys ON {s2_join_clause}
            WHERE s1_keys.block_key IS NOT NULL AND s1_keys.block_key != ''
            GROUP BY s1_keys.s1_id, s2_keys.s2_id;
        """)
        
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE cand_s3 AS
            SELECT s1_keys.s1_id, s3_keys.s3_id
            FROM s1_keys
            JOIN s3_keys ON {s3_join_clause}
            WHERE s1_keys.block_key IS NOT NULL AND s1_keys.block_key != ''
            GROUP BY s1_keys.s1_id, s3_keys.s3_id;
        """)

        num_cands_s2 = self.con.execute("SELECT count(*) FROM cand_s2").fetchone()[0]
        num_cands_s3 = self.con.execute("SELECT count(*) FROM cand_s3").fetchone()[0]
        num_cands_total = num_cands_s2 + num_cands_s3

        # 7. Evaluate Captured Ground Truth Links
        captured_gt_s2 = self.con.execute("""
            SELECT count(*) 
            FROM cand_s2 c
            JOIN gt_pairs gt 
              ON c.s1_id = gt.source1_entity_id 
             AND c.s2_id = gt.matched_entity_id
            WHERE gt.matched_source = 'S2';
        """).fetchone()[0]

        captured_gt_s3 = self.con.execute("""
            SELECT count(*) 
            FROM cand_s3 c
            JOIN gt_pairs gt 
              ON c.s1_id = gt.source1_entity_id 
             AND c.s3_id = gt.matched_entity_id
            WHERE gt.matched_source = 'S3';
        """).fetchone()[0]

        captured_gt_overall = captured_gt_s2 + captured_gt_s3

        # Recalls
        recall_s2 = captured_gt_s2 / total_gt_s2 if total_gt_s2 > 0 else 0.0
        recall_s3 = captured_gt_s3 / total_gt_s3 if total_gt_s3 > 0 else 0.0
        recall_overall = captured_gt_overall / total_gt_overall if total_gt_overall > 0 else 0.0

        # Reduction Ratios
        total_possible_s2 = s1_count * s2_count
        total_possible_s3 = s1_count * s3_count
        total_possible_overall = s1_count * (s2_count + s3_count)

        red_s2 = 1.0 - (num_cands_s2 / total_possible_s2) if total_possible_s2 > 0 else 1.0
        red_s3 = 1.0 - (num_cands_s3 / total_possible_s3) if total_possible_s3 > 0 else 1.0
        red_overall = 1.0 - (num_cands_total / total_possible_overall) if total_possible_overall > 0 else 1.0

        # 8. Candidate Distribution per S1
        cand_counts_df = self.con.execute("""
            WITH combined_cands AS (
                SELECT s1_id, count(*) AS cnt FROM cand_s2 GROUP BY s1_id
                UNION ALL
                SELECT s1_id, count(*) AS cnt FROM cand_s3 GROUP BY s1_id
            ),
            s1_all AS (
                SELECT entity_id AS s1_id FROM s1
            )
            SELECT 
                s1_all.s1_id,
                COALESCE(sum(combined_cands.cnt), 0) AS cand_count
            FROM s1_all
            LEFT JOIN combined_cands ON s1_all.s1_id = combined_cands.s1_id
            GROUP BY s1_all.s1_id;
        """).df()

        dist_stats = compute_distribution_stats(cand_counts_df['cand_count'])

        # 9. Per-S1 Ground Truth Completeness Coverage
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
                    count(DISTINCT CASE WHEN c2.s2_id = gt.matched_entity_id THEN gt.matched_entity_id END) AS captured_s2,
                    count(DISTINCT CASE WHEN c3.s3_id = gt.matched_entity_id THEN gt.matched_entity_id END) AS captured_s3
                FROM s1
                LEFT JOIN gt_pairs gt ON s1.entity_id = gt.source1_entity_id
                LEFT JOIN cand_s2 c2 ON s1.entity_id = c2.s1_id AND gt.matched_entity_id = c2.s2_id
                LEFT JOIN cand_s3 c3 ON s1.entity_id = c3.s1_id AND gt.matched_entity_id = c3.s3_id
                GROUP BY s1.entity_id
            )
            SELECT 
                g.s1_id,
                g.total_gt_matches,
                g.gt_s2_matches,
                g.gt_s3_matches,
                (COALESCE(c.captured_s2, 0) + COALESCE(c.captured_s3, 0)) AS captured_total,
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

        # Cardinality category coverage
        s2_only = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'S2_ONLY']
        s3_only = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'S3_ONLY']
        both = per_s1_eval_df[per_s1_eval_df['s1_category'] == 'BOTH']

        s2_only_pct = ((s2_only['captured_total'] == s2_only['total_gt_matches']).sum() / len(s2_only) * 100.0) if len(s2_only) > 0 else 0.0
        s3_only_pct = ((s3_only['captured_total'] == s3_only['total_gt_matches']).sum() / len(s3_only) * 100.0) if len(s3_only) > 0 else 0.0
        both_pct = ((both['captured_total'] == both['total_gt_matches']).sum() / len(both) * 100.0) if len(both) > 0 else 0.0

        runtime = time.time() - start_time

        return BlockingResult(
            experiment_name=f"{strategy.name}_sample_{sample_s1_size}" if sample_s1_size > 0 else f"{strategy.name}_full",
            strategy_name=strategy.name,
            key_category=strategy.key_category,
            sample_size=s1_count,
            runtime_seconds=round(runtime, 2),
            total_candidates_s2=num_cands_s2,
            total_candidates_s3=num_cands_s3,
            total_candidates_combined=num_cands_total,
            reduction_ratio_s2=red_s2,
            reduction_ratio_s3=red_s3,
            reduction_ratio_overall=red_overall,
            total_gt_links_s2=total_gt_s2,
            captured_gt_links_s2=captured_gt_s2,
            recall_s2=recall_s2,
            total_gt_links_s3=total_gt_s3,
            captured_gt_links_s3=captured_gt_s3,
            recall_s3=recall_s3,
            total_gt_links_overall=total_gt_overall,
            captured_gt_links_overall=captured_gt_overall,
            recall_overall=recall_overall,
            mean_candidates_per_s1=round(dist_stats['mean'], 2),
            median_candidates_per_s1=dist_stats['median'],
            p90_candidates_per_s1=dist_stats['p90'],
            p95_candidates_per_s1=dist_stats['p95'],
            p99_candidates_per_s1=dist_stats['p99'],
            max_candidates_per_s1=dist_stats['max'],
            s1_count_with_any_match=int(any_captured),
            s1_pct_any_match_captured=round(pct_any, 3),
            s1_count_full_match=int(full_captured),
            s1_pct_full_match_captured=round(pct_full, 3),
            s2_only_full_coverage_pct=round(s2_only_pct, 3),
            s3_only_full_coverage_pct=round(s3_only_pct, 3),
            both_full_coverage_pct=round(both_pct, 3),
            max_block_size_s2=int(max_bs_s2),
            max_block_size_s3=int(max_bs_s3),
            unique_blocks_s2=int(uniq_b_s2),
            unique_blocks_s3=int(uniq_b_s3)
        )
