"""Block skew analysis, candidate capping evaluation, and error diagnosis."""
from typing import Dict, Any, List
import duckdb
import pandas as pd

from src.blocking.key_generators import BlockingStrategy


class BlockSkewAnalyzer:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        
    def analyze_block_distribution(
        self,
        strategy: BlockingStrategy,
        source_name: str = "s2",
        top_k: int = 15
    ) -> pd.DataFrame:
        """Inspect top most frequent blocks and their contribution to candidate space."""
        filter_clause = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        query = f"""
            WITH block_counts AS (
                SELECT 
                    {strategy.target_key_sql} AS block_key,
                    count(*) AS record_count
                FROM {source_name}
                {filter_clause}
                GROUP BY block_key
            )
            SELECT 
                block_key,
                record_count,
                round(record_count * 100.0 / (SELECT sum(record_count) FROM block_counts), 4) AS pct_of_source_records
            FROM block_counts
            ORDER BY record_count DESC
            LIMIT {top_k};
        """
        return self.con.execute(query).df()
        
    def evaluate_capping_curve(
        self,
        strategy: BlockingStrategy,
        caps: List[int] = [20, 50, 100, 250, 500, 1000]
    ) -> pd.DataFrame:
        """
        Evaluate recall vs candidate reduction across multiple block size caps.
        """
        results = []
        
        # Total GT baseline
        total_gt = self.con.execute("""
            SELECT count(*) FROM gt_pairs gt
            JOIN s1 ON gt.source1_entity_id = s1.entity_id
        """).fetchone()[0]

        # Base uncapped keys
        s1_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        s2_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""
        s3_filter = f"WHERE {strategy.filter_condition}" if strategy.filter_condition else ""

        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE s1_k AS SELECT entity_id AS s1_id, {strategy.s1_key_sql} AS block_key FROM s1 {s1_filter};
            CREATE OR REPLACE TEMP TABLE s2_k AS SELECT entity_id AS s2_id, {strategy.target_key_sql} AS block_key FROM s2 {s2_filter};
            CREATE OR REPLACE TEMP TABLE s3_k AS SELECT entity_id AS s3_id, {strategy.target_key_sql} AS block_key FROM s3 {s3_filter};
        """)

        for cap in caps:
            # S2 capped candidates
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE cand_s2_cap AS
                WITH valid_blocks AS (
                    SELECT block_key FROM s2_k GROUP BY block_key HAVING count(*) <= {cap}
                )
                SELECT DISTINCT s1_k.s1_id, s2_k.s2_id
                FROM s1_k
                JOIN s2_k ON s1_k.block_key = s2_k.block_key
                JOIN valid_blocks vb ON s2_k.block_key = vb.block_key
                WHERE s1_k.block_key IS NOT NULL AND s1_k.block_key != '';
            """)
            
            # S3 capped candidates
            self.con.execute(f"""
                CREATE OR REPLACE TEMP TABLE cand_s3_cap AS
                WITH valid_blocks AS (
                    SELECT block_key FROM s3_k GROUP BY block_key HAVING count(*) <= {cap}
                )
                SELECT DISTINCT s1_k.s1_id, s3_k.s3_id
                FROM s1_k
                JOIN s3_k ON s1_k.block_key = s3_k.block_key
                JOIN valid_blocks vb ON s3_k.block_key = vb.block_key
                WHERE s1_k.block_key IS NOT NULL AND s1_k.block_key != '';
            """)

            num_cands_s2 = self.con.execute("SELECT count(*) FROM cand_s2_cap").fetchone()[0]
            num_cands_s3 = self.con.execute("SELECT count(*) FROM cand_s3_cap").fetchone()[0]
            total_cands = num_cands_s2 + num_cands_s3

            captured_s2 = self.con.execute("""
                SELECT count(*) FROM cand_s2_cap c
                JOIN gt_pairs gt ON c.s1_id = gt.source1_entity_id AND c.s2_id = gt.matched_entity_id
                WHERE gt.matched_source = 'S2'
            """).fetchone()[0]

            captured_s3 = self.con.execute("""
                SELECT count(*) FROM cand_s3_cap c
                JOIN gt_pairs gt ON c.s1_id = gt.source1_entity_id AND c.s3_id = gt.matched_entity_id
                WHERE gt.matched_source = 'S3'
            """).fetchone()[0]

            captured_total = captured_s2 + captured_s3
            recall = captured_total / total_gt if total_gt > 0 else 0.0

            results.append({
                "strategy": strategy.name,
                "cap_size": cap,
                "total_candidates": total_cands,
                "captured_gt": captured_total,
                "lost_gt": total_gt - captured_total,
                "recall": round(recall, 5)
            })

        return pd.DataFrame(results)
