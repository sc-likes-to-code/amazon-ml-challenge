"""High-throughput vectorized pairwise feature engineering pipeline powered by DuckDB."""
import time
from typing import Dict, Any, List, Optional, Tuple
import duckdb
import pandas as pd
import numpy as np

from src.features.feature_schema import FEATURE_REGISTRY, get_feature_column_names, FeatureDefinition


class PairwiseFeaturePipeline:
    """
    Extracts high-dimensional pairwise name, address, metadata, and provenance features
    from candidate pairs using in-memory vectorized DuckDB execution.
    """
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con
        self.feature_definitions = FEATURE_REGISTRY
        self.feature_names = get_feature_column_names()

    def build_feature_table(
        self,
        candidate_table_name: str = "final_candidates",
        s1_table_name: str = "s1",
        s2_table_name: str = "s2",
        s3_table_name: str = "s3",
        gt_table_name: Optional[str] = "gt_pairs",
        output_table_name: str = "feature_matrix"
    ) -> Dict[str, Any]:
        """
        Execute full pairwise feature computation across candidates.
        """
        start_time = time.time()

        # 1. Staging S2 and S3 target union for fast attribute lookup
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE target_entities_lookup AS
            SELECT 
                entity_id AS target_id,
                'S2' AS target_source,
                business_name AS target_raw_name,
                business_name_norm AS target_name_norm,
                business_name_compact AS target_name_compact,
                business_address AS target_raw_addr,
                business_address_norm AS target_addr_norm,
                business_address_compact AS target_addr_compact,
                country AS target_country
            FROM {s2_table_name}
            UNION ALL
            SELECT 
                entity_id AS target_id,
                'S3' AS target_source,
                business_name AS target_raw_name,
                business_name_norm AS target_name_norm,
                business_name_compact AS target_name_compact,
                business_address AS target_raw_addr,
                business_address_norm AS target_addr_norm,
                business_address_compact AS target_addr_compact,
                country AS target_country
            FROM {s3_table_name};
        """)

        # 2. Join Candidates with S1 and Target Entity Attributes
        self.con.execute(f"""
            CREATE OR REPLACE TEMP TABLE candidate_pairs_with_attrs AS
            SELECT 
                c.s1_id,
                c.candidate_id,
                c.candidate_source,
                c.rule_count,
                c.matched_rules,
                s1.business_name AS s1_raw_name,
                s1.business_name_norm AS s1_name_norm,
                s1.business_name_compact AS s1_name_compact,
                s1.business_address AS s1_raw_addr,
                s1.business_address_norm AS s1_addr_norm,
                s1.business_address_compact AS s1_addr_compact,
                s1.country AS s1_country,
                t.target_raw_name AS cand_raw_name,
                t.target_name_norm AS cand_name_norm,
                t.target_name_compact AS cand_name_compact,
                t.target_raw_addr AS cand_raw_addr,
                t.target_addr_norm AS cand_addr_norm,
                t.target_addr_compact AS cand_addr_compact,
                t.target_country AS cand_country
            FROM {candidate_table_name} c
            INNER JOIN {s1_table_name} s1 ON c.s1_id = s1.entity_id
            INNER JOIN target_entities_lookup t 
                ON c.candidate_id = t.target_id AND c.candidate_source = t.target_source;
        """)

        # 3. Build SQL Feature Select Expressions
        feature_select_clauses = [
            f"{f.sql_expression} AS {f.name}"
            for f in self.feature_definitions
        ]
        feature_select_sql = ",\n    ".join(feature_select_clauses)

        # 4. Attach Ground Truth Labels if available
        if gt_table_name:
            label_clause = f"""
                CASE 
                    WHEN gt.matched_entity_id IS NOT NULL THEN 1 
                    ELSE 0 
                END AS label
            """
            gt_join_clause = f"""
                LEFT JOIN {gt_table_name} gt 
                    ON c.s1_id = gt.source1_entity_id 
                   AND c.candidate_id = gt.matched_entity_id 
                   AND c.candidate_source = gt.matched_source
            """
        else:
            label_clause = "CAST(NULL AS INTEGER) AS label"
            gt_join_clause = ""

        # 5. Materialize Final Feature Matrix Table
        query = f"""
            CREATE OR REPLACE TEMP TABLE {output_table_name} AS
            SELECT 
                c.s1_id,
                c.candidate_id,
                c.candidate_source,
                {label_clause},
                {feature_select_sql}
            FROM candidate_pairs_with_attrs c
            {gt_join_clause};
        """
        self.con.execute(query)
        elapsed = time.time() - start_time

        # 6. Compute Validation Summary
        total_rows = self.con.execute(f"SELECT count(*) FROM {output_table_name}").fetchone()[0]
        
        pos_count = 0
        neg_count = 0
        pos_rate = 0.0
        if gt_table_name:
            pos_count = self.con.execute(f"SELECT count(*) FROM {output_table_name} WHERE label = 1").fetchone()[0]
            neg_count = self.con.execute(f"SELECT count(*) FROM {output_table_name} WHERE label = 0").fetchone()[0]
            pos_rate = (pos_count / total_rows * 100.0) if total_rows > 0 else 0.0

        return {
            "output_table": output_table_name,
            "total_candidate_pairs": total_rows,
            "positive_pairs": pos_count,
            "negative_pairs": neg_count,
            "positive_rate_pct": pos_rate,
            "num_features": len(self.feature_names),
            "feature_names": self.feature_names,
            "runtime_seconds": round(elapsed, 3),
            "throughput_pairs_per_sec": round(total_rows / elapsed, 1) if elapsed > 0 else 0.0
        }

    def compute_feature_statistics(self, table_name: str = "feature_matrix") -> pd.DataFrame:
        """
        Compute descriptive stats (mean, std, min, median, max) and distribution separation
        (positive label vs negative label) for every feature.
        """
        stats_rows = []
        for feat in self.feature_names:
            q = f"""
                SELECT 
                    '{feat}' AS feature_name,
                    count(*) AS total_count,
                    count({feat}) AS non_null_count,
                    round(avg({feat}), 4) AS mean_val,
                    round(stddev({feat}), 4) AS std_val,
                    round(min({feat}), 4) AS min_val,
                    round(quantile_cont({feat}, 0.50), 4) AS median_val,
                    round(max({feat}), 4) AS max_val,
                    round(avg(CASE WHEN label = 1 THEN {feat} END), 4) AS pos_mean,
                    round(avg(CASE WHEN label = 0 THEN {feat} END), 4) AS neg_mean
                FROM {table_name};
            """
            df_feat = self.con.execute(q).df()
            stats_rows.append(df_feat)

        return pd.concat(stats_rows, ignore_index=True)
