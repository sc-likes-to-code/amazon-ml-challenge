"""Quality control safeguards and candidate validation checks."""
from typing import Dict, Any, Tuple
import duckdb
import pandas as pd


class CandidateSafeguards:
    def __init__(self, con: duckdb.DuckDBPyConnection):
        self.con = con

    def verify_quality_control(self, candidate_table_name: str = "candidates") -> Dict[str, Any]:
        """
        Run automated quality control assertions on generated candidate pairs.
        Returns a dictionary of check outcomes.
        """
        # 1. Duplicate check on (s1_id, candidate_source, candidate_id)
        dup_count = self.con.execute(f"""
            SELECT count(*) - count(DISTINCT (s1_id, candidate_source, candidate_id)) 
            FROM {candidate_table_name};
        """).fetchone()[0]

        # 2. Cross-country check
        cross_country_count = self.con.execute(f"""
            SELECT count(*)
            FROM {candidate_table_name} c
            JOIN s1 ON c.s1_id = s1.entity_id
            JOIN (
                SELECT entity_id, country FROM s2
                UNION ALL
                SELECT entity_id, country FROM s3
            ) targets ON c.candidate_id = targets.entity_id
            WHERE s1.country != targets.country;
        """).fetchone()[0]

        # 3. Source consistency check (S2- IDs have candidate_source='S2', S3- IDs have 'S3')
        mismatched_sources = self.con.execute(f"""
            SELECT count(*)
            FROM {candidate_table_name}
            WHERE (candidate_source = 'S2' AND candidate_id NOT LIKE 'S2-%')
               OR (candidate_source = 'S3' AND candidate_id NOT LIKE 'S3-%');
        """).fetchone()[0]

        # 4. Total candidates count
        total_candidates = self.con.execute(f"SELECT count(*) FROM {candidate_table_name}").fetchone()[0]
        unique_s1_count = self.con.execute(f"SELECT count(DISTINCT s1_id) FROM {candidate_table_name}").fetchone()[0]

        all_passed = (dup_count == 0) and (cross_country_count == 0) and (mismatched_sources == 0)

        return {
            "all_checks_passed": bool(all_passed),
            "duplicate_pairs_count": int(dup_count),
            "cross_country_pairs_count": int(cross_country_count),
            "mismatched_source_count": int(mismatched_sources),
            "total_candidates_generated": int(total_candidates),
            "s1_entities_with_candidates": int(unique_s1_count)
        }
