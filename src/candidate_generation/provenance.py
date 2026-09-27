"""Candidate provenance tracking and rule match encoding."""
from typing import List, Dict, Any


def get_provenance_aggregation_sql(rule_ids: List[str]) -> str:
    """
    Generate SQL aggregation expression to summarize rule provenance for each candidate pair.
    """
    indicator_sqls = []
    for r_id in rule_ids:
        indicator_sqls.append(f"max(CASE WHEN rule_id = '{r_id}' THEN 1 ELSE 0 END) AS has_{r_id}")
        
    indicators_str = ",\n        ".join(indicator_sqls)
    
    return f"""
        s1_id,
        candidate_id,
        candidate_source,
        count(DISTINCT rule_id) AS rule_count,
        string_agg(DISTINCT rule_id, ',' ORDER BY rule_id) AS matched_rules,
        {indicators_str}
    """
