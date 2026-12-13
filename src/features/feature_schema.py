"""Feature definitions, schemas, and typed metadata for Phase 4 pairwise feature engineering."""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional


class FeatureCategory(Enum):
    NAME = "name"
    ADDRESS = "address"
    METADATA = "metadata"
    PROVENANCE = "provenance"


@dataclass
class FeatureDefinition:
    name: str
    category: FeatureCategory
    dtype: str  # 'FLOAT', 'INTEGER', 'BOOLEAN'
    description: str
    fill_value: Any
    sql_expression: str


FEATURE_REGISTRY: List[FeatureDefinition] = [
    # -------------------------------------------------------------
    # 1. NAME FEATURES
    # -------------------------------------------------------------
    FeatureDefinition(
        name="name_exact_raw_match",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Exact equality of raw business names",
        fill_value=0.0,
        sql_expression="CASE WHEN s1_raw_name = cand_raw_name THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="name_exact_norm_match",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Exact equality of normalized business names",
        fill_value=0.0,
        sql_expression="CASE WHEN s1_name_norm = cand_name_norm AND s1_name_norm != '' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="name_exact_compact_match",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Exact equality of alphanumeric compact business names",
        fill_value=0.0,
        sql_expression="CASE WHEN s1_name_compact = cand_name_compact AND s1_name_compact != '' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="name_jaro_winkler_norm",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Jaro-Winkler similarity on normalized business names",
        fill_value=0.0,
        sql_expression="COALESCE(jaro_winkler_similarity(s1_name_norm, cand_name_norm), 0.0)"
    ),
    FeatureDefinition(
        name="name_jaro_winkler_compact",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Jaro-Winkler similarity on compact business names",
        fill_value=0.0,
        sql_expression="COALESCE(jaro_winkler_similarity(s1_name_compact, cand_name_compact), 0.0)"
    ),
    FeatureDefinition(
        name="name_levenshtein_norm",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Levenshtein distance on normalized business names",
        fill_value=999.0,
        sql_expression="COALESCE(levenshtein(s1_name_norm, cand_name_norm), 999.0)"
    ),
    FeatureDefinition(
        name="name_norm_levenshtein_ratio",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Normalized Levenshtein similarity ratio on compact names (1 - dist / max_len)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN greatest(length(s1_name_compact), length(cand_name_compact)) = 0 THEN 0.0
                ELSE greatest(0.0, 1.0 - (levenshtein(s1_name_compact, cand_name_compact) * 1.0 / greatest(length(s1_name_compact), length(cand_name_compact))))
            END
        """
    ),
    FeatureDefinition(
        name="name_char_len_diff",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Absolute difference in compact name character length",
        fill_value=999.0,
        sql_expression="abs(length(s1_name_compact) - length(cand_name_compact))"
    ),
    FeatureDefinition(
        name="name_char_len_ratio",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Ratio of shorter to longer compact name character length",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN greatest(length(s1_name_compact), length(cand_name_compact)) = 0 THEN 0.0
                ELSE least(length(s1_name_compact), length(cand_name_compact)) * 1.0 / greatest(length(s1_name_compact), length(cand_name_compact))
            END
        """
    ),
    FeatureDefinition(
        name="name_prefix_4_match",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Equality of first 4 characters of compact name",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(s1_name_compact) >= 4 AND length(cand_name_compact) >= 4 
                     AND substr(s1_name_compact, 1, 4) = substr(cand_name_compact, 1, 4) THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="name_prefix_6_match",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Equality of first 6 characters of compact name",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(s1_name_compact) >= 6 AND length(cand_name_compact) >= 6 
                     AND substr(s1_name_compact, 1, 6) = substr(cand_name_compact, 1, 6) THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="name_token_jaccard",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Token Jaccard similarity of whitespace-separated normalized name words",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN len(list_distinct(string_split(trim(s1_name_norm), ' '))) = 0 
                  OR len(list_distinct(string_split(trim(cand_name_norm), ' '))) = 0 THEN 0.0
                ELSE 
                    len(list_intersect(
                        list_filter(list_distinct(string_split(trim(s1_name_norm), ' ')), x -> x != ''),
                        list_filter(list_distinct(string_split(trim(cand_name_norm), ' ')), x -> x != '')
                    )) * 1.0 / 
                    nullif(len(list_distinct(list_concat(
                        list_filter(string_split(trim(s1_name_norm), ' '), x -> x != ''),
                        list_filter(string_split(trim(cand_name_norm), ' '), x -> x != '')
                    ))), 0)
            END
        """
    ),
    FeatureDefinition(
        name="name_token_containment",
        category=FeatureCategory.NAME,
        dtype="FLOAT",
        description="Token containment: intersection size / min(s1_tokens, cand_tokens)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN least(
                    len(list_filter(list_distinct(string_split(trim(s1_name_norm), ' ')), x -> x != '')),
                    len(list_filter(list_distinct(string_split(trim(cand_name_norm), ' ')), x -> x != ''))
                ) = 0 THEN 0.0
                ELSE 
                    len(list_intersect(
                        list_filter(list_distinct(string_split(trim(s1_name_norm), ' ')), x -> x != ''),
                        list_filter(list_distinct(string_split(trim(cand_name_norm), ' ')), x -> x != '')
                    )) * 1.0 / 
                    least(
                        len(list_filter(list_distinct(string_split(trim(s1_name_norm), ' ')), x -> x != '')),
                        len(list_filter(list_distinct(string_split(trim(cand_name_norm), ' ')), x -> x != ''))
                    )
            END
        """
    ),

    # -------------------------------------------------------------
    # 2. ADDRESS FEATURES
    # -------------------------------------------------------------
    FeatureDefinition(
        name="addr_is_s1_missing",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Flag indicating whether S1 business address is missing/empty",
        fill_value=1.0,
        sql_expression="CASE WHEN s1_addr_compact IS NULL OR s1_addr_compact = '' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="addr_is_cand_missing",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Flag indicating whether candidate business address is missing/empty",
        fill_value=1.0,
        sql_expression="CASE WHEN cand_addr_compact IS NULL OR cand_addr_compact = '' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="addr_both_present",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Flag indicating both S1 and candidate have non-empty addresses",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN s1_addr_compact IS NOT NULL AND s1_addr_compact != '' 
                 AND cand_addr_compact IS NOT NULL AND cand_addr_compact != '' THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_exact_norm_match",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Exact equality of normalized addresses (0 if either missing)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN s1_addr_norm IS NOT NULL AND s1_addr_norm != '' 
                 AND s1_addr_norm = cand_addr_norm THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_exact_compact_match",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Exact equality of alphanumeric compact addresses (0 if either missing)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN s1_addr_compact IS NOT NULL AND s1_addr_compact != '' 
                 AND s1_addr_compact = cand_addr_compact THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_jaro_winkler_compact",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Jaro-Winkler similarity on compact address strings (0.0 if missing)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN s1_addr_compact IS NOT NULL AND s1_addr_compact != '' 
                 AND cand_addr_compact IS NOT NULL AND cand_addr_compact != '' 
                THEN jaro_winkler_similarity(s1_addr_compact, cand_addr_compact) 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_prefix_10_match",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Equality of first 10 characters of compact address",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(COALESCE(s1_addr_compact, '')) >= 10 
                 AND length(COALESCE(cand_addr_compact, '')) >= 10 
                 AND substr(s1_addr_compact, 1, 10) = substr(cand_addr_compact, 1, 10) THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_prefix_15_match",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Equality of first 15 characters of compact address",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(COALESCE(s1_addr_compact, '')) >= 15 
                 AND length(COALESCE(cand_addr_compact, '')) >= 15 
                 AND substr(s1_addr_compact, 1, 15) = substr(cand_addr_compact, 1, 15) THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_token_jaccard",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Token Jaccard similarity of address words (0 if missing)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN s1_addr_norm IS NULL OR cand_addr_norm IS NULL 
                  OR len(list_distinct(string_split(trim(s1_addr_norm), ' '))) = 0 
                  OR len(list_distinct(string_split(trim(cand_addr_norm), ' '))) = 0 THEN 0.0
                ELSE 
                    len(list_intersect(
                        list_filter(list_distinct(string_split(trim(s1_addr_norm), ' ')), x -> x != ''),
                        list_filter(list_distinct(string_split(trim(cand_addr_norm), ' ')), x -> x != '')
                    )) * 1.0 / 
                    nullif(len(list_distinct(list_concat(
                        list_filter(string_split(trim(s1_addr_norm), ' '), x -> x != ''),
                        list_filter(string_split(trim(cand_addr_norm), ' '), x -> x != '')
                    ))), 0)
            END
        """
    ),
    FeatureDefinition(
        name="addr_digits_exact_match",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Exact equality of extracted numerical digit sequences (length >= 3)",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(regexp_replace(COALESCE(s1_addr_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 AND regexp_replace(COALESCE(s1_addr_norm, ''), '[^0-9]', '', 'g') = 
                     regexp_replace(COALESCE(cand_addr_norm, ''), '[^0-9]', '', 'g') THEN 1.0 
                ELSE 0.0 
            END
        """
    ),
    FeatureDefinition(
        name="addr_digits_jaccard",
        category=FeatureCategory.ADDRESS,
        dtype="FLOAT",
        description="Jaccard similarity of extracted individual numerical digits",
        fill_value=0.0,
        sql_expression="""
            CASE 
                WHEN length(regexp_replace(COALESCE(s1_addr_norm, ''), '[^0-9]', '', 'g')) = 0 
                  OR length(regexp_replace(COALESCE(cand_addr_norm, ''), '[^0-9]', '', 'g')) = 0 THEN 0.0
                ELSE 
                    len(list_intersect(
                        list_distinct(string_split(regexp_replace(s1_addr_norm, '[^0-9]', '', 'g'), '')),
                        list_distinct(string_split(regexp_replace(cand_addr_norm, '[^0-9]', '', 'g'), ''))
                    )) * 1.0 / 
                    len(list_distinct(list_concat(
                        string_split(regexp_replace(s1_addr_norm, '[^0-9]', '', 'g'), ''),
                        string_split(regexp_replace(cand_addr_norm, '[^0-9]', '', 'g'), '')
                    )))
            END
        """
    ),

    # -------------------------------------------------------------
    # 3. METADATA & COMPOSITE FEATURES
    # -------------------------------------------------------------
    FeatureDefinition(
        name="meta_is_s2",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Indicator whether candidate originates from Source 2",
        fill_value=0.0,
        sql_expression="CASE WHEN candidate_source = 'S2' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="meta_is_s3",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Indicator whether candidate originates from Source 3",
        fill_value=0.0,
        sql_expression="CASE WHEN candidate_source = 'S3' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="meta_s1_name_len",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Character length of S1 compact name",
        fill_value=0.0,
        sql_expression="length(s1_name_compact) * 1.0"
    ),
    FeatureDefinition(
        name="meta_cand_name_len",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Character length of candidate compact name",
        fill_value=0.0,
        sql_expression="length(cand_name_compact) * 1.0"
    ),
    FeatureDefinition(
        name="meta_s1_addr_len",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Character length of S1 compact address",
        fill_value=0.0,
        sql_expression="length(COALESCE(s1_addr_compact, '')) * 1.0"
    ),
    FeatureDefinition(
        name="meta_cand_addr_len",
        category=FeatureCategory.METADATA,
        dtype="FLOAT",
        description="Character length of candidate compact address",
        fill_value=0.0,
        sql_expression="length(COALESCE(cand_addr_compact, '')) * 1.0"
    ),

    # -------------------------------------------------------------
    # 4. PROVENANCE FEATURES (BLOCKING RULES)
    # -------------------------------------------------------------
    FeatureDefinition(
        name="prov_rule_count",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Total number of distinct blocking rules that generated this candidate pair",
        fill_value=1.0,
        sql_expression="rule_count * 1.0"
    ),
    FeatureDefinition(
        name="prov_has_compact_name",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Flag indicating exact compact name rule fired",
        fill_value=0.0,
        sql_expression="CASE WHEN matched_rules LIKE '%rule_compact_name%' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="prov_has_name_prefix_6",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Flag indicating name prefix 6 rule fired",
        fill_value=0.0,
        sql_expression="CASE WHEN matched_rules LIKE '%rule_name_prefix_6%' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="prov_has_addr_prefix_10",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Flag indicating address prefix 10 rule fired",
        fill_value=0.0,
        sql_expression="CASE WHEN matched_rules LIKE '%rule_addr_prefix_10%' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="prov_has_hybrid_name4_addr6",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Flag indicating hybrid name4 + addr6 rule fired",
        fill_value=0.0,
        sql_expression="CASE WHEN matched_rules LIKE '%rule_hybrid_name4_addr6%' THEN 1.0 ELSE 0.0 END"
    ),
    FeatureDefinition(
        name="prov_has_hybrid_name6_digits",
        category=FeatureCategory.PROVENANCE,
        dtype="FLOAT",
        description="Flag indicating hybrid name6 + digits rule fired",
        fill_value=0.0,
        sql_expression="CASE WHEN matched_rules LIKE '%rule_hybrid_name6_digits%' THEN 1.0 ELSE 0.0 END"
    )
]


def get_feature_column_names() -> List[str]:
    """Return ordered list of feature column names."""
    return [f.name for f in FEATURE_REGISTRY]


def get_feature_definitions_by_category() -> Dict[FeatureCategory, List[FeatureDefinition]]:
    """Group feature definitions by category."""
    grouped = {}
    for cat in FeatureCategory:
        grouped[cat] = [f for f in FEATURE_REGISTRY if f.category == cat]
    return grouped
