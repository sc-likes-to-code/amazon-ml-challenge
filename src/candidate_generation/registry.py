"""Registry of multi-block candidate generation configurations and rule definitions."""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class BlockRule:
    rule_id: str
    name: str
    description: str
    s1_key_sql: str
    target_key_sql: str
    filter_condition: Optional[str] = None
    max_block_size: Optional[int] = None  # Skew capping threshold
    is_hybrid: bool = False


@dataclass
class CandidateConfig:
    name: str
    description: str
    rules: List[BlockRule]
    global_max_candidates_per_s1: Optional[int] = 500  # Hard ceiling safeguard per entity
    track_provenance: bool = True


# Standard Reusable Block Rules
RULE_COMPACT_NAME = BlockRule(
    rule_id="rule_compact_name",
    name="Exact Compact Name",
    description="Exact compact alphanumeric name + country",
    s1_key_sql="country || '_' || business_name_compact",
    target_key_sql="country || '_' || business_name_compact",
    filter_condition="business_name_compact != '' AND business_name_compact IS NOT NULL"
)

RULE_NAME_PREFIX_6_CAP250 = BlockRule(
    rule_id="rule_name_prefix_6",
    name="Name Prefix 6 (Cap=250)",
    description="First 6 chars of compact name + country (capped at 250)",
    s1_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
    target_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
    filter_condition="length(business_name_compact) >= 6",
    max_block_size=250
)

RULE_NAME_PREFIX_6_CAP500 = BlockRule(
    rule_id="rule_name_prefix_6_cap500",
    name="Name Prefix 6 (Cap=500)",
    description="First 6 chars of compact name + country (capped at 500)",
    s1_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
    target_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
    filter_condition="length(business_name_compact) >= 6",
    max_block_size=500
)

RULE_ADDR_PREFIX_10_CAP100 = BlockRule(
    rule_id="rule_addr_prefix_10",
    name="Address Prefix 10 (Cap=100)",
    description="First 10 chars of compact address + country (capped at 100)",
    s1_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
    target_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
    filter_condition="length(business_address_compact) >= 10",
    max_block_size=100
)

RULE_ADDR_PREFIX_10_CAP250 = BlockRule(
    rule_id="rule_addr_prefix_10_cap250",
    name="Address Prefix 10 (Cap=250)",
    description="First 10 chars of compact address + country (capped at 250)",
    s1_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
    target_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
    filter_condition="length(business_address_compact) >= 10",
    max_block_size=250
)

RULE_ADDR_PREFIX_15 = BlockRule(
    rule_id="rule_addr_prefix_15",
    name="Address Prefix 15",
    description="First 15 chars of compact address + country (selective, uncapped)",
    s1_key_sql="country || '_' || substr(business_address_compact, 1, 15)",
    target_key_sql="country || '_' || substr(business_address_compact, 1, 15)",
    filter_condition="length(business_address_compact) >= 15"
)

RULE_ADDR_DIGITS_CAP250 = BlockRule(
    rule_id="rule_addr_digits",
    name="Address Digits (Cap=250)",
    description="Extracted address numerical digits + country (capped at 250)",
    s1_key_sql="country || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
    target_key_sql="country || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
    filter_condition="length(regexp_replace(business_address_norm, '[^0-9]', '', 'g')) >= 3",
    max_block_size=250
)

RULE_HYBRID_NAME4_ADDR6 = BlockRule(
    rule_id="rule_hybrid_name4_addr6",
    name="Hybrid Name4 + Addr6",
    description="4-char name prefix + 6-char address prefix + country",
    s1_key_sql="country || '_' || substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6)",
    target_key_sql="country || '_' || substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6)",
    filter_condition="length(business_name_compact) >= 4 AND length(business_address_compact) >= 6",
    is_hybrid=True
)

RULE_HYBRID_NAME6_DIGITS = BlockRule(
    rule_id="rule_hybrid_name6_digits",
    name="Hybrid Name6 + Digits",
    description="6-char name prefix + address numerical digits + country",
    s1_key_sql="country || '_' || substr(business_name_compact, 1, 6) || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
    target_key_sql="country || '_' || substr(business_name_compact, 1, 6) || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
    filter_condition="length(business_name_compact) >= 6 AND length(regexp_replace(business_address_norm, '[^0-9]', '', 'g')) >= 3",
    is_hybrid=True
)


# Standard Multi-Block Configuration Presets
CONFIG_A_CONSERVATIVE = CandidateConfig(
    name="config_a_conservative",
    description="Ultra-selective, low-volume candidate generation (~15-25 cands/S1)",
    rules=[
        RULE_COMPACT_NAME,
        RULE_ADDR_PREFIX_15,
        RULE_HYBRID_NAME4_ADDR6,
        RULE_HYBRID_NAME6_DIGITS
    ],
    global_max_candidates_per_s1=200
)

CONFIG_B_BALANCED = CandidateConfig(
    name="config_b_balanced",
    description="Recommended balanced multi-block configuration (~50-80 cands/S1)",
    rules=[
        RULE_COMPACT_NAME,
        RULE_NAME_PREFIX_6_CAP250,
        RULE_ADDR_PREFIX_10_CAP100,
        RULE_HYBRID_NAME4_ADDR6,
        RULE_HYBRID_NAME6_DIGITS
    ],
    global_max_candidates_per_s1=400
)

CONFIG_C_HIGH_RECALL = CandidateConfig(
    name="config_c_high_recall",
    description="High-recall multi-block configuration (~120-180 cands/S1)",
    rules=[
        RULE_COMPACT_NAME,
        RULE_NAME_PREFIX_6_CAP500,
        RULE_ADDR_PREFIX_10_CAP250,
        RULE_ADDR_DIGITS_CAP250,
        RULE_HYBRID_NAME4_ADDR6,
        RULE_HYBRID_NAME6_DIGITS
    ],
    global_max_candidates_per_s1=600
)

PRESET_CONFIGURATIONS = {
    "conservative": CONFIG_A_CONSERVATIVE,
    "balanced": CONFIG_B_BALANCED,
    "high_recall": CONFIG_C_HIGH_RECALL
}
