"""Blocking key definitions and SQL generator expressions."""
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class BlockingStrategy:
    name: str
    description: str
    key_category: str  # 'country', 'name', 'address', 'hybrid', 'ngram'
    s1_key_sql: str
    target_key_sql: str
    filter_condition: Optional[str] = None
    default_max_block_size: Optional[int] = None


# Registry of individual blocking strategies to evaluate
BLOCKING_STRATEGIES: List[BlockingStrategy] = [
    # Block A: Country Blocking Baseline
    BlockingStrategy(
        name="block_a_country",
        description="Foundational country partition (S1.country = S2/3.country)",
        key_category="country",
        s1_key_sql="country",
        target_key_sql="country"
    ),
    
    # Block B: Exact Normalized Name
    BlockingStrategy(
        name="block_b_exact_name_norm",
        description="Exact normalized name + country",
        key_category="name",
        s1_key_sql="country || '_' || business_name_norm",
        target_key_sql="country || '_' || business_name_norm",
        filter_condition="business_name_norm != '' AND business_name_norm IS NOT NULL"
    ),
    
    # Block C: Compact Name
    BlockingStrategy(
        name="block_c_compact_name",
        description="Exact compact alphanumeric name + country (whitespace/punctuation removed)",
        key_category="name",
        s1_key_sql="country || '_' || business_name_compact",
        target_key_sql="country || '_' || business_name_compact",
        filter_condition="business_name_compact != '' AND business_name_compact IS NOT NULL"
    ),
    
    # Block D1: Name Compact Prefix (Length 4)
    BlockingStrategy(
        name="block_d1_name_prefix_4",
        description="First 4 characters of compact name + country",
        key_category="name",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 4)",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 4)",
        filter_condition="length(business_name_compact) >= 4"
    ),
    
    # Block D2: Name Compact Prefix (Length 6)
    BlockingStrategy(
        name="block_d2_name_prefix_6",
        description="First 6 characters of compact name + country",
        key_category="name",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 6)",
        filter_condition="length(business_name_compact) >= 6"
    ),

    # Block D3: Name Compact Prefix (Length 8)
    BlockingStrategy(
        name="block_d3_name_prefix_8",
        description="First 8 characters of compact name + country",
        key_category="name",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 8)",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 8)",
        filter_condition="length(business_name_compact) >= 8"
    ),
    
    # Block D4: First Token of Normalized Name
    BlockingStrategy(
        name="block_d4_name_first_token",
        description="First word token (min length 3) + country",
        key_category="name",
        s1_key_sql="country || '_' || split_part(business_name_norm, ' ', 1)",
        target_key_sql="country || '_' || split_part(business_name_norm, ' ', 1)",
        filter_condition="length(split_part(business_name_norm, ' ', 1)) >= 3"
    ),
    
    # Block E1: Address Compact Prefix (Length 10)
    BlockingStrategy(
        name="block_e1_addr_prefix_10",
        description="First 10 characters of compact address + country",
        key_category="address",
        s1_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
        target_key_sql="country || '_' || substr(business_address_compact, 1, 10)",
        filter_condition="length(business_address_compact) >= 10"
    ),
    
    # Block E2: Address Compact Prefix (Length 15)
    BlockingStrategy(
        name="block_e2_addr_prefix_15",
        description="First 15 characters of compact address + country",
        key_category="address",
        s1_key_sql="country || '_' || substr(business_address_compact, 1, 15)",
        target_key_sql="country || '_' || substr(business_address_compact, 1, 15)",
        filter_condition="length(business_address_compact) >= 15"
    ),
    
    # Block E3: Address Digit Signature
    BlockingStrategy(
        name="block_e3_addr_digits",
        description="Extracted digits from address (min length 3) + country",
        key_category="address",
        s1_key_sql="country || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
        target_key_sql="country || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
        filter_condition="length(regexp_replace(business_address_norm, '[^0-9]', '', 'g')) >= 3"
    ),
    
    # Block F1: Hybrid Name Prefix (4) + Address Prefix (6)
    BlockingStrategy(
        name="block_f1_name_pref4_addr_pref6",
        description="Name prefix 4 + Address prefix 6 + country",
        key_category="hybrid",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6)",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6)",
        filter_condition="length(business_name_compact) >= 4 AND length(business_address_compact) >= 6"
    ),
    
    # Block F2: Hybrid Name Prefix 6 + Address Digits
    BlockingStrategy(
        name="block_f2_name_pref6_addr_digits",
        description="Name prefix 6 + Address digits + country",
        key_category="hybrid",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 6) || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 6) || '_' || regexp_replace(business_address_norm, '[^0-9]', '', 'g')",
        filter_condition="length(business_name_compact) >= 6 AND length(regexp_replace(business_address_norm, '[^0-9]', '', 'g')) >= 3"
    ),
    
    # Block G1: Character 3-gram Prefix (Capped at 1000 to prevent Cartesian explosion)
    BlockingStrategy(
        name="block_g1_name_3gram_prefix",
        description="First 3 characters of compact name + country (capped at max 1000 records/block)",
        key_category="ngram",
        s1_key_sql="country || '_' || substr(business_name_compact, 1, 3)",
        target_key_sql="country || '_' || substr(business_name_compact, 1, 3)",
        filter_condition="length(business_name_compact) >= 3",
        default_max_block_size=1000
    ),
]
