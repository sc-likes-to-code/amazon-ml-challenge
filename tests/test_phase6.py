"""Unit tests for Phase 6 evaluation metrics, singleton edge cases, multi-match cardinality, and schema alignment."""
import pytest
import pandas as pd
import numpy as np

from src.modeling.metrics import compute_s1_entity_f05, EntityEvaluationResult
from src.features.feature_schema import get_feature_column_names, FEATURE_REGISTRY


def test_zero_entity_singleton_metric():
    """Verify official metric behavior for S1 entities with 0 ground truth matches (singletons)."""
    s1_entities_df = pd.DataFrame([
        {'s1_id': 's1_zero_1', 'cardinality_class': 'ZERO'},
        {'s1_id': 's1_zero_2', 'cardinality_class': 'ZERO'}
    ])
    gt_pairs_df = pd.DataFrame(columns=['source1_entity_id', 'matched_entity_id', 'matched_source'])
    
    # Case A: Correct empty prediction for both
    pred_pairs_empty = pd.DataFrame(columns=['s1_id', 'candidate_id', 'candidate_source'])
    res_empty = compute_s1_entity_f05(pred_pairs_empty, gt_pairs_df, s1_entities_df)
    
    assert res_empty.macro_f05 == 1.0
    assert res_empty.macro_precision == 1.0
    assert res_empty.macro_recall == 1.0
    assert res_empty.zero_f05 == 1.0
    assert res_empty.zero_false_positive_s1_count == 0

    # Case B: False positive match predicted for s1_zero_1
    pred_pairs_fp = pd.DataFrame([
        {'s1_id': 's1_zero_1', 'candidate_id': 'cand_false_1', 'candidate_source': 'S2'}
    ])
    res_fp = compute_s1_entity_f05(pred_pairs_fp, gt_pairs_df, s1_entities_df)
    
    # s1_zero_1 gets 0.0, s1_zero_2 gets 1.0 -> average = 0.5
    assert res_fp.macro_f05 == 0.5
    assert res_fp.zero_false_positive_s1_count == 1


def test_multi_match_f05_metric():
    """Verify metric calculation for entities with multiple ground truth targets (no 1-to-1 restriction)."""
    s1_entities_df = pd.DataFrame([
        {'s1_id': 's1_multi', 'cardinality_class': 'BOTH'}
    ])
    gt_pairs_df = pd.DataFrame([
        {'source1_entity_id': 's1_multi', 'matched_entity_id': 's2_m1', 'matched_source': 'S2'},
        {'source1_entity_id': 's1_multi', 'matched_entity_id': 's2_m2', 'matched_source': 'S2'},
        {'source1_entity_id': 's1_multi', 'matched_entity_id': 's3_m1', 'matched_source': 'S3'},
    ])

    # Case A: Perfect match across all 3 targets
    pred_perfect = pd.DataFrame([
        {'s1_id': 's1_multi', 'candidate_id': 's2_m1', 'candidate_source': 'S2'},
        {'s1_id': 's1_multi', 'candidate_id': 's2_m2', 'candidate_source': 'S2'},
        {'s1_id': 's1_multi', 'candidate_id': 's3_m1', 'candidate_source': 'S3'},
    ])
    res_perfect = compute_s1_entity_f05(pred_perfect, gt_pairs_df, s1_entities_df)
    assert res_perfect.macro_f05 == 1.0
    assert res_perfect.macro_precision == 1.0
    assert res_perfect.macro_recall == 1.0

    # Case B: Partial match (2 true positives out of 3 ground truth + 1 false positive)
    pred_partial = pd.DataFrame([
        {'s1_id': 's1_multi', 'candidate_id': 's2_m1', 'candidate_source': 'S2'},
        {'s1_id': 's1_multi', 'candidate_id': 's3_m1', 'candidate_source': 'S3'},
        {'s1_id': 's1_multi', 'candidate_id': 's2_wrong', 'candidate_source': 'S2'},
    ])
    res_partial = compute_s1_entity_f05(pred_partial, gt_pairs_df, s1_entities_df)
    
    expected_f05 = round(2.0 / 3.0, 5)
    assert res_partial.macro_f05 == expected_f05


def test_high_cardinality_11_matches():
    """Verify metric handles audited maximum cardinality up to 11 ground truth matches per S1."""
    s1_entities_df = pd.DataFrame([
        {'s1_id': 's1_large', 'cardinality_class': 'BOTH'}
    ])
    gt_rows = [
        {'source1_entity_id': 's1_large', 'matched_entity_id': f'target_{i}', 'matched_source': 'S2' if i % 2 == 0 else 'S3'}
        for i in range(11)
    ]
    gt_pairs_df = pd.DataFrame(gt_rows)

    pred_rows = [
        {'s1_id': 's1_large', 'candidate_id': f'target_{i}', 'candidate_source': 'S2' if i % 2 == 0 else 'S3'}
        for i in range(11)
    ]
    pred_pairs_df = pd.DataFrame(pred_rows)

    res = compute_s1_entity_f05(pred_pairs_df, gt_pairs_df, s1_entities_df)
    assert res.macro_f05 == 1.0
    assert res.total_ground_truth_matches == 11
    assert res.total_predicted_matches == 11


def test_feature_schema_alignment():
    """Verify feature registry definitions match column names."""
    feat_names = get_feature_column_names()
    assert len(feat_names) == 36
    assert len(FEATURE_REGISTRY) == 36
    assert feat_names[0] == "name_exact_raw_match"
    assert feat_names[-1] == "prov_has_hybrid_name6_digits"
