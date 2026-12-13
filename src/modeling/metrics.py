"""Official entity-level macro F0.5 metric implementation for Amazon ML Challenge 2026."""
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Set, Tuple, Optional
import pandas as pd
import numpy as np


@dataclass
class EntityEvaluationResult:
    macro_f05: float
    macro_precision: float
    macro_recall: float
    total_s1_entities: int
    total_predicted_matches: int
    total_ground_truth_matches: int
    pct_s1_predicted_zero: float
    
    # Breakdown by Cardinality Class
    zero_f05: float
    zero_precision: float
    zero_recall: float
    zero_s1_count: int
    zero_false_positive_s1_count: int
    
    s2_only_f05: float
    s2_only_precision: float
    s2_only_recall: float
    s2_only_s1_count: int
    
    s3_only_f05: float
    s3_only_precision: float
    s3_only_recall: float
    s3_only_s1_count: int
    
    both_f05: float
    both_precision: float
    both_recall: float
    both_s1_count: int
    
    # Breakdown by Candidate Source
    s2_pairwise_precision: float
    s2_pairwise_recall: float
    s2_pairwise_f05: float
    
    s3_pairwise_precision: float
    s3_pairwise_recall: float
    s3_pairwise_f05: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_s1_entity_f05(
    predicted_pairs_df: pd.DataFrame,
    ground_truth_pairs_df: pd.DataFrame,
    s1_entities_df: pd.DataFrame
) -> EntityEvaluationResult:
    """
    Compute official macro-averaged entity-level F0.5 metric across S1 entities.
    
    predicted_pairs_df: DataFrame with ['s1_id', 'candidate_id', 'candidate_source']
    ground_truth_pairs_df: DataFrame with ['source1_entity_id', 'matched_entity_id', 'matched_source']
    s1_entities_df: DataFrame with ['s1_id', 'cardinality_class']
    """
    # 0. Pre-filter ground truth and prediction DataFrames to relevant S1 entities
    s1_valid_set = set(s1_entities_df['s1_id'].unique())
    gt_filtered = ground_truth_pairs_df[ground_truth_pairs_df['source1_entity_id'].isin(s1_valid_set)]
    
    # 1. Build Ground Truth lookup map: s1_id -> set of (cand_id, cand_source)
    gt_map: Dict[str, Set[Tuple[str, str]]] = {s1_id: set() for s1_id in s1_valid_set}
    if not gt_filtered.empty:
        for s1, cand_id, cand_src in zip(gt_filtered['source1_entity_id'], gt_filtered['matched_entity_id'], gt_filtered['matched_source']):
            gt_map[str(s1)].add((str(cand_id), str(cand_src)))

    # 2. Build Prediction lookup map: s1_id -> set of (cand_id, cand_source)
    pred_map: Dict[str, Set[Tuple[str, str]]] = {s1_id: set() for s1_id in s1_valid_set}
    if not predicted_pairs_df.empty:
        pred_filtered = predicted_pairs_df[predicted_pairs_df['s1_id'].isin(s1_valid_set)]
        for s1, cand_id, cand_src in zip(pred_filtered['s1_id'], pred_filtered['candidate_id'], pred_filtered['candidate_source']):
            pred_map[str(s1)].add((str(cand_id), str(cand_src)))


    # 3. Compute per-entity metrics
    records = []
    card_map = dict(zip(s1_entities_df['s1_id'], s1_entities_df['cardinality_class']))

    for s1_id, gt_set in gt_map.items():
        pred_set = pred_map.get(s1_id, set())
        card_class = card_map.get(s1_id, 'BOTH')
        
        gt_len = len(gt_set)
        pred_len = len(pred_set)

        if gt_len == 0:
            # ZERO entity
            if pred_len == 0:
                p, r, f05 = 1.0, 1.0, 1.0
            else:
                p, r, f05 = 0.0, 0.0, 0.0
        else:
            # Non-zero entity
            if pred_len == 0:
                p, r, f05 = 0.0, 0.0, 0.0
            else:
                tp = len(pred_set.intersection(gt_set))
                p = tp / pred_len
                r = tp / gt_len
                if (0.25 * p + r) > 0:
                    f05 = (1.25 * p * r) / (0.25 * p + r)
                else:
                    f05 = 0.0

        records.append({
            's1_id': s1_id,
            'cardinality_class': card_class,
            'precision': p,
            'recall': r,
            'f05': f05,
            'gt_count': gt_len,
            'pred_count': pred_len
        })

    eval_df = pd.DataFrame(records)

    # 4. Global Macro Metrics
    macro_f05 = float(eval_df['f05'].mean())
    macro_p = float(eval_df['precision'].mean())
    macro_r = float(eval_df['recall'].mean())
    tot_pred = int(eval_df['pred_count'].sum())
    tot_gt = int(eval_df['gt_count'].sum())
    pct_pred_zero = float((eval_df['pred_count'] == 0).mean() * 100.0)

    # 5. Cardinality Class Sub-metrics
    card_metrics = {}
    for c_cls in ['ZERO', 'S2_ONLY', 'S3_ONLY', 'BOTH']:
        sub = eval_df[eval_df['cardinality_class'] == c_cls]
        if not sub.empty:
            card_metrics[c_cls] = {
                'f05': float(sub['f05'].mean()),
                'p': float(sub['precision'].mean()),
                'r': float(sub['recall'].mean()),
                'count': len(sub),
                'fp_count': int((sub['pred_count'] > 0).sum()) if c_cls == 'ZERO' else 0
            }
        else:
            card_metrics[c_cls] = {'f05': 0.0, 'p': 0.0, 'r': 0.0, 'count': 0, 'fp_count': 0}

    # 6. Source-Specific Pairwise Metrics
    def compute_source_pairwise(src_name: str) -> Tuple[float, float, float]:
        sub_gt = gt_filtered[gt_filtered['matched_source'] == src_name]
        sub_pred = predicted_pairs_df[predicted_pairs_df['candidate_source'] == src_name] if not predicted_pairs_df.empty else pd.DataFrame()
        
        gt_pairs = set(zip(sub_gt['source1_entity_id'], sub_gt['matched_entity_id']))
        pred_pairs = set(zip(sub_pred['s1_id'], sub_pred['candidate_id'])) if not sub_pred.empty else set()
        
        tp = len(gt_pairs.intersection(pred_pairs))
        p = (tp / len(pred_pairs)) if len(pred_pairs) > 0 else 0.0
        r = (tp / len(gt_pairs)) if len(gt_pairs) > 0 else 0.0
        f05 = ((1.25 * p * r) / (0.25 * p + r)) if (0.25 * p + r) > 0 else 0.0
        return float(p), float(r), float(f05)


    s2_p, s2_r, s2_f05 = compute_source_pairwise('S2')
    s3_p, s3_r, s3_f05 = compute_source_pairwise('S3')

    return EntityEvaluationResult(
        macro_f05=round(macro_f05, 5),
        macro_precision=round(macro_p, 5),
        macro_recall=round(macro_r, 5),
        total_s1_entities=len(eval_df),
        total_predicted_matches=tot_pred,
        total_ground_truth_matches=tot_gt,
        pct_s1_predicted_zero=round(pct_pred_zero, 2),
        
        zero_f05=round(card_metrics['ZERO']['f05'], 5),
        zero_precision=round(card_metrics['ZERO']['p'], 5),
        zero_recall=round(card_metrics['ZERO']['r'], 5),
        zero_s1_count=card_metrics['ZERO']['count'],
        zero_false_positive_s1_count=card_metrics['ZERO']['fp_count'],
        
        s2_only_f05=round(card_metrics['S2_ONLY']['f05'], 5),
        s2_only_precision=round(card_metrics['S2_ONLY']['p'], 5),
        s2_only_recall=round(card_metrics['S2_ONLY']['r'], 5),
        s2_only_s1_count=card_metrics['S2_ONLY']['count'],
        
        s3_only_f05=round(card_metrics['S3_ONLY']['f05'], 5),
        s3_only_precision=round(card_metrics['S3_ONLY']['p'], 5),
        s3_only_recall=round(card_metrics['S3_ONLY']['r'], 5),
        s3_only_s1_count=card_metrics['S3_ONLY']['count'],
        
        both_f05=round(card_metrics['BOTH']['f05'], 5),
        both_precision=round(card_metrics['BOTH']['p'], 5),
        both_recall=round(card_metrics['BOTH']['r'], 5),
        both_s1_count=card_metrics['BOTH']['count'],
        
        s2_pairwise_precision=round(s2_p, 5),
        s2_pairwise_recall=round(s2_r, 5),
        s2_pairwise_f05=round(s2_f05, 5),
        
        s3_pairwise_precision=round(s3_p, 5),
        s3_pairwise_recall=round(s3_r, 5),
        s3_pairwise_f05=round(s3_f05, 5)
    )
