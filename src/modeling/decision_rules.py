"""Decision calibration, threshold search, and post-processing selection rules."""
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

from src.modeling.metrics import compute_s1_entity_f05, EntityEvaluationResult


class DecisionRuleOptimizer:
    """
    Optimizes classification decision thresholds (Global vs Source-Specific)
    to maximize macro-averaged S1-entity F0.5.
    """
    def __init__(
        self,
        candidate_val_df: pd.DataFrame,
        probabilities: np.ndarray,
        ground_truth_df: pd.DataFrame,
        s1_entities_df: pd.DataFrame
    ):
        self.val_df = candidate_val_df.copy()
        self.val_df['match_prob'] = probabilities
        self.gt_df = ground_truth_df
        self.s1_df = s1_entities_df

    def evaluate_global_threshold(self, threshold: float) -> EntityEvaluationResult:
        """Evaluate a single global probability threshold."""
        pred_pairs = self.val_df[self.val_df['match_prob'] >= threshold][['s1_id', 'candidate_id', 'candidate_source']]
        return compute_s1_entity_f05(pred_pairs, self.gt_df, self.s1_df)

    def search_global_threshold(
        self,
        threshold_grid: List[float] = [0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    ) -> pd.DataFrame:
        """Search across global threshold candidates."""
        results = []
        for th in threshold_grid:
            eval_res = self.evaluate_global_threshold(th)
            results.append({
                'threshold': round(th, 3),
                'macro_f05': eval_res.macro_f05,
                'macro_precision': eval_res.macro_precision,
                'macro_recall': eval_res.macro_recall,
                'total_predicted_matches': eval_res.total_predicted_matches,
                'pct_s1_predicted_zero': eval_res.pct_s1_predicted_zero,
                'zero_f05': eval_res.zero_f05,
                's2_only_f05': eval_res.s2_only_f05,
                's3_only_f05': eval_res.s3_only_f05,
                'both_f05': eval_res.both_f05
            })
        return pd.DataFrame(results)

    def search_source_specific_thresholds(
        self,
        s2_grid: List[float] = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
        s3_grid: List[float] = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    ) -> pd.DataFrame:
        """Grid search over independent (threshold_S2, threshold_S3) pairs."""
        results = []
        for th_s2 in s2_grid:
            for th_s3 in s3_grid:
                mask = (
                    ((self.val_df['candidate_source'] == 'S2') & (self.val_df['match_prob'] >= th_s2)) |
                    ((self.val_df['candidate_source'] == 'S3') & (self.val_df['match_prob'] >= th_s3))
                )
                pred_pairs = self.val_df[mask][['s1_id', 'candidate_id', 'candidate_source']]
                eval_res = compute_s1_entity_f05(pred_pairs, self.gt_df, self.s1_df)
                results.append({
                    'th_s2': round(th_s2, 3),
                    'th_s3': round(th_s3, 3),
                    'macro_f05': eval_res.macro_f05,
                    'macro_precision': eval_res.macro_precision,
                    'macro_recall': eval_res.macro_recall,
                    'total_predicted_matches': eval_res.total_predicted_matches,
                    'zero_f05': eval_res.zero_f05,
                    'both_f05': eval_res.both_f05
                })
        return pd.DataFrame(results).sort_values(by='macro_f05', ascending=False)
