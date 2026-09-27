"""Error diagnostics and false positive / false negative inspection for entity resolution."""
from typing import Dict, Any, List
import pandas as pd
import duckdb


class MatchingErrorAnalyzer:
    """
    Extracts, categorizes, and profiles prediction error modes (False Positives & False Negatives).
    """
    def __init__(
        self,
        val_df: pd.DataFrame,
        probabilities: pd.Series,
        threshold: float,
        con: duckdb.DuckDBPyConnection
    ):
        self.val_df = val_df.copy()
        self.val_df['match_prob'] = probabilities
        self.val_df['predicted_match'] = (self.val_df['match_prob'] >= threshold).astype(int)
        self.con = con

    def extract_error_subsets(self) -> Dict[str, pd.DataFrame]:
        """Classify candidate pairs into TP, FP, TN, and FN."""
        df = self.val_df
        tp_df = df[(df['label'] == 1) & (df['predicted_match'] == 1)]
        fp_df = df[(df['label'] == 0) & (df['predicted_match'] == 1)]
        tn_df = df[(df['label'] == 0) & (df['predicted_match'] == 0)]
        fn_df = df[(df['label'] == 1) & (df['predicted_match'] == 0)]

        return {
            'true_positives': tp_df,
            'false_positives': fp_df,
            'true_negatives': tn_df,
            'false_negatives': fn_df
        }

    def summarize_error_patterns(self, top_k: int = 5) -> Dict[str, Any]:
        """Summarize key characteristics of false positives and false negatives."""
        errors = self.extract_error_subsets()
        fp = errors['false_positives']
        fn = errors['false_negatives']

        # FP error modes
        fp_high_name_sim = len(fp[fp['name_jaro_winkler_norm'] >= 0.90]) if not fp.empty else 0
        fp_diff_addr = len(fp[fp['addr_jaro_winkler_compact'] < 0.50]) if not fp.empty else 0
        fp_single_rule = len(fp[fp['prov_rule_count'] == 1]) if not fp.empty else 0

        # FN error modes
        fn_low_name_sim = len(fn[fn['name_jaro_winkler_norm'] < 0.70]) if not fn.empty else 0
        fn_missing_addr = len(fn[fn['addr_is_cand_missing'] == 1.0]) if not fn.empty else 0

        return {
            'total_false_positives': len(fp),
            'total_false_negatives': len(fn),
            'fp_high_name_low_addr_count': fp_diff_addr,
            'fp_single_rule_provenance_count': fp_single_rule,
            'fn_lexically_divergent_name_count': fn_low_name_sim,
            'fn_missing_address_count': fn_missing_addr
        }
