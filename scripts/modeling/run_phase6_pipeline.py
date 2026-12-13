"""Phase 6: Matching Model Training, Evaluation, Model Comparison, Threshold Sweep, and Error Analysis.

Usage:
    python experiments/run_phase6_pipeline.py [--smoke-test]
"""
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duckdb
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import lightgbm as lgb
import xgboost as xgb

from src.config import (
    DERIVED_S1_PATH,
    DERIVED_S2_PATH,
    DERIVED_S3_PATH,
    GT_PAIRS_PARQUET,
    MODELS_DIR,
    MODELING_RESULTS_DIR as RESULTS_DIR,
    BASELINE_MODEL_PATH,
    PHASE6_MODEL_PATH
)
from src.features.validation_split import create_entity_split_view
from src.features.feature_pipeline import PairwiseFeaturePipeline
from src.features.feature_schema import get_feature_column_names
from src.modeling.trainer import EntityMatchingModelTrainer
from src.modeling.metrics import compute_s1_entity_f05, EntityEvaluationResult
from src.modeling.decision_rules import DecisionRuleOptimizer
from src.modeling.error_analysis import MatchingErrorAnalyzer


def parse_args():
    parser = argparse.ArgumentParser(description="Run Phase 6 Modeling Experiments")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast smoke test with 2,000 S1 entities")
    return parser.parse_args()


def generate_candidate_pairs(con: duckdb.DuckDBPyConnection) -> int:
    """Generate multi-block candidate pairs for S1 entities using optimized hash joins."""
    print("Generating candidate pairs via optimized multi-blocking hash joins...")
    start_time = time.time()
    
    con.execute("""
        CREATE OR REPLACE TEMP TABLE s1_prepared AS
        SELECT 
            *,
            CASE WHEN business_name_compact IS NOT NULL AND business_name_compact != '' THEN business_name_compact END AS key_compact_name,
            CASE WHEN length(business_name_compact) >= 6 THEN substr(business_name_compact, 1, 6) END AS key_name_p6,
            CASE WHEN length(COALESCE(business_address_compact, '')) >= 10 THEN substr(business_address_compact, 1, 10) END AS key_addr_p10,
            CASE WHEN length(business_name_compact) >= 4 AND length(COALESCE(business_address_compact, '')) >= 6 
                 THEN substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6) END AS key_hybrid_name4_addr6,
            CASE WHEN length(business_name_compact) >= 6 AND length(regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 THEN substr(business_name_compact, 1, 6) || '_' || regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g') END AS key_hybrid_name6_digits
        FROM s1;
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE target_prepared AS
        SELECT 
            entity_id,
            'S2' AS source,
            business_name,
            business_name_norm,
            business_name_compact,
            business_address,
            business_address_norm,
            business_address_compact,
            country,
            CASE WHEN business_name_compact IS NOT NULL AND business_name_compact != '' THEN business_name_compact END AS key_compact_name,
            CASE WHEN length(business_name_compact) >= 6 THEN substr(business_name_compact, 1, 6) END AS key_name_p6,
            CASE WHEN length(COALESCE(business_address_compact, '')) >= 10 THEN substr(business_address_compact, 1, 10) END AS key_addr_p10,
            CASE WHEN length(business_name_compact) >= 4 AND length(COALESCE(business_address_compact, '')) >= 6 
                 THEN substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6) END AS key_hybrid_name4_addr6,
            CASE WHEN length(business_name_compact) >= 6 AND length(regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 THEN substr(business_name_compact, 1, 6) || '_' || regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g') END AS key_hybrid_name6_digits
        FROM s2
        UNION ALL
        SELECT 
            entity_id,
            'S3' AS source,
            business_name,
            business_name_norm,
            business_name_compact,
            business_address,
            business_address_norm,
            business_address_compact,
            country,
            CASE WHEN business_name_compact IS NOT NULL AND business_name_compact != '' THEN business_name_compact END AS key_compact_name,
            CASE WHEN length(business_name_compact) >= 6 THEN substr(business_name_compact, 1, 6) END AS key_name_p6,
            CASE WHEN length(COALESCE(business_address_compact, '')) >= 10 THEN substr(business_address_compact, 1, 10) END AS key_addr_p10,
            CASE WHEN length(business_name_compact) >= 4 AND length(COALESCE(business_address_compact, '')) >= 6 
                 THEN substr(business_name_compact, 1, 4) || '_' || substr(business_address_compact, 1, 6) END AS key_hybrid_name4_addr6,
            CASE WHEN length(business_name_compact) >= 6 AND length(regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g')) >= 3 
                 THEN substr(business_name_compact, 1, 6) || '_' || regexp_replace(COALESCE(business_address_norm, ''), '[^0-9]', '', 'g') END AS key_hybrid_name6_digits
        FROM s3;
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE valid_name_p6_blocks AS
        SELECT key_name_p6 FROM target_prepared 
        WHERE key_name_p6 IS NOT NULL 
        GROUP BY key_name_p6 HAVING count(*) <= 500;

        CREATE OR REPLACE TEMP TABLE valid_addr_p10_blocks AS
        SELECT key_addr_p10 FROM target_prepared 
        WHERE key_addr_p10 IS NOT NULL 
        GROUP BY key_addr_p10 HAVING count(*) <= 500;
    """)

    con.execute("""
        CREATE OR REPLACE TEMP TABLE raw_candidate_rules AS
        -- Rule 1: Exact compact name
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_compact_name' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_compact_name = t.key_compact_name
        WHERE s1.key_compact_name IS NOT NULL
        
        UNION ALL
        -- Rule 2: Name prefix 6 (capped at block size 500)
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_name_prefix_6' AS rule_name
        FROM s1_prepared s1 
        JOIN target_prepared t ON s1.key_name_p6 = t.key_name_p6
        JOIN valid_name_p6_blocks vb ON t.key_name_p6 = vb.key_name_p6
        WHERE s1.key_name_p6 IS NOT NULL
        
        UNION ALL
        -- Rule 3: Address prefix 10 (capped at block size 500)
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_addr_prefix_10' AS rule_name
        FROM s1_prepared s1 
        JOIN target_prepared t ON s1.key_addr_p10 = t.key_addr_p10
        JOIN valid_addr_p10_blocks vb ON t.key_addr_p10 = vb.key_addr_p10
        WHERE s1.key_addr_p10 IS NOT NULL
        
        UNION ALL
        -- Rule 4: Hybrid Name 4 + Addr 6
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_hybrid_name4_addr6' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_hybrid_name4_addr6 = t.key_hybrid_name4_addr6
        WHERE s1.key_hybrid_name4_addr6 IS NOT NULL
        
        UNION ALL
        -- Rule 5: Hybrid Name 6 + Digits
        SELECT s1.entity_id AS s1_id, t.entity_id AS candidate_id, t.source AS candidate_source, 'rule_hybrid_name6_digits' AS rule_name
        FROM s1_prepared s1 JOIN target_prepared t ON s1.key_hybrid_name6_digits = t.key_hybrid_name6_digits
        WHERE s1.key_hybrid_name6_digits IS NOT NULL;
    """)


    con.execute("""
        CREATE OR REPLACE TEMP TABLE final_candidates AS
        SELECT 
            s1_id,
            candidate_id,
            candidate_source,
            count(DISTINCT rule_name) AS rule_count,
            string_agg(rule_name, ',') AS matched_rules
        FROM raw_candidate_rules
        GROUP BY s1_id, candidate_id, candidate_source;
    """)
    
    total_cands = con.execute("SELECT count(*) FROM final_candidates").fetchone()[0]
    elapsed = time.time() - start_time
    print(f"Generated {total_cands:,} candidate pairs in {elapsed:.2f}s.")
    return total_cands



def main():
    args = parse_args()
    smoke_test = args.smoke_test
    s1_sample_size = 2000 if smoke_test else 20000

    print("=" * 80)
    print(f"PHASE 6: MATCHING MODEL OPTIMIZATION & EVALUATION (Smoke Test: {smoke_test})")
    print("=" * 80)

    # 1. Connect DuckDB and register tables
    con = duckdb.connect()
    print(f"Loading datasets into DuckDB (S1 sample limit: {s1_sample_size:,})...")
    con.execute(f"CREATE TABLE s1 AS SELECT * FROM '{DERIVED_S1_PATH}' LIMIT {s1_sample_size}")
    con.execute(f"CREATE TABLE s2 AS SELECT * FROM '{DERIVED_S2_PATH}'")
    con.execute(f"CREATE TABLE s3 AS SELECT * FROM '{DERIVED_S3_PATH}'")
    con.execute(f"CREATE TABLE gt_pairs AS SELECT * FROM '{GT_PAIRS_PARQUET}'")

    # 2. Validation Split
    split_info = create_entity_split_view(con, val_fraction=0.20, seed=42)
    print(f"Validation Split: Train S1 = {split_info['total_train_s1']:,} | Val S1 = {split_info['total_val_s1']:,}")

    # 3. Candidate Pair Generation
    generate_candidate_pairs(con)

    # 4. Feature Extraction Pipeline
    print("Extracting 36 pairwise features using DuckDB vectorized execution...")
    feat_pipeline = PairwiseFeaturePipeline(con)
    feat_info = feat_pipeline.build_feature_table(
        candidate_table_name="final_candidates",
        s1_table_name="s1",
        s2_table_name="s2",
        s3_table_name="s3",
        gt_table_name="gt_pairs",
        output_table_name="feature_matrix"
    )
    print(f"Extracted feature matrix: {feat_info['total_candidate_pairs']:,} rows, "
          f"{feat_info['positive_pairs']:,} positives ({feat_info['positive_rate_pct']:.2f}%) in {feat_info['runtime_seconds']}s.")

    # 5. Extract Train / Val Datasets into Pandas/NumPy
    feature_cols = get_feature_column_names()
    
    print("Loading train/val matrices into memory...")
    train_query = f"""
        SELECT fm.*, sp.split_group
        FROM feature_matrix fm
        JOIN s1_entity_splits sp ON fm.s1_id = sp.s1_id
        WHERE sp.split_group = 'TRAIN'
    """
    val_query = f"""
        SELECT fm.*, sp.split_group
        FROM feature_matrix fm
        JOIN s1_entity_splits sp ON fm.s1_id = sp.s1_id
        WHERE sp.split_group = 'VAL'
    """

    df_train = con.execute(train_query).df()
    df_val = con.execute(val_query).df()

    X_train = df_train[feature_cols].to_numpy(dtype=np.float32)
    y_train = df_train['label'].to_numpy(dtype=np.int32)

    X_val = df_val[feature_cols].to_numpy(dtype=np.float32)
    y_val = df_val['label'].to_numpy(dtype=np.int32)

    print(f"Train Set: {X_train.shape[0]:,} rows | Positives: {int(y_train.sum()):,}")
    print(f"Val Set  : {X_val.shape[0]:,} rows | Positives: {int(y_val.sum()):,}")

    # Ground truth and S1 metadata dataframes for official F0.5 calculation
    gt_df = con.execute("SELECT * FROM gt_pairs").df()
    val_s1_df = con.execute("SELECT s1_id, cardinality_class FROM s1_entity_splits WHERE split_group = 'VAL'").df()

    # -------------------------------------------------------------------------
    # OBJECTIVE A: BASELINE REPRODUCTION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("OBJECTIVE A: Baseline HistGBDT Model Reproduction")
    print("-" * 50)
    
    baseline_trainer = EntityMatchingModelTrainer(
        learning_rate=0.08,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        random_state=42
    )
    b_diag = baseline_trainer.train(X_train, y_train, X_val, y_val)
    print(f"Baseline Training Time: {b_diag['train_time_seconds']}s | Iterations: {b_diag['n_iter_completed']}")
    print(f"Val ROC-AUC: {b_diag['val_roc_auc']:.5f} | Val PR-AUC: {b_diag['val_pr_auc']:.5f}")

    b_val_probs = baseline_trainer.predict_proba(X_val)
    b_optimizer = DecisionRuleOptimizer(df_val, b_val_probs, gt_df, val_s1_df)
    b_eval = b_optimizer.evaluate_global_threshold(0.60)

    print(f"Baseline @ theta=0.60 -> Macro F0.5: {b_eval.macro_f05:.5f} | Precision: {b_eval.macro_precision:.5f} | Recall: {b_eval.macro_recall:.5f}")
    print(f"ZERO Singleton F0.5: {b_eval.zero_f05:.5f} | Correct Empty %: {100.0 - b_eval.pct_s1_predicted_zero:.2f}%")

    # -------------------------------------------------------------------------
    # OBJECTIVE C: MODEL EVALUATION & COMPARISONS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("OBJECTIVE C: Systematic Model Comparisons")
    print("-" * 50)

    models_to_test = {}

    # 1. HistGBDT
    models_to_test["HistGBDT"] = baseline_trainer.model

    # 2. LightGBM
    print("Training LightGBM Classifier...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.08,
        num_leaves=31,
        min_child_samples=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    t0 = time.time()
    lgb_model.fit(X_train, y_train)
    lgb_time = time.time() - t0
    models_to_test["LightGBM"] = lgb_model

    # 3. XGBoost
    print("Training XGBoost Classifier...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        min_child_weight=5,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss"
    )
    t0 = time.time()
    xgb_model.fit(X_train, y_train)
    xgb_time = time.time() - t0
    models_to_test["XGBoost"] = xgb_model

    # 4. Random Forest
    print("Training Random Forest Classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )
    t0 = time.time()
    rf_model.fit(X_train, y_train)
    rf_time = time.time() - t0
    models_to_test["RandomForest"] = rf_model

    # 5. Regularized Logistic Regression
    print("Training Regularized Logistic Regression...")
    lr_model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    t0 = time.time()
    lr_model.fit(X_train, y_train)
    lr_time = time.time() - t0
    models_to_test["LogisticRegression"] = lr_model

    # Evaluate all models on identical validation set
    comparison_results = []
    best_model_name = "HistGBDT"
    best_model_obj = baseline_trainer.model
    best_macro_f05 = -1.0

    print("\n--- Model Benchmark Results ---")
    print(f"{'Model Name':<20} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'Best Theta':<10} | {'Macro F0.5':<10} | {'Macro P':<8} | {'Macro R':<8}")
    print("-" * 88)

    for m_name, m_obj in models_to_test.items():
        if m_name == "HistGBDT":
            val_probs = b_val_probs
        else:
            val_probs = m_obj.predict_proba(X_val)[:, 1]

        roc_auc = roc_auc_score(y_val, val_probs)
        pr_auc = average_precision_score(y_val, val_probs)

        opt = DecisionRuleOptimizer(df_val, val_probs, gt_df, val_s1_df)
        sweep_df = opt.search_global_threshold([0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
        best_row = sweep_df.sort_values(by="macro_f05", ascending=False).iloc[0]

        best_th = float(best_row["threshold"])
        macro_f05 = float(best_row["macro_f05"])
        macro_p = float(best_row["macro_precision"])
        macro_r = float(best_row["macro_recall"])

        print(f"{m_name:<20} | {roc_auc:.5f}  | {pr_auc:.5f}  | {best_th:<10.2f} | {macro_f05:<10.5f} | {macro_p:.5f} | {macro_r:.5f}")

        comparison_results.append({
            "model_name": m_name,
            "roc_auc": round(roc_auc, 5),
            "pr_auc": round(pr_auc, 5),
            "best_threshold": best_th,
            "macro_f05": macro_f05,
            "macro_precision": macro_p,
            "macro_recall": macro_r
        })

        if macro_f05 > best_macro_f05:
            best_macro_f05 = macro_f05
            best_model_name = m_name
            best_model_obj = m_obj

    # 6. Rule-Based Baseline Comparison
    print("Evaluating Rule-Based Baseline (Jaro-Winkler >= 0.90 & Exact Address)...")
    rule_pred_mask = (df_val["name_jaro_winkler_norm"] >= 0.90) & (df_val["addr_exact_norm_match"] == 1.0)
    rule_pred_pairs = df_val[rule_pred_mask][["s1_id", "candidate_id", "candidate_source"]]
    rule_eval = compute_s1_entity_f05(rule_pred_pairs, gt_df, val_s1_df)
    print(f"Rule-Based Baseline  | N/A       | N/A       | N/A        | {rule_eval.macro_f05:<10.5f} | {rule_eval.macro_precision:.5f} | {rule_eval.macro_recall:.5f}")

    comparison_results.append({
        "model_name": "RuleBasedBaseline",
        "roc_auc": 0.0,
        "pr_auc": 0.0,
        "best_threshold": 0.0,
        "macro_f05": rule_eval.macro_f05,
        "macro_precision": rule_eval.macro_precision,
        "macro_recall": rule_eval.macro_recall
    })

    # -------------------------------------------------------------------------
    # OBJECTIVE D: THRESHOLD OPTIMIZATION & DECISION RULES
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print(f"OBJECTIVE D: Detailed Threshold Optimization for Selected Model: {best_model_name}")
    print("-" * 50)

    selected_val_probs = best_model_obj.predict_proba(X_val)[:, 1] if best_model_name != "HistGBDT" else b_val_probs
    selected_optimizer = DecisionRuleOptimizer(df_val, selected_val_probs, gt_df, val_s1_df)

    global_sweep_df = selected_optimizer.search_global_threshold(
        threshold_grid=[0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    )
    print("Global Threshold Sweep:")
    print(global_sweep_df[["threshold", "macro_f05", "macro_precision", "macro_recall", "total_predicted_matches", "zero_f05"]].to_string(index=False))

    source_sweep_df = selected_optimizer.search_source_specific_thresholds(
        s2_grid=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75],
        s3_grid=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    )
    print("\nTop Source-Specific Threshold Pairs:")
    print(source_sweep_df.head(5).to_string(index=False))

    best_global_row = global_sweep_df.sort_values(by="macro_f05", ascending=False).iloc[0]
    best_global_th = float(best_global_row["threshold"])

    # -------------------------------------------------------------------------
    # OBJECTIVE E: ERROR ANALYSIS
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("OBJECTIVE E: Error Analysis & Diagnostics")
    print("-" * 50)

    error_analyzer = MatchingErrorAnalyzer(df_val, selected_val_probs, best_global_th, con)
    error_summary = error_analyzer.summarize_error_patterns()

    print(f"Total False Positives (FP): {error_summary['total_false_positives']:,}")
    print(f"  - High name similarity but low address similarity: {error_summary['fp_high_name_low_addr_count']:,}")
    print(f"  - Generated by a single blocking rule: {error_summary['fp_single_rule_provenance_count']:,}")
    print(f"Total False Negatives (FN): {error_summary['total_false_negatives']:,}")
    print(f"  - Lexically divergent business names: {error_summary['fn_lexically_divergent_name_count']:,}")
    print(f"  - Candidate with missing address: {error_summary['fn_missing_address_count']:,}")

    # -------------------------------------------------------------------------
    # OBJECTIVE F: ARTIFACT SAVING & SELECTION
    # -------------------------------------------------------------------------
    print("\n" + "-" * 50)
    print("OBJECTIVE F: Saving Selected Model & Results Artifacts")
    print("-" * 50)

    # Save selected model artifact (separate from baseline)
    import pickle
    PHASE6_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PHASE6_MODEL_PATH, "wb") as f:
        pickle.dump(best_model_obj, f)
    print(f"Saved selected Phase 6 model artifact ({best_model_name}) to: {PHASE6_MODEL_PATH}")

    # Save experiment outputs
    global_sweep_df.to_csv(RESULTS_DIR / "phase6_threshold_global_sweep.csv", index=False)
    source_sweep_df.to_csv(RESULTS_DIR / "phase6_threshold_source_sweep.csv", index=False)

    summary_json = {
        "selected_model": best_model_name,
        "num_features": len(feature_cols),
        "train_candidate_pairs": int(X_train.shape[0]),
        "val_candidate_pairs": int(X_val.shape[0]),
        "train_positives": int(y_train.sum()),
        "val_positives": int(y_val.sum()),
        "best_global_threshold": best_global_th,
        "best_macro_f05": float(best_global_row["macro_f05"]),
        "best_macro_precision": float(best_global_row["macro_precision"]),
        "best_macro_recall": float(best_global_row["macro_recall"]),
        "zero_f05": float(best_global_row["zero_f05"]),
        "model_comparison": comparison_results,
        "error_summary": error_summary
    }

    with open(RESULTS_DIR / "phase6_modeling_results.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    with open(RESULTS_DIR / "phase6_error_analysis.json", "w") as f:
        json.dump(error_summary, f, indent=2)

    print(f"Saved Phase 6 results to: {RESULTS_DIR}")
    print("\nPhase 6 Pipeline Execution Completed Successfully!")


if __name__ == "__main__":
    main()
