"""Phase 5: Matching Model Training, Evaluation, Threshold Calibration & Error Analysis."""
import sys
import json
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import get_duckdb_connection, register_views
from src.candidate_generation.registry import CONFIG_B_BALANCED
from src.candidate_generation.generator import MultiBlockCandidateGenerator
from src.features.feature_pipeline import PairwiseFeaturePipeline
from src.features.validation_split import create_entity_split_view
from src.features.feature_schema import get_feature_column_names
from src.modeling.trainer import EntityMatchingModelTrainer
from src.modeling.metrics import compute_s1_entity_f05
from src.modeling.decision_rules import DecisionRuleOptimizer
from src.modeling.error_analysis import MatchingErrorAnalyzer


def run_phase5_pipeline():
    print("=" * 85)
    print("PHASE 5 — MATCHING MODEL TRAINING, EVALUATION & DECISION RULES (20K Sample)")
    print("=" * 85)

    con = get_duckdb_connection(memory_limit="8GB", threads=6)
    register_views(con, sample_s1_limit=20000)

    # -------------------------------------------------------------
    # 1. Candidate Generation & Feature Extraction
    # -------------------------------------------------------------
    print("\n--- Step 1: Candidate Generation (CONFIG_B_BALANCED) ---")
    t0 = time.time()
    generator = MultiBlockCandidateGenerator(con)
    gen_result, _ = generator.generate_candidates(CONFIG_B_BALANCED, sample_s1_size=20000)
    print(f"Generated {gen_result.total_unique_candidates:,} candidates in {time.time() - t0:.2f}s")
    print(f"Candidate Recall Upper Bound: {gen_result.recall_overall:.2%}")

    print("\n--- Step 2: Vectorized Feature Extraction ---")
    t1 = time.time()
    feat_pipeline = PairwiseFeaturePipeline(con)
    feat_res = feat_pipeline.build_feature_table(
        candidate_table_name="final_candidates",
        s1_table_name="s1",
        s2_table_name="s2",
        s3_table_name="s3",
        gt_table_name="gt_pairs",
        output_table_name="feature_matrix_all"
    )
    print(f"Extracted {feat_res['num_features']} features for {feat_res['total_candidate_pairs']:,} pairs in {time.time() - t1:.2f}s")

    print("\n--- Step 3: Entity-Level 80/20 Train/Validation Split ---")
    split_info = create_entity_split_view(con, val_fraction=0.20, seed=42, s1_table="s1", gt_table="gt_pairs")
    
    con.execute("""
        CREATE OR REPLACE TEMP TABLE feature_matrix_split AS
        SELECT 
            f.*,
            s.split_group,
            s.cardinality_class
        FROM feature_matrix_all f
        JOIN s1_entity_splits s ON f.s1_id = s.s1_id;
    """)

    feature_cols = get_feature_column_names()

    # Load Train and Validation sets into Memory
    print("Loading Train/Val data into memory...")
    train_df = con.execute("SELECT * FROM feature_matrix_split WHERE split_group = 'TRAIN'").df()
    val_df = con.execute("SELECT * FROM feature_matrix_split WHERE split_group = 'VAL'").df()

    # Ground Truth and S1 Entities for Validation Evaluation
    gt_val_df = con.execute("""
        SELECT gt.* FROM gt_pairs gt
        JOIN s1_entity_splits s ON gt.source1_entity_id = s.s1_id
        WHERE s.split_group = 'VAL';
    """).df()

    s1_val_df = con.execute("SELECT s1_id, cardinality_class FROM s1_entity_splits WHERE split_group = 'VAL'").df()

    X_train = train_df[feature_cols].values
    y_train = train_df['label'].values
    X_val = val_df[feature_cols].values
    y_val = val_df['label'].values

    print(f"Train Matrix: {X_train.shape} | Positive Rate: {np.mean(y_train):.2%}")
    print(f"Val Matrix:   {X_val.shape} | Positive Rate: {np.mean(y_val):.2%}")

    # -------------------------------------------------------------
    # 2. CHECKPOINT 2: Train Baseline GBDT Model
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("CHECKPOINT 2: TRAINING BASELINE GBDT (Histogram Gradient Boosting)")
    print("=" * 85)
    baseline_trainer = EntityMatchingModelTrainer(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        random_state=42
    )
    train_diag = baseline_trainer.train(X_train, y_train, X_val, y_val)
    print("Baseline Training Diagnostics:")
    print(json.dumps(train_diag, indent=2))

    val_preds_baseline = baseline_trainer.predict_proba(X_val)

    # -------------------------------------------------------------
    # 3. CHECKPOINT 3 & 4: Entity-Level Macro F0.5 & Threshold Search
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("CHECKPOINT 3 & 4: THRESHOLD CALIBRATION & MACRO F0.5 OPTIMIZATION")
    print("=" * 85)
    optimizer = DecisionRuleOptimizer(val_df, val_preds_baseline, gt_val_df, s1_val_df)
    
    global_sweep_df = optimizer.search_global_threshold(
        threshold_grid=[0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    )
    print("\nGlobal Threshold Sweep Results:")
    print(global_sweep_df[['threshold', 'macro_f05', 'macro_precision', 'macro_recall', 'total_predicted_matches', 'pct_s1_predicted_zero', 'zero_f05', 'both_f05']].to_string(index=False))

    best_global_row = global_sweep_df.loc[global_sweep_df['macro_f05'].idxmax()]
    best_global_th = float(best_global_row['threshold'])
    print(f"\nBest Global Threshold: {best_global_th:.3f} | Macro F0.5: {best_global_row['macro_f05']:.5f} (Precision: {best_global_row['macro_precision']:.5f}, Recall: {best_global_row['macro_recall']:.5f})")

    # Source-Specific Search
    print("\nSearching Source-Specific Thresholds (S2 vs S3)...")
    source_sweep_df = optimizer.search_source_specific_thresholds(
        s2_grid=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75],
        s3_grid=[0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
    )
    print("\nTop 5 Source-Specific Threshold Pairs:")
    print(source_sweep_df.head(5).to_string(index=False))
    best_source_row = source_sweep_df.iloc[0]

    # Evaluate Best Global Threshold with Full Breakdown
    best_eval = optimizer.evaluate_global_threshold(best_global_th)

    # -------------------------------------------------------------
    # 4. CHECKPOINT 5: Error Analysis
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("CHECKPOINT 5: ERROR ANALYSIS (False Positives & False Negatives)")
    print("=" * 85)
    err_analyzer = MatchingErrorAnalyzer(val_df, val_preds_baseline, best_global_th, con)
    err_summary = err_analyzer.summarize_error_patterns()
    print("Error Pattern Summary:")
    print(json.dumps(err_summary, indent=2))

    # -------------------------------------------------------------
    # 5. CHECKPOINT 6: Controlled Class-Weighted Variant Experiment
    # -------------------------------------------------------------
    print("\n" + "=" * 85)
    print("CHECKPOINT 6: CLASS-WEIGHTED EXPERIMENT (1:5 Weighting)")
    print("=" * 85)
    weighted_trainer = EntityMatchingModelTrainer(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        class_weight={0: 1.0, 1: 5.0},
        random_state=42
    )
    w_diag = weighted_trainer.train(X_train, y_train, X_val, y_val)
    val_preds_weighted = weighted_trainer.predict_proba(X_val)
    w_optimizer = DecisionRuleOptimizer(val_df, val_preds_weighted, gt_val_df, s1_val_df)
    w_sweep_df = w_optimizer.search_global_threshold([0.60, 0.70, 0.75, 0.80, 0.85, 0.90])
    best_w_row = w_sweep_df.loc[w_sweep_df['macro_f05'].idxmax()]
    print(f"Class-Weighted Best Threshold: {best_w_row['threshold']:.3f} | Macro F0.5: {best_w_row['macro_f05']:.5f}")

    # -------------------------------------------------------------
    # 6. Save Artifacts & Summary Results
    # -------------------------------------------------------------
    models_dir = Path(__file__).resolve().parent.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "matching_model_gbdt_baseline.pkl"
    baseline_trainer.save(model_path)
    print(f"\nSaved Best Model Artifact to: {model_path}")

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_results = {
        "best_model": "HistGradientBoostingClassifier",
        "num_features": len(feature_cols),
        "train_candidate_pairs": len(train_df),
        "val_candidate_pairs": len(val_df),
        "train_positives": int(np.sum(y_train)),
        "val_positives": int(np.sum(y_val)),
        "best_global_threshold": best_global_th,
        "best_s2_threshold": float(best_source_row['th_s2']),
        "best_s3_threshold": float(best_source_row['th_s3']),
        "best_macro_f05": best_eval.macro_f05,
        "best_macro_precision": best_eval.macro_precision,
        "best_macro_recall": best_eval.macro_recall,
        "candidate_set_recall_upper_bound": round(gen_result.recall_overall * 100.0, 2),
        "zero_f05": best_eval.zero_f05,
        "zero_precision": best_eval.zero_precision,
        "zero_recall": best_eval.zero_recall,
        "zero_s1_count": best_eval.zero_s1_count,
        "s2_only_f05": best_eval.s2_only_f05,
        "s2_only_precision": best_eval.s2_only_precision,
        "s2_only_recall": best_eval.s2_only_recall,
        "s3_only_f05": best_eval.s3_only_f05,
        "s3_only_precision": best_eval.s3_only_precision,
        "s3_only_recall": best_eval.s3_only_recall,
        "both_f05": best_eval.both_f05,
        "both_precision": best_eval.both_precision,
        "both_recall": best_eval.both_recall,
        "s2_pairwise_precision": best_eval.s2_pairwise_precision,
        "s2_pairwise_recall": best_eval.s2_pairwise_recall,
        "s2_pairwise_f05": best_eval.s2_pairwise_f05,
        "s3_pairwise_precision": best_eval.s3_pairwise_precision,
        "s3_pairwise_recall": best_eval.s3_pairwise_recall,
        "s3_pairwise_f05": best_eval.s3_pairwise_f05,
        "training_time_s": train_diag['train_time_seconds'],
        "val_roc_auc": train_diag['val_roc_auc'],
        "val_pr_auc": train_diag['val_pr_auc']
    }

    summary_json_path = results_dir / "phase5_modeling_results.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)
    print(f"Saved Phase 5 Summary Results to: {summary_json_path}")

    # Export threshold tables
    global_sweep_df.to_csv(results_dir / "threshold_global_sweep.csv", index=False)
    source_sweep_df.to_csv(results_dir / "threshold_source_sweep.csv", index=False)

    print("\n" + "=" * 85)
    print("PHASE 5 MODELING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 85)
    return True


if __name__ == "__main__":
    run_phase5_pipeline()
