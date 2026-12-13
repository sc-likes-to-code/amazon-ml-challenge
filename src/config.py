"""Paths and constants shared by every script.

Paths are relative to the repository, so the project runs from any checkout.
Put the challenge files in data/train and data/test, or set BER_DATA_DIR to
the folder that holds them:

    data/
    ├── train/   train_source1.tsv  train_source2.tsv  train_source3.tsv  train_ground_truth.tsv
    └── test/    test_source1.tsv   test_source2.tsv   test_source3.tsv
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Raw challenge data -------------------------------------------------------
DATA_DIR = Path(os.environ.get("BER_DATA_DIR", BASE_DIR / "data")).resolve()
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

RAW_S1_PATH = TRAIN_DIR / "train_source1.tsv"
RAW_S2_PATH = TRAIN_DIR / "train_source2.tsv"
RAW_S3_PATH = TRAIN_DIR / "train_source3.tsv"
RAW_GT_PATH = TRAIN_DIR / "train_ground_truth.tsv"

TEST_S1_PATH = TEST_DIR / "test_source1.tsv"
TEST_S2_PATH = TEST_DIR / "test_source2.tsv"
TEST_S3_PATH = TEST_DIR / "test_source3.tsv"

# Derived data (written by scripts/derived_data_prep.py and
# scripts/build_ground_truth_pairs.py) --------------------------------------
DERIVED_DATA_DIR = DATA_DIR / "derived"
DERIVED_S1_PATH = DERIVED_DATA_DIR / "source1_derived.parquet"
DERIVED_S2_PATH = DERIVED_DATA_DIR / "source2_derived.parquet"
DERIVED_S3_PATH = DERIVED_DATA_DIR / "source3_derived.parquet"
GT_PAIRS_PARQUET = DERIVED_DATA_DIR / "train_ground_truth_pairs.parquet"

# Reports and experiment results (committed) --------------------------------
REPORTS_DIR = BASE_DIR / "reports"
DATA_QUALITY_DIR = REPORTS_DIR / "data_quality"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
BLOCKING_RESULTS_DIR = EXPERIMENTS_DIR / "blocking" / "results"
FEATURE_RESULTS_DIR = EXPERIMENTS_DIR / "feature_engineering" / "results"
MODELING_RESULTS_DIR = EXPERIMENTS_DIR / "modeling" / "results"

# Trained models (not committed) --------------------------------------------
MODELS_DIR = BASE_DIR / "models"
BASELINE_MODEL_PATH = MODELS_DIR / "matching_model_gbdt_baseline.pkl"
PHASE6_MODEL_PATH = MODELS_DIR / "matching_model_phase6_selected.pkl"

# Submission ------------------------------------------------------------------
OUTPUT_DIR = BASE_DIR / "output"
MATCHING_RESULTS_PATH = OUTPUT_DIR / "matching_results.tsv"
CANDIDATE_PAIRS_PATH = OUTPUT_DIR / "candidate_pairs.tsv"

# The challenge's own validator is not redistributed here. Copy it to
# utils/validate_submission.py, or set BER_VALIDATOR to where it lives.
VALIDATOR_PATH = Path(os.environ.get("BER_VALIDATOR", BASE_DIR / "utils" / "validate_submission.py")).resolve()

# Decision thresholds chosen in Phase 6 (macro F0.5 on the validation split)
TH_S2 = 0.65
TH_S3 = 0.55
