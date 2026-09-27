"""Configuration and paths for Business Entity Resolution project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DERIVED_DATA_DIR = DATA_DIR / "derived"

# Check available data locations (Downloads vs local repo)
DOWNLOADS_DIR = Path(r"C:\Users\aishi\Downloads")

# Paths to raw files
RAW_S1_PATH = DOWNLOADS_DIR / "train_source1.tsv"
RAW_S2_PATH = DOWNLOADS_DIR / "train_source2.tsv"
RAW_S3_PATH = DOWNLOADS_DIR / "train_source3.tsv"
RAW_GT_PATH = DOWNLOADS_DIR / "train_ground_truth.tsv"

# Paths to derived parquet files
DERIVED_S1_PATH = DOWNLOADS_DIR / "source1_derived.parquet"
DERIVED_S2_PATH = DOWNLOADS_DIR / "source2_derived.parquet"
DERIVED_S3_PATH = DERIVED_DATA_DIR / "source3_derived.parquet"

# If local derived versions exist, use them
if (DERIVED_DATA_DIR / "source1_derived.parquet").exists():
    DERIVED_S1_PATH = DERIVED_DATA_DIR / "source1_derived.parquet"
if (DERIVED_DATA_DIR / "source2_derived.parquet").exists():
    DERIVED_S2_PATH = DERIVED_DATA_DIR / "source2_derived.parquet"

# Preprocessed ground truth path
GT_PAIRS_PARQUET = DERIVED_DATA_DIR / "train_ground_truth_pairs.parquet"

# Experiment outputs
EXPERIMENTS_DIR = BASE_DIR / "code" / "business_entity_resolution" / "experiments"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
