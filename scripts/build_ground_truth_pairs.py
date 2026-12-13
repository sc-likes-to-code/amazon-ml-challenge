"""Explode train_ground_truth.tsv into one row per (S1 entity, matched record).

Every modeling and blocking script reads the result,
data/derived/train_ground_truth_pairs.parquet, with columns:

    source1_entity_id   matched_entity_id   matched_source ('S2' or 'S3')

Singletons (S1 entities with no match) produce no rows.

Usage:  python scripts/build_ground_truth_pairs.py
"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import GT_PAIRS_PARQUET, RAW_GT_PATH  # noqa: E402


def main() -> None:
    if not RAW_GT_PATH.exists():
        sys.exit(f"Ground truth not found: {RAW_GT_PATH}")
    GT_PAIRS_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT DISTINCT
                source1_entity_id,
                trim(matched_entity_id)            AS matched_entity_id,
                substr(trim(matched_entity_id), 1, 2) AS matched_source
            FROM (
                SELECT source1_entity_id,
                       unnest(string_split(matched_entity_ids, ',')) AS matched_entity_id
                FROM read_csv('{RAW_GT_PATH.as_posix()}', sep='\\t', header=true,
                              all_varchar=true, quote='')
                WHERE matched_entity_ids IS NOT NULL AND trim(matched_entity_ids) <> ''
            )
            WHERE trim(matched_entity_id) <> ''
            ORDER BY source1_entity_id, matched_entity_id
        ) TO '{GT_PAIRS_PARQUET.as_posix()}' (FORMAT parquet)
    """)

    rows, s2, s3 = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE matched_source = 'S2'),
               count(*) FILTER (WHERE matched_source = 'S3')
        FROM read_parquet('{GT_PAIRS_PARQUET.as_posix()}')
    """).fetchone()
    print(f"Wrote {rows:,} ground-truth pairs (S2 {s2:,}, S3 {s3:,}) to {GT_PAIRS_PARQUET}")


if __name__ == "__main__":
    main()
