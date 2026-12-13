"""Data loading and DuckDB connection management."""
from pathlib import Path
import duckdb
import pandas as pd
from typing import Optional

from src.config import (
    DERIVED_S1_PATH,
    DERIVED_S2_PATH,
    DERIVED_S3_PATH,
    GT_PAIRS_PARQUET,
    RAW_GT_PATH
)


def get_duckdb_connection(memory_limit: str = "8GB", threads: int = 4) -> duckdb.DuckDBPyConnection:
    """Create an optimized in-memory DuckDB connection."""
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET threads = {threads};")
    con.execute("SET preserve_insertion_order = false;")
    return con


def register_views(con: duckdb.DuckDBPyConnection, sample_s1_limit: Optional[int] = None) -> None:
    """Register materialized table for S1 and views for S2, S3, and Ground Truth in DuckDB."""
    # Materialize S1 table deterministically
    if sample_s1_limit is not None and sample_s1_limit > 0:
        con.execute(f"""
            CREATE OR REPLACE TABLE s1 AS 
            SELECT * FROM read_parquet('{DERIVED_S1_PATH.as_posix()}') 
            LIMIT {sample_s1_limit};
        """)
    else:
        con.execute(f"""
            CREATE OR REPLACE TABLE s1 AS 
            SELECT * FROM read_parquet('{DERIVED_S1_PATH.as_posix()}');
        """)

    # S2 and S3 views
    con.execute(f"""
        CREATE OR REPLACE VIEW s2 AS 
        SELECT * FROM read_parquet('{DERIVED_S2_PATH.as_posix()}');
    """)
    con.execute(f"""
        CREATE OR REPLACE VIEW s3 AS 
        SELECT * FROM read_parquet('{DERIVED_S3_PATH.as_posix()}');
    """)

    # Ground Truth pairs view
    con.execute(f"""
        CREATE OR REPLACE VIEW gt_pairs AS 
        SELECT * FROM read_parquet('{GT_PAIRS_PARQUET.as_posix()}');
    """)
