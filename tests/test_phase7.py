"""Unit tests for Phase 7 submission formatting, TSV schema compliance, zero-match formatting, and validator execution."""
import os
import subprocess
import pytest
import pandas as pd
from pathlib import Path

from src.config import VALIDATOR_PATH, TH_S2, TH_S3


def format_tsv_row(s1_id: str, target_ids: list[str]) -> str:
    """Format a single row for matching_results.tsv or candidate_pairs.tsv."""
    joined_ids = ",".join(target_ids) if target_ids else ""
    return f"{s1_id}\t{joined_ids}\n"


def test_format_tsv_row_zero_matches():
    """Verify zero-match formatting produces exact required line structure."""
    line = format_tsv_row("S1-100", [])
    assert line == "S1-100\t\n"
    parts = line.rstrip("\n").split("\t")
    assert len(parts) == 2
    assert parts[0] == "S1-100"
    assert parts[1] == ""


def test_format_tsv_row_multiple_matches():
    """Verify multiple-match formatting joins IDs with commas."""
    line = format_tsv_row("S1-101", ["S2-500", "S3-600"])
    assert line == "S1-101\tS2-500,S3-600\n"
    parts = line.rstrip("\n").split("\t")
    assert len(parts) == 2
    assert parts[0] == "S1-101"
    assert parts[1] == "S2-500,S3-600"


def test_threshold_config_values():
    """Verify phase 6 validated threshold constants."""
    assert TH_S2 == 0.65
    assert TH_S3 == 0.55


needs_validator = pytest.mark.skipif(
    not VALIDATOR_PATH.is_file(),
    reason="challenge validator not present; copy it to utils/validate_submission.py or set BER_VALIDATOR",
)


@needs_validator
def test_validator_script_exists():
    """Verify official submission validator script is accessible."""
    assert VALIDATOR_PATH.exists()
    assert VALIDATOR_PATH.is_file()


@needs_validator
def test_mock_submission_validation(tmp_path: Path):
    """Run official validator script against temporary mock submission files."""
    test_dir = tmp_path / "dataset" / "test"
    test_dir.mkdir(parents=True)
    
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    
    # Create mock test_source1.tsv
    with open(test_dir / "test_source1.tsv", "w", encoding="utf-8") as f:
        f.write("entity_id\tbusiness_name\tbusiness_address\tcountry\n")
        f.write("S1-001\tAcme Corp\t123 Main St\tUS\n")
        f.write("S1-002\tBeta Inc\t456 Oak Rd\tIndia\n")
        f.write("S1-003\tGamma LLC\t789 Pine Ave\tUS\n")

    # Create mock matching_results.tsv
    matching_path = output_dir / "matching_results.tsv"
    with open(matching_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        f.write("S1-001\tS2-101\n")
        f.write("S1-002\tS2-202,S3-303\n")
        f.write("S1-003\t\n")  # Zero match entity

    # Create mock candidate_pairs.tsv
    candidate_path = output_dir / "candidate_pairs.tsv"
    with open(candidate_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        f.write("S1-001\tS2-101,S2-999\n")
        f.write("S1-002\tS2-202,S3-303\n")
        f.write("S1-003\tS3-888\n")

    # Run official validator
    cmd = [
        "python",
        str(VALIDATOR_PATH),
        "--matching", str(matching_path),
        "--candidate", str(candidate_path),
        "--test-dir", str(test_dir)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0
    assert "PASS — no blocking issues found. Safe to submit." in result.stdout
