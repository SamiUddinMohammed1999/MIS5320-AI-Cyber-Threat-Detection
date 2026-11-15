"""Unit tests for the Week 1 validation logic; no real network traffic is needed."""
from pathlib import Path
import pandas as pd
import pytest
from src.preflight import REQUIRED_COLUMNS, scan_dataset, validate_schema


def test_required_schema_accepts_valid_columns():
    validate_schema(list(REQUIRED_COLUMNS) + ["id"])


def test_required_schema_rejects_missing_label():
    with pytest.raises(ValueError, match="label"):
        validate_schema([col for col in REQUIRED_COLUMNS if col != "label"])


def test_scan_fixture_counts(tmp_path: Path):
    source = Path("data/sample/synthetic_demo.csv")
    output = scan_dataset(source, chunk_size=3)
    assert output["status"] == "PASS"
    assert output["counts"]["total_rows"] == 12
    assert output["counts"]["normal"] == 5
    assert output["counts"]["attack"] == 7
    assert output["invalid_numeric_fields"]["dur"] == 0


def test_invalid_binary_label_is_flagged(tmp_path: Path):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([{"dur": 0.1, "proto": "tcp", "service": "-", "sbytes": 12,
                   "dbytes": 7, "label": 9, "attack_cat": "unknown"}]).to_csv(csv_path, index=False)
    report = scan_dataset(csv_path, chunk_size=1)
    assert report["status"] == "REVIEW"
    assert report["counts"]["invalid_binary_labels"] == 1


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        scan_dataset(Path("data/raw/does_not_exist.csv"))
