"""Week 1 UNSW-NB15 CSV schema, integrity, and descriptive-data preflight.

This module deliberately DOES NOT train a predictive model. It accepts the official
UNSW_NB15_training-set.csv / testing-set.csv and the included synthetic mini fixture.
It will not correctly interpret the four headerless raw UNSW-NB15_1..4.csv files.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REQUIRED_COLUMNS = ("dur", "proto", "service", "sbytes", "dbytes", "label", "attack_cat")
MAX_SAMPLE_MISSING_COLUMNS = 12


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_schema(columns: list[str]) -> None:
    missing = sorted(set(REQUIRED_COLUMNS).difference(columns))
    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing) + ". "
            "Use UNSW_NB15_training-set.csv or UNSW_NB15_testing-set.csv from UNSW, "
            "not raw headerless UNSW-NB15_1..4.csv files."
        )


def scan_dataset(path: Path, chunk_size: int = 50000) -> dict[str, Any]:
    """Read records in chunks to avoid loading a large CSV fully into RAM."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    header = pd.read_csv(path, nrows=0, low_memory=False)
    columns = [str(c).strip() for c in header.columns]
    validate_schema(columns)

    counts = {"total_rows": 0, "normal": 0, "attack": 0, "invalid_binary_labels": 0}
    label_counts: dict[str, int] = {}
    attack_counts: dict[str, int] = {}
    missing_counts = {c: 0 for c in columns}
    numeric_invalid_counts = {c: 0 for c in ("dur", "sbytes", "dbytes")}

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        chunk.columns = [str(c).strip() for c in chunk.columns]
        counts["total_rows"] += len(chunk)
        for col in columns:
            missing_counts[col] += int(chunk[col].isna().sum())
        labels = pd.to_numeric(chunk["label"], errors="coerce")
        valid = labels.isin([0, 1])
        counts["normal"] += int((labels == 0).sum())
        counts["attack"] += int((labels == 1).sum())
        counts["invalid_binary_labels"] += int((~valid).sum())
        for label, count in chunk["label"].fillna("<missing>").astype(str).value_counts().items():
            label_counts[label] = label_counts.get(label, 0) + int(count)
        for label, count in chunk["attack_cat"].fillna("<missing>").astype(str).str.strip().value_counts().items():
            attack_counts[label] = attack_counts.get(label, 0) + int(count)
        for col in numeric_invalid_counts:
            raw = chunk[col]
            # A blank/missing value is not counted again as non-numeric.
            invalid = raw.notna() & pd.to_numeric(raw, errors="coerce").isna()
            numeric_invalid_counts[col] += int(invalid.sum())

    return {
        "status": "PASS" if (counts["total_rows"] > 0 and counts["invalid_binary_labels"] == 0
                            and not any(numeric_invalid_counts.values())) else "REVIEW",
        "dataset_file": path.name,
        "sha256": file_sha256(path),
        "validated_required_columns": list(REQUIRED_COLUMNS),
        "observed_column_count": len(columns),
        "counts": counts,
        "label_distribution": dict(sorted(label_counts.items())),
        "attack_category_distribution": dict(sorted(attack_counts.items())),
        "missing_values_by_field": missing_counts,
        "invalid_numeric_fields": numeric_invalid_counts,
        "limitations": [
            "Descriptive schema checks only; not proof that the dataset is free of leakage or bias.",
            "Does not establish classifier performance; modelling is a future checkpoint.",
            "Included sample data are synthetic and cannot support cybersecurity findings.",
        ],
    }


def save_plots(report: dict, out_dir: Path) -> None:
    labels = report["attack_category_distribution"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(range(len(labels)), list(labels.values()))
    ax.set_xticks(range(len(labels)), list(labels.keys()), rotation=30, ha="right")
    ax.set_title("UNSW-NB15 attack-category frequency (input file)")
    ax.set_ylabel("Record count")
    fig.tight_layout()
    fig.savefig(out_dir / "attack_category_distribution.png", dpi=160)
    plt.close(fig)

    missing = {k: v for k, v in report["missing_values_by_field"].items() if v > 0}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    if missing:
        missing = dict(sorted(missing.items(), key=lambda kv: -kv[1])[:MAX_SAMPLE_MISSING_COLUMNS])
        ax.bar(range(len(missing)), list(missing.values()))
        ax.set_xticks(range(len(missing)), list(missing.keys()), rotation=30, ha="right")
    else:
        ax.text(0.5, 0.5, "No missing cells detected", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_title("Missing values across source columns")
    fig.tight_layout()
    fig.savefig(out_dir / "missing_values.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="MIS5320 Week 1 UNSW-NB15 data preflight")
    parser.add_argument("--input", type=Path, default=Path("data/sample/synthetic_demo.csv"))
    parser.add_argument("--output", type=Path, default=Path("evidence/outputs/sample_run"))
    parser.add_argument("--chunk-size", type=int, default=50000)
    args = parser.parse_args()
    report = scan_dataset(args.input, args.chunk_size)
    args.output.mkdir(parents=True, exist_ok=True)
    output_json = args.output / "data_preflight.json"
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_plots(report, args.output)
    print("MIS5320 / Week 1 data preflight")
    print("Data:", args.input)
    print("Status:", report["status"])
    print("Rows:", report["counts"]["total_rows"])
    print("Columns:", report["observed_column_count"])
    print("Binary labels:", report["counts"])
    print("Attack categories:", report["attack_category_distribution"])
    print("SHA-256:", report["sha256"][:24] + "...")
    print("Evidence saved to:", args.output)


if __name__ == "__main__":
    main()
