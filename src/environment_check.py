"""Show the actual machine and Python package versions for a Week 1 screenshot."""
from __future__ import annotations
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

PACKAGES = ["pandas", "numpy", "matplotlib", "pytest", "scikit-learn", "fastapi"]

def environment_report() -> dict:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed (optional for later milestones)"
    return {
        "project": "MIS5320 AI-Driven Cyber Threat Detection - Week 1",
        "python": sys.version.split()[0],
        "operating_system": platform.platform(),
        "packages": versions,
    }

if __name__ == "__main__":
    report = environment_report()
    print(json.dumps(report, indent=2))
    out = Path("evidence/outputs/environment_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")
