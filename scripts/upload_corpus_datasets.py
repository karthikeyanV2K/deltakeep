#!/usr/bin/env python3
"""
WATCHER/UPLOAD: ensure all 6 corpus datasets exist before starting training.
If any are missing, run Kaggle CLI to push them (v3 corpus datasets).
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_MAP = {
    "fineweb": "main",
    "python": "acc1",
    "wikipedia": "acc3",
    "stories": "acc4",
    "drills": "main",
    "instructions": "main",
}

def push_dataset(alias: str, slug: str):
    print(f"Pushing dataset {alias} → {slug}")
    subprocess.run(
        [
            "kaggle", "datasets", "create",
            "-p", slug,
            "--title", f"deltakeep {alias}",
            "--description", f"Deltakeep training corpus for {alias} (v3)",
            "--input", str(ROOT / "data" / "v3" / f"{alias}_data"),
        ],
        check=True,
    )

def main():
    missing = [name for name, alias in DATASET_MAP.items() if not _dataset_exists(alias)]
    if missing:
        print(f"Missing datasets: {missing}")
        for name in missing:
            slug = DATASET_MAP[name]
            try:
                push_dataset(name, slug)
                print(f"✅ {name} dataset pushed")
            except subprocess.CalledProcessError as e:
                print(f"❌ Failed to push {name}: {e}", file=sys.stderr)
                sys.exit(1)
    else:
        print("✅ All 6 corpus datasets already exist")

def _dataset_exists(alias: str) -> bool:
    # A quick check via Kaggle list; we consider a dataset existing if the
    # alias appears in the output of `kaggle datasets list -m`.
    try:
        result = subprocess.run(
            ["kaggle", "datasets", "list", "-m"],
            capture_output=True,
            text=True,
            check=True,
        )
        datasets = [line.strip().split(",")[0] for line in result.stdout.splitlines() if "," in line]
        return any(alias in ds for ds in datasets)
    except Exception as e:
        print(f"Error checking dataset existence: {e}", file=sys.stderr)
        return False

if __name__ == "__main__":
    main()