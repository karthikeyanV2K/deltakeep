"""Find a WORKING python dataset on the Hub.

THE PROBLEM
-----------
The python corpus source produced 0 tokens:
    stacksmol: bigcode/stack-smol-python unavailable
      (Dataset 'bigcode/stack-smol-python' doesn't exist on the Hub or
       cannot be accessed.)
    stacksmol: codeparrot/github-code unavailable
      (Dataset scripts are no longer supported, but found github-code.py)

Both are dead:
  - bigcode/stack-smol-python: renamed/removed
  - codeparrot/github-code: a LOADING SCRIPT, and HF has disabled script
    datasets (they were a security risk)

We need a python dataset that is:
  - still on the Hub
  - parquet-based (NOT a loading script)
  - downloadable with `load_dataset(name, split="train", streaming=True)`

THE CANDIDATES
--------------
    bigcode/stack-dedup-python       (parquet, but huge)
    bigcode/the-stack-smol           (parquet, a collection)
    codeparrot/codeparrot-clean      (parquet, python subset)
    iamtarun/python_code_instructions_18k_alpaca  (small, json)
    bigcode/stack-smol-smaller       (a small subset, parquet)

This script probes each one and reports which load.

Run:
    py -3.13 scripts/find_python_dataset.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CANDIDATES = [
    ("bigcode/stack-smol-smaller", None, "train"),
    ("bigcode/stack-dedup-python", "data/python", "train"),
    ("bigcode/the-stack-smol", "data/python", "train"),
    ("codeparrot/codeparrot-clean-valid", None, "train"),
    ("iamtarun/python_code_instructions_18k_alpaca", None, "train"),
    ("jtatman/python-code-dataset-500k", None, "train"),
]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("=" * 76)
    print("PROBING PYTHON DATASETS ON THE HUB")
    print("=" * 76)
    print()
    try:
        from datasets import load_dataset
    except ImportError:
        print("  the `datasets` package is not installed here")
        print("  (the Kaggle kernel has it; this probe runs locally)")
        return

    ok = []
    for name, cfg, split in CANDIDATES:
        t0 = time.time()
        try:
            ds = load_dataset(name, cfg, split=split, streaming=True)
            # pull 3 docs to prove it yields
            n = 0
            sample = None
            for ex in ds:
                sample = ex
                n += 1
                if n >= 3:
                    break
            dt = time.time() - t0
            keys = list(sample.keys()) if sample else []
            print(f"  {name:48s} OK  {dt:5.1f}s  {n} docs  "
                  f"keys={keys[:6]}")
            ok.append((name, cfg, split))
        except Exception as e:
            msg = str(e)[:110].replace("\n", " ")
            print(f"  {name:48s} FAIL  {type(e).__name__}: {msg}")
    print()
    if ok:
        print("  WORKING:")
        for name, cfg, split in ok:
            print(f"    {name}  cfg={cfg}  split={split}")
        print()
        print("  PICK THE FIRST ONE AND SET:")
        print("    data/build_sources.py -> the python iterator")
    else:
        print("  NONE WORKED - we need a different source for the python")
        print("  share. The honest fallback: build the python share from")
        print("  the instructions shard's code-heavy pairs (it is 75%")
        print("  code by the measured code-share), which needs no new")
        print("  dataset at all.")


if __name__ == "__main__":
    main()
