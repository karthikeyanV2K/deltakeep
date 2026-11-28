"""Download ALL 6 corpus kernels' outputs (logs + shards) in one go.

WHY
---
We need, for each source:
  - the LOG (to verify the isolation and the build)
  - the meta.json (the leak check)
  - the SHARDS (to upload as a dataset)

The download is slow and gets interrupted, so we do them ONE AT A TIME,
each into its own directory, and we check what landed.

Run:
    py -3.13 scripts/download_corpus_outputs.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

KERNELS = [
    ("main", "karthikeyanv2k", "corpus-v3-fineweb", "fineweb"),
    ("main", "karthikeyanv2k", "corpus-v3-python", "python"),
    ("main", "karthikeyanv2k", "corpus-v3-wikipedia", "wikipedia"),
    ("main", "karthikeyanv2k", "corpus-v3-stories", "stories"),
    ("main", "karthikeyanv2k", "corpus-v3-drills", "drills"),
    ("main", "karthikeyanv2k", "corpus-v3-instructions", "instructions"),
]

OUT = ROOT / "_corpus_dl"


def main() -> None:
    from kag import ACCOUNTS
    import os

    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else ""

    for alias, owner, slug, src in KERNELS:
        if only and src != only:
            continue
        d = OUT / src
        d.mkdir(parents=True, exist_ok=True)
        log = d / f"{slug}.log"
        if log.exists() and log.stat().st_size > 200:
            print(f"  {src:16s} already have the log")
        else:
            print(f"  {src:16s} downloading the log...", flush=True)
            env = dict(os.environ)
            env["KAGGLE_API_TOKEN"] = str(
                Path.home() / ".kaggle" / ACCOUNTS[alias][0])
            # Use the project's own kag.py wrapper: the `kaggle` executable
            # is NOT on PATH in this environment.
            r = subprocess.run(
                [sys.executable, str(HERE / "kag.py"), alias,
                 "kernels", "output", f"{owner}/{slug}", "-p", str(d)],
                capture_output=True, text=True, env=env)
            print(f"    rc={r.returncode}")
            for line in ((r.stdout or "") + (r.stderr or "")).splitlines()[-3:]:
                print(f"      {line[:120]}")
        # what landed
        files = sorted(p.name for p in d.glob("**/*") if p.is_file())
        logs = [f for f in files if f.endswith(".log")]
        shards = [f for f in files if "train_u16" in f]
        print(f"    log: {logs}  shards: {shards}")
        print()


if __name__ == "__main__":
    main()
