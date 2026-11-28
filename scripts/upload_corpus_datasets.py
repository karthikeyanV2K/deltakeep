#!/usr/bin/env python3
"""CHECK the six corpus datasets. Read-only, and it PUSHES NOTHING.

WHY THIS FILE WAS REWRITTEN
===========================
The first version of this script was a hazard, and it was three hazards at
once. Every one of them was found by reading it, not by running it:

1. IT WROTE TO THE FAMILY ACCOUNTS. `DATASET_MAP` sent `python` to acc1,
   `wikipedia` to acc3 and `stories` to acc4, with no consent check
   anywhere - while `scripts/kag.py`, which every other script uses,
   REFUSES a write to acc1/acc3/acc4 without `--i-have-permission`. So
   this one script was a way around the project's own consent gate.

2. IT PUSHED NOTHING EVEN WHEN IT RAN. It shelled out to bare `kaggle`,
   which is not on PATH on this machine (the CLI is a Python module:
   `python -m kaggle`), and it never set the account token - so the
   account alias in the map was DECORATIVE. Every write would have landed
   on the default account regardless of what the map said.

3. ITS PREMISE WAS WRONG. It tried to create datasets from local
   directories `data/v3/<source>_data`. Those directories do not exist.
   The corpus datasets are OUTPUTS OF THE CORPUS KERNELS: each kernel
   builds its shards and uploads its own dataset
   (`karthikeyanv2k/corpus-v3-<source>-data`). There is nothing local to
   upload, and `kaggle datasets create` on an existing slug is a SILENT
   NO-OP that exits 0 - so even a corrected version of this script could
   not have produced a dataset.

   THE FIX IS NOT A BETTER UPLOAD PATH. THE FIX IS TO HAVE NO UPLOAD
   PATH. A corpus dataset is created by re-running its corpus kernel:
   `scripts/rebuild_corpus_kernels.py`, which `scripts/pipeline_runner.py`
   does automatically.

AND THE FIRST VERSION OF THE REWRITE WAS ALSO WRONG
===================================================
It called `kaggle datasets metadata <slug>` and parsed stdout. MEASURED:
that command **downloads** `dataset-metadata.json` into the CURRENT
DIRECTORY and prints one line saying so - it prints no metadata at all.
So the parser found nothing, and the script reported all six datasets
MISSING while `scripts/pipeline_runner.py` was, at that exact moment,
verifying all six as OK.

  > A checker that disagrees with another checker must be WRONG until
  > proven otherwise. This one was wrong, and it was wrong in the
  > expensive direction: it would have told the operator to REBUILD six
  > corpora that were already good - an 8-hour CPU rebuild, and a
  > `datasets create` that silently does nothing anyway.

The three primitives below are the ones the runner uses, for the same
reason: `datasets files --format json` for the file list, `datasets
metadata` run INSIDE A TEMP DIRECTORY for the privacy flag, and
`datasets download -f meta.json` for the manifest that lives inside the
dataset.

    python scripts/upload_corpus_datasets.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# The six corpus datasets, all on the project's own account.
#
# ALL SIX ARE ON `main` (karthikeyanv2k). This is a deliberate change from
# the original map, which put three of them on family accounts. Three
# reasons:
#   - a dataset on a family account needs that owner's consent to touch,
#     and consent has not been given;
#   - Kaggle SILENTLY DROPS another account's PRIVATE dataset from a
#     kernel's `dataset_sources`, which is how the training arms ended up
#     attaching 0/6, 1/6 and 3/6 corpora and comparing different data;
#   - one account means one place to look.
#
# The datasets are PUBLIC, which is what makes them attachable at all.
DATASETS: dict[str, str] = {
    "fineweb": "karthikeyanv2k/corpus-v3-fineweb-data",
    "python": "karthikeyanv2k/corpus-v3-python-data",
    "wikipedia": "karthikeyanv2k/corpus-v3-wikipedia-data",
    "stories": "karthikeyanv2k/corpus-v3-stories-data",
    "drills": "karthikeyanv2k/corpus-v3-drills-data",
    "instructions": "karthikeyanv2k/corpus-v3-instructions-data",
}


def kag_read(args: list[str]) -> tuple[int, str]:
    """Run a READ-ONLY kaggle command on the project's own account."""
    cmd = [sys.executable, str(HERE / "kag.py"), "main", *args]
    r = subprocess.run(cmd, capture_output=True)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", errors="replace")
    return r.returncode, out


def dataset_files(slug: str) -> list[dict]:
    """The dataset's file list. Empty when the dataset is not visible."""
    rc, out = kag_read(["datasets", "files", slug, "--format", "json"])
    if rc != 0 or not (out or "").strip():
        return []
    # The output is the banner "[kag] account ..." followed by the JSON array
    # and possibly stderr text. Find the array at the START OF A LINE (the
    # banner also begins with "["), and decode it with raw_decode so
    # trailing stderr does not break the parse.
    m = re.search(r"(?m)^\s*\[", out)
    if not m:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(out[m.start():])
    except Exception:
        return []
    return data if isinstance(data, list) else []


def dataset_is_private(slug: str) -> bool | None:
    """Whether the dataset is private. None when it cannot be determined.

    `kaggle datasets metadata` DOWNLOADS `dataset-metadata.json` into the
    current directory and prints no metadata - so it is run in a temp
    directory, and the file is read from there.
    """
    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        try:
            os.chdir(td)
            rc, _ = kag_read(["datasets", "metadata", slug])
            p = Path(td) / "dataset-metadata.json"
            if rc != 0 or not p.exists():
                return None
            j = json.loads(p.read_text(encoding="utf-8"))
            v = (j.get("info") or {}).get("isPrivate")
            return bool(v) if v is not None else None
        except Exception:
            return None
        finally:
            os.chdir(cwd)


def dataset_meta(slug: str) -> dict | None:
    """The manifest that lives INSIDE the dataset."""
    with tempfile.TemporaryDirectory() as td:
        rc, _ = kag_read(["datasets", "download", slug,
                          "-f", "meta.json", "-p", td, "--unzip"])
        if rc != 0:
            return None
        for p in Path(td).rglob("meta.json"):
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def main() -> int:
    print("CORPUS DATASETS - READ-ONLY CHECK (this script pushes nothing)")
    print("  owner: karthikeyanv2k")
    print()

    missing = []
    for source, slug in DATASETS.items():
        files = dataset_files(slug)
        if not files:
            print(f"  {source:12s} MISSING  {slug}")
            missing.append(source)
            continue
        meta = dataset_meta(slug) or {}
        priv = dataset_is_private(slug)
        shards = {f["name"]: int(f.get("size", 0)) for f in files
                  if f["name"].endswith("_u16.bin")}
        got = sum(shards.values()) // 2
        claimed = int(meta.get("tokens_total", 0) or 0)
        probes = int(meta.get("leak_probe_windows", 0) or 0)
        print(f"  {source:12s} OK       {slug}")
        print(f"               shards={len(shards)}  tokens={got:,}  "
              f"meta_claims={claimed:,}")
        print(f"               private={priv}  digit_atom="
              f"{meta.get('digit_atom')}  leak_found={meta.get('leak_found')}  "
              f"leak_probes={probes}")
        if priv is True:
            print("               WARNING: PRIVATE - arms on another account "
                  "cannot attach it")
        if probes and probes < 20:
            print("               WARNING: STALE MANIFEST - fewer than 20 leak "
                  "probes, so `leak_found` cannot be trusted. REBUILD.")

    print()
    if missing:
        print(f"MISSING {len(missing)} dataset(s): {missing}")
        print("  To (re)build one, run its CORPUS KERNEL - the dataset is the")
        print("  kernel's output, not something that can be uploaded from a")
        print("  local folder:")
        print("      python scripts/rebuild_corpus_kernels.py --only "
              + ",".join(missing))
        print("  (or let scripts/pipeline_runner.py do it, unattended)")
        return 1
    print("All six corpus datasets are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
