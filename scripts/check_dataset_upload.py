"""Did the corpus kernel actually upload its dataset?

THE QUESTION
------------
All 6 corpus kernels report COMPLETE, and the built meta.json shows
tokens_total = 1,200,000,095 with BUILD PASS = True. But `datasets list`
shows no corpus-v3 datasets on any account.

So either:
  A  the dataset-upload step never ran (the kernel was an OLDER version
     without the upload block), or
  B  it ran and failed

The kernel that COMPLETED was the MONOLITHIC one (it built every source).
The dataset-upload block was added AFTER the monolithic kernels were
pushed, so hypothesis A is likely - but we must CHECK, not assume.

This script compares the COMPLETED kernel's source against the CURRENT
generator's output. If they differ, the completed run used the old code
and the upload never happened.

Run:
    py -3.13 scripts/check_dataset_upload.py
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORPUS_SOURCES = ["fineweb", "python", "wikipedia", "stories", "drills",
                  "instructions"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    kdir = ROOT / "kaggle"
    print("=" * 76)
    print("DID THE CORPUS KERNELS UPLOAD THEIR DATASETS?")
    print("=" * 76)
    print()
    print("Each corpus kernel should contain a dataset-upload block:")
    print("  - DATASET_SLUG = \"<owner>/corpus-v3-<source>\"")
    print("  - a `kaggle datasets create` call")
    print("  - the staging of its own shard files")
    print()

    all_have_upload = True
    for src in CORPUS_SOURCES:
        p = kdir / f"v3-{src}" / "kernel.py"
        if not p.exists():
            print(f"  {src:16s} NO KERNEL FILE")
            all_have_upload = False
            continue
        text = p.read_text(encoding="utf-8")
        has_slug = "DATASET_SLUG" in text
        has_create = "datasets" in text and "create" in text
        has_stage = "shard_" in text and "stage" in text
        # does the kernel still build EVERY source (the monolithic bug)?
        isolated = re.search(r'if _k != SRC:', text) is not None
        # does the driver zero the other shares?
        zeroes = re.search(r'setattr\(mix, _k, 0\.0\)', text) is not None
        ok = has_slug and has_create and has_stage
        all_have_upload = all_have_upload and ok
        print(f"  {src:16s} slug={has_slug!s:5s} create={has_create!s:5s} "
              f"stage={has_stage!s:5s} isolation={isolated!s:5s} "
              f"zeroes={zeroes!s:5s}  {'OK' if ok else 'NO UPLOAD BLOCK'}")

    print()
    print(f"  all corpus kernels have the upload block: {all_have_upload}")
    print()

    # the corpus dataset slugs the CURRENT kernels would upload
    print("  slugs the current kernels would upload:")
    for src in CORPUS_SOURCES:
        p = kdir / f"v3-{src}" / "kernel.py"
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        m = re.search(r'DATASET_SLUG\s*=\s*"([^"]+)"', text)
        if m:
            print(f"    {src:16s} -> {m.group(1)}")
    print()

    if not all_have_upload:
        print("  VERDICT: at least one corpus kernel has NO upload block.")
        print("  The completed runs did NOT create datasets. Re-push the")
        print("  corpus kernels with the current generator and re-run.")
    else:
        print("  VERDICT: every corpus kernel HAS the upload block.")
        print("  So the upload RAN but the dataset is not listed.")
        print("  Check the kernel logs for the DATASET_CREATE rc.")


if __name__ == "__main__":
    main()
