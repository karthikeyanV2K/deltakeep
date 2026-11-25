"""Upload the built corpus shards as DATASETS, from LOCAL.

WHY THIS EXISTS
---------------
The corpus kernels BUILD correctly and STAGE their shards, but the
dataset upload fails:

    DATASET_CREATE rc 0
    Dataset creation error: The requested title "corpus v3 fineweb" is
    already in use by a notebook.

The kernel's TITLE and the dataset's TITLE were both "corpus v3 <src>".
Kaggle refuses a dataset whose title collides with a notebook. The fix is
a distinct title.

But there is a BETTER path: the shards are already on disk in the kernel
OUTPUT (we have downloaded them). A dataset is just a zip of a directory
with a dataset-metadata.json. So we can upload them from here, with:

  - a title that cannot collide
  - the CORRECT owner account
  - no 8-hour rebuild

THIS IS THE FAST PATH. The kernel's own upload stays in place as a
fallback for the next build, with the fixed title.

Run:
    py -3.13 scripts/upload_corpus_datasets.py --all
    py -3.13 scripts/upload_corpus_datasets.py --source fineweb
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# the account that OWNS each source's kernel (and therefore its dataset)
OWNER = {
    "fineweb": ("main", "karthikeyanv2k"),
    "python": ("acc1", "family-acc1"),
    "wikipedia": ("acc3", "family-acc3"),
    "stories": ("acc4", "family-acc4"),
    "drills": ("main", "karthikeyanv2k"),
    "instructions": ("main", "karthikeyanv2k"),
}

# where the downloaded kernel outputs live
DL_DIR = ROOT / "_dl"

# THE FIX: the dataset title must NOT collide with the kernel's title.
# The kernel is titled "corpus v3 <src>", so the dataset gets
# "corpus v3 <src> data" - and the id "corpus-v3-<src>-data".
#
# We keep the id the training kernels attach as "corpus-v3-<src>"? NO -
# we change BOTH and update the training kernels' dataset_sources.
# Simpler: keep the SLUG the training kernels expect
# (corpus-v3-<src>) and only change the TITLE, which is what Kaggle
# complains about.
TITLE_SUFFIX = " shards"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    srcs = list(OWNER) if a.all else [a.source]
    for src in srcs:
        if not src:
            continue
        alias, owner = OWNER[src]
        slug = f"corpus-v3-{src}"
        # find the downloaded shards
        found = list(ROOT.glob(f"_*/**/shard_{src}_train_u16.bin"))
        if not found:
            found = list((ROOT / "_dl").glob(f"**/shard_{src}_train_u16.bin"))
        if not found:
            print(f"  {src:16s} NO DOWNLOADED SHARD FOUND - skip")
            continue
        train = found[0]
        d = train.parent
        print(f"  {src:16s} {owner}")
        print(f"    shards from {d}")

        stage = ROOT / "_stage" / f"corpus-v3-{src}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        for f in ("shard_%s_train_u16.bin" % src,
                  "shard_%s_eval_u16.bin" % src,
                  "tokenizer-32k-digit.json", "meta.json"):
            p = d / f
            if p.exists():
                shutil.copyfile(p, stage / f)
                print(f"    staged {f} ({p.stat().st_size/1e6:.1f} MB)")

        # THE FIX: a title that cannot collide with the kernel's title
        (stage / "dataset-metadata.json").write_text(json.dumps({
            "title": f"corpus v3 {src}{TITLE_SUFFIX}",
            "id": f"{owner}/{slug}",
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }, indent=2), encoding="utf-8")
        print(f"    title: corpus v3 {src}{TITLE_SUFFIX}")
        print(f"    id:    {owner}/{slug}")

        # upload with the OWNING account's token
        tok = Path.home() / ".kaggle" / _token_file(alias)
        env = dict(os.environ)
        env["KAGGLE_API_TOKEN"] = str(tok)
        r = subprocess.run(
            ["kaggle", "datasets", "create", "-p", str(stage),
             "-r", "zip", "--dir-mode", "zip"],
            capture_output=True, text=True, env=env)
        out = (r.stdout or "") + (r.stderr or "")
        ok = ("successfully created" in out.lower()
              or "dataset creation" in out.lower()
              and "error" not in out.lower())
        print(f"    rc={r.returncode} {'OK' if ok else 'CHECK'}")
        for line in out.strip().splitlines()[-6:]:
            print(f"      {line}")
        print()


def _token_file(alias: str) -> str:
    from kag import ACCOUNTS
    return ACCOUNTS[alias][0]


if __name__ == "__main__":
    main()
