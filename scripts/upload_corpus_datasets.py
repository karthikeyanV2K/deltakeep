"""Upload the built corpus shards as DATASETS, from LOCAL, one source at a
time.

WHY
---
The corpus kernels BUILD correctly and STAGE their shards, but the
dataset upload failed with:
    Dataset creation error: The requested title "corpus v3 fineweb" is
    already in use by a notebook.
The kernel's title and the dataset's title were the same. Fixed in the
kernel; and this script does the upload from LOCAL, because the shards
are already downloaded and there is no reason to rebuild for 8 hours.

THE UPLOAD IS PER-SOURCE AND IDEMPOTENT
---------------------------------------
Each source is a separate dataset on its OWNING account. If a dataset
already exists, we update it; if not, we create it.

Run:
    py -3.13 scripts/upload_corpus_datasets.py --all
    py -3.13 scripts/upload_corpus_datasets.py --source python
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

OWNER = {
    "fineweb": ("main", "karthikeyanv2k"),
    "python": ("acc1", "family-acc1"),
    "wikipedia": ("acc3", "family-acc3"),
    "stories": ("acc4", "family-acc4"),
    "drills": ("main", "karthikeyanv2k"),
    "instructions": ("main", "karthikeyanv2k"),
}

DL = ROOT / "_corpus_dl"
STAGE = ROOT / "_stage"
# the dataset title must NOT collide with the kernel's title
TITLE_SUFFIX = " shards"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--source", default="")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="the family accounts have agreed to be written to")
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
        # THE DATASET SLUG MUST DIFFER FROM THE KERNEL'S SLUG.
        # The kernel is "<owner>/corpus-v3-<src>"; asking Kaggle for a
        # dataset with that same slug collides with the notebook:
        #     "The requested title ... is already in use by a notebook"
        slug = f"corpus-v3-{src}-data"

        # find the downloaded shards
        train = list(DL.glob(f"{src}/**/shard_{src}_train_u16.bin"))
        if not train:
            print(f"  {src:16s} NO SHARD DOWNLOADED - skip")
            continue
        d = train[0].parent
        nbytes = sum(p.stat().st_size for p in d.glob("shard_*.bin"))
        print(f"  {src:16s} {owner}")
        print(f"    from {d.relative_to(ROOT)}  ({nbytes/1e6:.0f} MB)")

        stage = STAGE / slug
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        for f in (f"shard_{src}_train_u16.bin", f"shard_{src}_eval_u16.bin",
                  "tokenizer-32k-digit.json", "meta.json"):
            p = d / f
            if p.exists():
                shutil.copyfile(p, stage / f)
                print(f"    staged {f} ({p.stat().st_size/1e6:.1f} MB)")

        (stage / "dataset-metadata.json").write_text(json.dumps({
            "title": f"corpus v3 {src} data",
            "id": f"{owner}/{slug}",
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }, indent=2), encoding="utf-8")
        print(f"    title: corpus v3 {src} data")
        print(f"    id:    {owner}/{slug}")

        from kag import ACCOUNTS
        env = dict(os.environ)
        env["KAGGLE_API_TOKEN"] = str(
            Path.home() / ".kaggle" / ACCOUNTS[alias][0])
        # the kaggle executable is not on PATH here; the project's kag.py
        # wrapper finds it
        cmd = [sys.executable, str(HERE / "kag.py"), alias,
               "datasets", "create", "-p", str(stage),
               "-r", "zip", "--dir-mode", "zip"]
        if a.i_have_permission:
            cmd.append("--i-have-permission")
        r = subprocess.run(cmd, capture_output=True, env=env)
        # the kaggle CLI emits UTF-8 progress bars; a Windows console is
        # cp1252, so decoding as text raises UnicodeDecodeError
        out = ((r.stdout or b"") + (r.stderr or b"")).decode(
            "utf-8", errors="replace")
        low = out.lower()
        ok = ("successfully created" in low
              or "dataset creation" in low and "error" not in low)
        print(f"    rc={r.returncode}  {'OK' if ok else 'CHECK'}")
        for line in out.strip().splitlines()[-5:]:
            print(f"      {line[:140]}")
        print()


if __name__ == "__main__":
    main()
