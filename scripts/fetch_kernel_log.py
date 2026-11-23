"""Download just the LOG of a corpus kernel (not the shards) and read it.

WHY
---
The 6 corpus kernels report COMPLETE, but no corpus-v3 dataset exists on
any account. So either the upload block never ran, or it ran and failed.
The log is the only place that can tell us which.

`kaggle kernels output` downloads EVERYTHING in the kernel output - which
for these kernels is 1-2 GB of shards. The download keeps getting
interrupted, and the log file is left empty.

This script uses the Kaggle API directly to fetch just the log file
(`/api/v1/kernels/output/<owner>/<slug>/<file>`), which is a few hundred
KB.

Run:
    py -3.13 scripts/fetch_kernel_log.py main karthikeyanv2k/corpus-v3-fineweb
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def token_for(alias: str) -> str:
    """The access token for an account alias."""
    from kag import ACCOUNTS
    fname = ACCOUNTS[alias][0]
    p = Path.home() / ".kaggle" / fname
    t = p.read_text(encoding="utf-8").strip()
    # the token file may be JSON or a bare token
    if t.startswith("{"):
        try:
            j = json.loads(t)
            for k in ("access_token", "token", "value"):
                if k in j:
                    return str(j[k])
        except json.JSONDecodeError:
            pass
    return t


def fetch(alias: str, owner: str, slug: str, fname: str) -> str:
    url = (f"https://www.kaggle.com/api/v1/kernels/output/"
           f"{owner}/{slug}/{fname}")
    tok = token_for(alias)
    headers = {"Authorization": f"Bearer {tok}"}
    r = requests.get(url, headers=headers, timeout=120)
    if r.status_code != 200:
        return f"HTTP {r.status_code}: {r.text[:300]}"
    return r.text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("alias")
    ap.add_argument("slug", help="owner/slug")
    ap.add_argument("--file", default="")
    ap.add_argument("--grep", default="DATASET|staged|kaggle|Traceback|Error|"
                                     "error|BUILD_DONE|BUILD_RC|META")
    a = ap.parse_args()

    owner, slug = a.slug.split("/", 1)
    fname = a.file or f"{slug}.log"
    text = fetch(a.alias, owner, slug, fname)
    out = ROOT / "runs" / f"log_{slug}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text):,} chars)")
    print()
    # the log is JSON lines
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(line[:300])
            continue
        data = rec.get("data", "")
        s = data.strip()
        if not s:
            continue
        if a.grep:
            import re
            if not re.search(a.grep, s, re.IGNORECASE):
                continue
        print(s[:400])


if __name__ == "__main__":
    main()
