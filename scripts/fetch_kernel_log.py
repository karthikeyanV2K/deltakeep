"""Fetch the log of a COMPLETED corpus kernel - the log IS available now.

WHY THIS FILE
-------------
`kaggle kernels output` downloads EVERYTHING (1-2 GB of shards) and the
download keeps getting interrupted, leaving the log file empty.

The Kaggle API serves a SINGLE output file at:
    /api/v1/kernels/output/<owner>/<slug>/<filename>

Earlier this 404'd because I guessed the log's filename. The right name is
what `kernels output` prints in its "Downloading X to ..." lines - and
that was the SHARDS, not a log. The log is at:
    /api/v1/kernels/output/<owner>/<slug>/<slug>.log
which 404'd, so the real path must be different.

So: we ask the API for the kernel's output FILE LIST first, then fetch
the log by its real name.

Run:
    py -3.13 scripts/fetch_kernel_log.py acc1 family-acc1/corpus-v3-python
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))


def token_for(alias: str) -> str:
    from kag import ACCOUNTS
    p = Path.home() / ".kaggle" / ACCOUNTS[alias][0]
    t = p.read_text(encoding="utf-8").strip()
    if t.startswith("{"):
        j = json.loads(t)
        for k in ("access_token", "token", "value"):
            if k in j:
                return str(j[k])
    return t


def api(alias: str, url: str) -> requests.Response:
    h = {"Authorization": f"Bearer {token_for(alias)}"}
    return requests.get(url, headers=h, timeout=90)


def list_output_files(alias: str, owner: str, slug: str) -> list[str]:
    """The output file list, from the kernels API."""
    for url in (
        f"https://www.kaggle.com/api/v1/kernels/output/{owner}/{slug}",
        f"https://www.kaggle.com/api/i/kernels.KernelsService/GetKernelOutput",
    ):
        try:
            r = api(alias, url)
        except Exception:
            continue
        if r.status_code != 200:
            continue
        try:
            j = r.json()
        except Exception:
            continue
        files = []
        if isinstance(j, list):
            files = [f.get("name", "") for f in j if isinstance(f, dict)]
        elif isinstance(j, dict):
            for key in ("files", "outputFiles", "datasetFiles"):
                if key in j and isinstance(j[key], list):
                    files = [f.get("name", "") if isinstance(f, dict) else str(f)
                             for f in j[key]]
        if files:
            return files
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("alias")
    ap.add_argument("slug", help="owner/slug")
    ap.add_argument("--grep", default="")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    owner, slug = a.slug.split("/", 1)
    files = list_output_files(a.alias, owner, slug)
    print(f"output files: {files}")
    print()

    # the log is the .log file
    cands = [f for f in files if f.endswith(".log")]
    if not cands:
        cands = [f"{slug}.log"]
    text = ""
    for f in cands:
        url = (f"https://www.kaggle.com/api/v1/kernels/output/"
               f"{owner}/{slug}/{f}")
        try:
            r = api(a.alias, url)
        except Exception as e:
            print(f"  {f}: {type(e).__name__}")
            continue
        if r.status_code == 200:
            text = r.text
            print(f"  fetched {f} ({len(text):,} chars)")
            break
        else:
            print(f"  {f}: HTTP {r.status_code}")

    if not text:
        print("\nno log available")
        return

    out = ROOT / "runs" / f"log_{slug}.txt"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    print()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            print(line[:400])
            continue
        d = (rec.get("data") or "").strip()
        if not d:
            continue
        if a.grep:
            import re
            if not re.search(a.grep, d, re.IGNORECASE):
                continue
        print(d[:500])


if __name__ == "__main__":
    main()
