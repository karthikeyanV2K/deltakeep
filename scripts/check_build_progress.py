"""Is the corpus build actually PROGRESSING, or stuck?

WHY THIS CHECK
--------------
All 6 kernels report RUNNING. But RUNNING is a status, not progress. A
kernel can sit in RUNNING forever - stuck on a network read, waiting on a
lock, or thrashing.

The previous build took ~6h for the monolithic version (every source).
The isolated version builds ONE source per kernel, so it should be
FASTER - but the fineweb one still has to stream 480M tokens of prose.

So the question is: is the log advancing? We fetch the log's tail and
look for the newest timestamp and the newest progress line.

Run:
    py -3.13 scripts/check_build_progress.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

KERNELS = [
    ("main", "karthikeyanv2k", "corpus-v3-fineweb"),
    ("main", "karthikeyanv2k", "corpus-v3-python"),
    ("main", "karthikeyanv2k", "corpus-v3-wikipedia"),
    ("main", "karthikeyanv2k", "corpus-v3-stories"),
    ("main", "karthikeyanv2k", "corpus-v3-drills"),
    ("main", "karthikeyanv2k", "corpus-v3-instructions"),
]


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


def fetch_log(alias: str, owner: str, slug: str) -> list[dict]:
    """The log records, newest last. Uses the API's log endpoint."""
    url = (f"https://www.kaggle.com/api/v1/kernels/output/"
           f"{owner}/{slug}/{slug}.log")
    h = {"Authorization": f"Bearer {token_for(alias)}"}
    try:
        r = requests.get(url, headers=h, timeout=90)
    except Exception:
        return []
    if r.status_code != 200:
        return []
    out = []
    for line in r.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            out.append({"data": line})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="", help="only this slug")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    now = time.time()
    print("=" * 76)
    print("IS THE CORPUS BUILD PROGRESSING?")
    print("=" * 76)
    print()
    print(f"  {'kernel':26s} {'records':>8s} {'newest age':>12s}  "
          f"{'last progress line'}")
    print("  " + "-" * 72)

    for alias, owner, slug in KERNELS:
        if a.kernel and slug != a.kernel:
            continue
        recs = fetch_log(alias, owner, slug)
        if not recs:
            print(f"  {slug:26s} {'-':>8s} {'no log yet':>12s}  "
                  f"(the log is written at the end, or the download failed)")
            continue
        newest_t = max((r.get("time", 0) for r in recs), default=0)
        age_min = (now - newest_t) / 60 if newest_t else -1
        # the last line that looks like progress
        last = ""
        for r in reversed(recs):
            d = (r.get("data") or "").strip()
            if d and ("[" in d or "tok" in d or "docs" in d
                      or "instruction" in d or "pairs" in d):
                last = d.replace("\n", " ")[:44]
                break
        print(f"  {slug:26s} {len(recs):>8,} {age_min:>10.1f}m  {last}")

    print()
    print("  HOW TO READ IT:")
    print("    'no log yet'  - normal early on. Kaggle writes the log as")
    print("                    the kernel runs, but the API may not serve")
    print("                    a partial one.")
    print("    a large 'newest age' - the log has not advanced recently.")
    print("                    That is the STUCK signal.")
    print()
    print("  The authoritative check is the kernel STATUS flipping to")
    print("  COMPLETE (and the dataset appearing). The watcher polls that")
    print("  every 5 minutes and fires the arms automatically.")


if __name__ == "__main__":
    main()
