"""Poll the project status on a loop and log it — the background monitor.

WHY A SEPARATE POLLER
---------------------
`status.py` is a one-shot report. The project moves on its own (corpus
kernels -> datasets -> watcher fires the arms -> ARM 1 finishes -> ARM 3
fires). Each of those transitions is a moment worth catching, because some
of them need a human (a failed kernel, a quota surprise, a gate that
tripped).

So this poller writes a timestamped status line every cycle to
runs/poll.log, and it RECORDS TRANSITIONS — when the dataset count goes
from 0 to 6, when an arm goes from "not pushed" to "RUNNING", when a
kernel goes to COMPLETE or ERROR. The transitions are the signal; the
steady state is noise.

Run:
    py -3.13 scripts/poll_loop.py --interval 300
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

OUT = ROOT / "runs" / "poll.log"
TRANS = ROOT / "runs" / "transitions.log"
OUT.parent.mkdir(parents=True, exist_ok=True)

CORPUS = [
    ("main", "corpus-v3-fineweb"),
    ("main", "corpus-v3-python"),
    ("main", "corpus-v3-wikipedia"),
    ("main", "corpus-v3-stories"),
    ("main", "corpus-v3-drills"),
    ("main", "corpus-v3-instructions"),
]
CORPUS_DATASETS = {
    "fineweb": ("main", "karthikeyanv2k/corpus-v3-fineweb-data"),
    "python": ("main", "karthikeyanv2k/corpus-v3-python-data"),
    "wikipedia": ("main", "karthikeyanv2k/corpus-v3-wikipedia-data"),
    "stories": ("main", "karthikeyanv2k/corpus-v3-stories-data"),
    "drills": ("main", "karthikeyanv2k/corpus-v3-drills-data"),
    "instructions": ("main", "karthikeyanv2k/corpus-v3-instructions-data"),
}
ARMS = [
    ("main", "dk-pretrain-s13"),
    ("main", "dk-pretrain-s7331"),
    ("main", "dk-pretrain-seat"),
    ("main", "dk-sft"),
]


def kstatus(alias, owner, slug):
    rc, out = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
    if rc != 0:
        return "-"
    m = re.search(r'has status "KernelWorkerStatus\.(\w+)"', out)
    return m.group(1) if m else "?"


def dsets(alias):
    rc, out = kag(alias, ["datasets", "list", "-m", "-v", "--page-size", "100"])
    if rc != 0:
        return set()
    r = set()
    for line in out.splitlines():
        s = line.strip()
        if s and "," in s:
            f = s.split(",")[0].strip()
            if "/" in f and f.lower() not in ("ref", "id"):
                r.add(f)
    return r


def snapshot() -> dict:
    snap = {"corpus": {}, "datasets": {}, "arms": {}}
    for alias, slug in CORPUS:
        snap["corpus"][slug] = kstatus(alias, ACCOUNT_OWNER[alias], slug)
    for name, (alias, slug) in CORPUS_DATASETS.items():
        snap["datasets"][name] = slug in dsets(alias)
    for alias, slug in ARMS:
        snap["arms"][slug] = kstatus(alias, ACCOUNT_OWNER[alias], slug)
    return snap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--cycles", type=int, default=0,
                    help="0 = forever")
    a = ap.parse_args()

    prev = None
    n = 0
    while True:
        n += 1
        try:
            snap = snapshot()
        except Exception as e:
            snap = {"error": f"{type(e).__name__}: {e}"}

        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(f"{ts} {json.dumps(snap)}\n")

        # ---- detect transitions -------------------------------------
        if prev is not None:
            for section in ("corpus", "datasets", "arms"):
                for k, v in snap.get(section, {}).items():
                    old = prev.get(section, {}).get(k)
                    if old != v:
                        msg = (f"{ts}  {section}.{k}: {old} -> {v}")
                        with open(TRANS, "a", encoding="utf-8") as f:
                            f.write(msg + "\n")
                        print(msg, flush=True)
        prev = snap

        if a.cycles and n >= a.cycles:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

