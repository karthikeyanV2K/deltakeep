"""Append-only run ledger.

ONE RULE: every arm appends one JSON line here. Nothing rewrites a line. The
file is the raw record; `docs/LEDGER.md` holds the meaning.

This is the cure for the dfvm incident where a verdict was written from a
sparse log tail (21 of 22 logged events were off-domain, producing a false
"the pointer never learned"). Every eval writes a row HERE, with the metric
name, the value, the domain, the arm, and whether it was measured on-domain.

Usage:
    from ledger import record
    record(arm="dk-sft-s1337", metric="call_exact", value=0.81,
           domain="toolcall", control="dk-base-s1337", on_domain=True,
           note="42-probe, same seed, dfvm grading")

    # or from CLI
    py -3.13 scripts/ledger.py --arm dk-sft --metric call_exact --value 0.81
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

LEDGER = Path(os.environ.get("DK_LEDGER", "X:/Ai/Temp/deltakeep/runs/ledger.jsonl"))


def record(arm: str, metric: str, value, *, domain: str = "",
           control: str = "", on_domain: bool = True,
           seed: int | None = None, steps: int | None = None,
           note: str = "", extra: dict | None = None) -> dict:
    """Append one measurement. Returns the row that was written."""
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(),
        "arm": arm,
        "metric": metric,
        "value": value,
        "domain": domain,
        "control": control,
        "on_domain": bool(on_domain),
        "seed": seed,
        "steps": steps,
        "note": note,
    }
    if extra:
        row["extra"] = extra
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read_all() -> list[dict]:
    if not LEDGER.exists():
        return []
    rows = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--metric", required=True)
    ap.add_argument("--value", required=True)
    ap.add_argument("--domain", default="")
    ap.add_argument("--control", default="")
    ap.add_argument("--off-domain", action="store_true",
                    help="mark the metric as measured OFF its natural domain "
                         "(this is how dfvm's false flat line got caught)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--note", default="")
    ap.add_argument("--show", action="store_true", help="print the whole ledger")
    a = ap.parse_args()

    if a.show:
        for r in read_all():
            print(json.dumps(r, ensure_ascii=False))
        return

    v = a.value
    try:
        v = float(v)
    except ValueError:
        pass

    row = record(a.arm, a.metric, v, domain=a.domain, control=a.control,
                 on_domain=not a.off_domain, seed=a.seed, steps=a.steps,
                 note=a.note)
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
