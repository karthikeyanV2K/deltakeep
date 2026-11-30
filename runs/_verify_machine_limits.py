"""Check `docs/MACHINE_LIMITS.md` against the artefacts it claims to describe.

    python runs/_verify_machine_limits.py

WHY THIS FILE EXISTS
====================
`docs/MACHINE_LIMITS.md` explains why two probes died on 2026-11-30 and
what this laptop can actually do. Every number in it was, until this
script existed, **transcribed prose** - and transcribed prose drifts from
the thing it describes. This project has been bitten by that repeatedly.

So the document is checked against TWO artefacts:

  * `runs/dk_nextstep_cost.json`  - the MEASURED cost of the probe: the
    commit limit, the physical RAM, the per-shape wall-clock times, the
    peak commit charge and the effective throughput.
  * `runs/dk_crash_forensics.json` - the Windows event log itself: the
    exception code, the fault offset, the two PIDs' commit usage and the
    timestamps.

THE RULES THIS FILE FOLLOWS (they are the project's own)
=========================================================
1. **A check that cannot fail is not a check.** Every check below reads
   the ARTEFACT and compares it with the DOCUMENT; if the document is
   edited to a wrong number, this script fails.
2. **The unknown case is a failure.** If an artefact is missing, that is
   a FAILURE, not a skip.
3. **Do not type a number an artefact can produce.** That is why this
   script exists.

EXIT CODE
=========
0 = every check passed. 1 = at least one check failed.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "MACHINE_LIMITS.md"
COST = ROOT / "runs" / "dk_nextstep_cost.json"
FORENSICS = ROOT / "runs" / "dk_crash_forensics.json"

_results: list[tuple[bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((bool(ok), name))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"   {detail}" if detail else ""))


def main() -> int:
    print("=" * 74)
    print("CHECKING docs/MACHINE_LIMITS.md AGAINST ITS ARTEFACTS")
    print("=" * 74)

    # ---- the document must be RENDERED from the artefacts, not typed ----
    import subprocess
    p = subprocess.run([sys.executable,
                        str(ROOT / "runs" / "_render_machine_limits.py"),
                        "--check"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    r_out = (p.stdout or "") + (p.stderr or "")
    check("the document is rendered from the artefacts (not typed by hand)",
          p.returncode == 0 and "OK:" in r_out,
          next((l.strip() for l in r_out.splitlines()
                if "OK:" in l or "MISMATCH" in l), f"rc={p.returncode}"))

    if not DOC.exists():
        check("docs/MACHINE_LIMITS.md exists", False, "the file is missing")
        return report()
    doc = DOC.read_text(encoding="utf-8")

    # ---------------- the cost artefact ----------------
    if not COST.exists():
        check("runs/dk_nextstep_cost.json exists", False,
              "run runs/_bench_nextstep_cost.py")
        return report()
    cost = json.loads(COST.read_text(encoding="utf-8"))
    m = cost.get("measured") or {}
    check("the cost artefact has both shapes",
          "B=8 (the trainer's shape)" in m and "B=1 (one sequence)" in m,
          f"measured: {sorted(m)}")

    com = cost.get("commit") or {}
    limit = com.get("commit_limit_gb")
    phys = com.get("physical_total_gb")
    if limit is not None:
        check("the commit limit is in the document",
              f"{limit:.2f} GB" in doc, f"{limit:.2f} GB")
    if phys is not None:
        check("the physical RAM is in the document",
              f"{phys:.2f} GB" in doc, f"{phys:.2f} GB")

    free = com.get("commit_free_gb")
    hist = cost.get("commit_history") or []
    if free is not None:
        # The document quotes the commit headroom, which MOVES with the
        # workload. It may be rendered as a single value or as a band. The
        # check is that the artefact's HISTORY supports what the document
        # claims - not that this instant's reading happens to match, which
        # would make the check a coin flip.
        readings = [h.get("commit", {}).get("commit_free_gb") for h in hist]
        readings = [r for r in readings if r is not None]
        # scope the search to the COMMIT-FREE ROW: a loose regex finds the
        # first bold "N GB" in the document, which is the physical RAM.
        row = next((l for l in doc.splitlines()
                    if "commit free" in l.lower()), "")
        band = re.search(r"\*\*([\d.]+)(?:[–-]([\d.]+))? GB\*\*", row)
        if band:
            lo = float(band.group(1))
            hi = float(band.group(2)) if band.group(2) else lo
            # the document is rendered to ONE decimal place, so a reading
            # may sit half a rounding step outside the quoted value
            tol = 0.06
            ok = (any(lo - tol <= r <= hi + tol for r in readings)
                  if readings else False)
            check("the commit headroom in the document is supported by the "
                  "artefact's history",
                  ok, (f"document {lo}-{hi} GB, readings "
                       f"{[round(r, 2) for r in readings]}"))
        else:
            check("the commit headroom is in the document", False,
                  f"no value found in the row: {row!r}")

    b8 = m.get("B=8 (the trainer's shape)") or {}
    b1 = m.get("B=1 (one sequence)") or {}
    for label, row, keys in (("B=8", b8, ("forward_backward_s",)),
                             ("B=1", b1, ("forward_backward_s",))):
        if not row:
            continue
        for k in keys:
            v = row.get(k)
            if v is None:
                continue
            check(f"the {label} forward+backward time is in the document",
                  f"{v:.2f} s" in doc, f"{v:.2f} s")
        pk = (row.get("peak_after_this_shape") or {}).get("peak_pagefile_mb")
        if pk is not None:
            check(f"the {label} peak commit is in the document",
                  f"{pk:,.0f} MB" in doc or f"{pk/1024:.1f} GB" in doc,
                  f"{pk:,.0f} MB = {pk/1024:.1f} GB")

    # ---------------- the crash forensics ----------------
    if not FORENSICS.exists():
        check("runs/dk_crash_forensics.json exists", False,
              "run runs/_capture_crash_forensics.py")
        return report()
    fx = json.loads(FORENSICS.read_text(encoding="utf-8"))
    events = fx.get("events") or []
    check("the forensics artefact has the crash events", len(events) >= 3,
          f"{len(events)} event(s)")

    codes = set()
    offsets = set()
    pids = set()
    times = set()
    for e in events:
        msg = e.get("message") or ""
        codes |= set(re.findall(r"Exception code:\s*(0x[0-9a-fA-F]+)", msg))
        offsets |= set(re.findall(r"Fault offset:\s*(0x[0-9a-fA-F]+)", msg))
        pids |= set(re.findall(r"Faulting process id:\s*(0x[0-9a-fA-F]+)", msg))
        times.add(e.get("time") or "")
        for n in re.findall(r"python\.exe \((\d+)\) consumed (\d+) bytes", msg):
            pids.add(n[0])
            pids.add(n[1])
    # the document writes byte counts with thousands separators, so the
    # comparison is against a comma-stripped copy
    doc_nc = doc.replace(",", "")
    check("the exception code is in the document",
          all(c.lower() in doc.lower() for c in codes) if codes else False,
          ",".join(sorted(codes)))
    check("the fault offset is in the document",
          all(o.lower() in doc.lower() for o in offsets) if offsets else False,
          ",".join(sorted(offsets)))
    check("the fault offset is IDENTICAL in both crashes (the evidence "
          "that the fault was in the machine, not in either probe)",
          len(offsets) == 1, ",".join(sorted(offsets)))
    big = [n for n in pids if len(n) > 6]
    check("the per-process commit usage is in the document",
          bool(big) and all(n in doc_nc for n in big),
          ",".join(sorted(big)))
    check("the crash timestamps are in the document",
          all(t[11:] in doc for t in times if t),
          ",".join(sorted(t[11:] for t in times if t)))

    # ---------------- the rules the document states ----------------
    for phrase in ("one heavy probe at a time",
                   "python -u",
                   "commit charge"):
        check(f"the document states the rule: '{phrase}'",
              phrase.lower() in doc.lower())

    return report()


def report() -> int:
    n_pass = sum(1 for ok, _ in _results if ok)
    n_fail = len(_results) - n_pass
    print()
    print("=" * 74)
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        for ok, name in _results:
            if not ok:
                print(f"  FAILED: {name}")
        return 1
    print("The machine-limits document matches its artefacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
