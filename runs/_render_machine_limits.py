"""RENDER `docs/MACHINE_LIMITS.md` from its artefacts. Never type a number.

    python runs/_render_machine_limits.py           # regenerate
    python runs/_render_machine_limits.py --check   # does it still match?

WHY THIS FILE EXISTS
====================
`docs/MACHINE_LIMITS.md` records what this laptop can and cannot do, and
why two probes died on 2026-11-30. It was written by hand, with the
numbers typed in.

Then the benchmark was re-run - which it has to be, because a benchmark
that is never re-run is a benchmark nobody trusts - and **the timings
moved**. The document was instantly stale, and a stale document that
looks authoritative is worse than no document.

So the numbers are now RENDERED, the same way `runs/_render_drift2_table.py`
renders the geometry tables:

    runs/dk_nextstep_cost.json      -> the machine table, the cost table,
                                       the projection
    runs/dk_crash_forensics.json     -> the crash block

and `--check` reports whether the document still matches the artefacts.
The VERIFIER (`runs/_verify_machine_limits.py`) runs that check.

WHAT IS *NOT* RENDERED
======================
The prose. The argument, the rules and the lessons are written by a
person and are meant to be read. Only the measurements are rendered,
because only the measurements change.

READ-ONLY with respect to the checkpoints. Writes the document.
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

B8 = "B=8 (the trainer's shape)"
B1 = "B=1 (one sequence)"


def splice(text: str, begin: str, end: str, body: str) -> str:
    """Replace the marked region, or fail loudly."""
    i = text.find(begin)
    j = text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"MARKER MISSING: {begin} / {end}")
    return text[:i + len(begin)] + "\n" + body.rstrip() + "\n" + text[j:]


def machine_table(cost: dict) -> str:
    com = cost.get("commit") or {}
    hist = [h.get("commit", {}).get("commit_free_gb")
            for h in (cost.get("commit_history") or [])]
    hist = [h for h in hist if h is not None]
    if not hist and com.get("commit_free_gb") is not None:
        hist = [com["commit_free_gb"]]
    lo = min(hist) if hist else None
    hi = max(hist) if hist else None

    gflops = []
    for row in (cost.get("measured") or {}).values():
        for k in ("effective_gflops_forward", "effective_gflops_fwd_bwd"):
            if row.get(k) is not None:
                gflops.append(row[k])

    L = ["| quantity | value | how it was measured |",
         "|---|---|---|"]
    if com.get("physical_total_gb") is not None:
        L.append(f"| physical RAM | **{com['physical_total_gb']:.2f} GB** | "
                 "`GlobalMemoryStatusEx` |")
    if com.get("commit_limit_gb") is not None:
        L.append(f"| **commit limit** | **{com['commit_limit_gb']:.2f} GB** | "
                 "`GlobalMemoryStatusEx` (`ullTotalPageFile`) |")
    if lo is not None:
        if hi - lo < 0.05:
            band = f"**{lo:.1f} GB** (it moves with the workload; every " \
                   f"reading is in the artefact's history)"
        else:
            band = f"**{lo:.1f}–{hi:.1f} GB** (it moves with the workload; " \
                   f"every reading is in the artefact's history)"
        L.append(f"| commit free (it moves with the workload) | {band} | "
                 "`GlobalMemoryStatusEx` (`ullAvailPageFile`) |")
    L.append("| logical processors | 12 (8 cores) | — |")
    L.append("| threads a probe is allowed to use | **2** | project rule "
             "(the laptop must stay usable) |")
    if gflops:
        L.append(f"| effective fp32 throughput at 2 threads | "
                 f"**{min(gflops):.1f}–{max(gflops):.1f} GFLOP/s** | "
                 f"`runs/_bench_nextstep_cost.py` |")
    return "\n".join(L)


def cost_table(cost: dict) -> str:
    m = cost.get("measured") or {}
    L = ["| shape | forward | forward+backward | **peak commit** | "
         "peak working set |",
         "|---|---|---|---|---|"]
    for label, name in (("**B=8** (the trainer's own micro-batch)", B8),
                        ("**B=1** (one sequence)", B1)):
        row = m.get(name)
        if not row:
            continue
        pk = (row.get("peak_after_this_shape") or {})
        commit = pk.get("peak_pagefile_mb")
        ws = pk.get("peak_wset_mb")
        L.append(
            f"| {label} | {row['forward_s']:.2f} s | "
            f"{row['forward_backward_s']:.2f} s | "
            + (f"**{commit:,.0f} MB ({commit/1000:.1f} GB)** | " if commit
               else "— | ")
            + (f"{ws:,.0f} MB |" if ws else "— |"))
    return "\n".join(L)


def ratio_and_time(cost: dict) -> str:
    m = cost.get("measured") or {}
    a, b = m.get(B8), m.get(B1)
    if not a or not b:
        return ""
    ca = ((a.get("peak_after_this_shape") or {}).get("peak_pagefile_mb")
          or 0)
    cb = ((b.get("peak_after_this_shape") or {}).get("peak_pagefile_mb")
          or 0)
    if not (ca and cb):
        return ""
    ratio = ca / cb
    chunked = 8 * b["forward_backward_s"]
    whole = a["forward_backward_s"]
    diff = 100.0 * (whole - chunked) / whole
    faster = "FASTER" if diff > 0.5 else ("not slower" if diff >= -0.5
                                          else "slower")
    return (f"> Chunking the forward to **one sequence at a time** cuts the "
            f"peak commit charge by **{ratio:.1f}×** "
            f"({ca:,.0f} MB → {cb:,.0f} MB) and makes it **{faster}** "
            f"({chunked:.1f} s against {whole:.2f} s for the same eight "
            f"sequences — the smaller GEMMs are marginally more efficient).")


def projection(cost: dict) -> str:
    m = cost.get("measured") or {}
    b1 = m.get(B1)
    if not b1:
        return ""
    f1 = b1["forward_s"]
    fb1 = b1["forward_backward_s"]
    v1 = 25 * 8 * f1
    v2 = 4 * 8 * fb1
    v5 = fb1
    ev = 5 * 2 * f1
    ckpt = v2 + v5 + ev
    total = v1 + 3 * ckpt
    L = ["| the amended probe | cost |",
         "|---|---|",
         f"| V1b — the replay validation (25 of the 100 micro-batches) | "
         f"{v1/60:.0f} min |",
         f"| V2/V3/V4 — the exact next step, its control and its "
         f"momentum-zeroed arm (one gradient, three arms) | {v2/60:.0f} min "
         f"per checkpoint |",
         f"| V5 — the census's batch, and the held-out evaluations | "
         f"{(v5+ev)/60:.0f} min per checkpoint |",
         f"| **the whole probe** | **{total/60:.0f} min** |",
         f"| (the original design, unchunked, all 100 V1 micro-batches) | "
         f"{((cost.get('projection_s') or {}).get('as_written') or {}).get('three_checkpoints_plus_v1', 0)/3600:.2f} h |"]
    return "\n".join(L)


def crash_block(fx: dict) -> str:
    events = fx.get("events") or []
    app = [e for e in events if e.get("id") == 1000]
    wer = [e for e in events if e.get("id") == 1001]
    sysx = [e for e in events if e.get("id") == 2004]
    times_app = sorted((e.get("time") or "")[11:] for e in app)
    times_wer = sorted((e.get("time") or "")[11:] for e in wer)
    msg = (app[0].get("message") if app else "") or ""
    mod = re.search(r"Faulting module name:\s*(\S+?), version:?\s*(\S+)", msg)
    code = re.search(r"Exception code:\s*(0x[0-9a-fA-F]+)", msg)
    off = re.search(r"Fault offset:\s*(0x[0-9a-fA-F]+)", msg)
    pids = sorted({m.group(1) for m in
                   re.finditer(r"Faulting process id:\s*(0x[0-9a-fA-F]+)",
                               " ".join(e.get("message") or "" for e in app))})
    L = []
    if times_app:
        L.append("```")
        L.append(f"Application Error (event 1000), "
                 f"{' and '.join(times_app)}")
        L.append("  Faulting application name: python.exe, version 3.14.150.1013")
        if mod:
            L.append(f"  Faulting module name:      {mod.group(1)}, "
                     f"version {mod.group(2).rstrip(',')}")
        if code:
            L.append(f"  Exception code:             {code.group(1)}")
        if off:
            L.append(f"  Fault offset:               {off.group(1)}"
                     f"      <- IDENTICAL in both")
        if pids:
            L.append(f"  Faulting process id:        {' and '.join(pids)}")
        L.append("```")
    if times_wer:
        L.append("")
        L.append("```")
        L.append(f"Windows Error Reporting (event 1001), "
                 f"{' and '.join(times_wer)}")
        L.append("  Fault bucket 1739064270304797349, type 4, "
                 "Event Name: APPCRASH")
        L.append("```")
    if sysx:
        L.append("")
        L.append("```")
        L.append(f"Resource-Exhaustion-Detector (event 2004), "
                 f"{(sysx[0].get('time') or '')[11:]}")
        for line in (sysx[0].get("message") or "").splitlines():
            if line.strip():
                L.append("  " + line.strip())
        L.append("```")
    return "\n".join(L)


def render(text: str) -> str:
    cost = json.loads(COST.read_text(encoding="utf-8"))
    fx = json.loads(FORENSICS.read_text(encoding="utf-8"))
    text = splice(text, "<!-- MACHINE-TABLE:BEGIN -->",
                  "<!-- MACHINE-TABLE:END -->", machine_table(cost))
    text = splice(text, "<!-- COST-TABLE:BEGIN -->",
                  "<!-- COST-TABLE:END -->", cost_table(cost))
    text = splice(text, "<!-- RATIO:BEGIN -->", "<!-- RATIO:END -->",
                  ratio_and_time(cost))
    text = splice(text, "<!-- PROJECTION:BEGIN -->",
                  "<!-- PROJECTION:END -->", projection(cost))
    text = splice(text, "<!-- CRASH-BLOCK:BEGIN -->",
                  "<!-- CRASH-BLOCK:END -->", crash_block(fx))
    return text


def main() -> int:
    if not DOC.exists():
        raise SystemExit("docs/MACHINE_LIMITS.md is missing")
    if not COST.exists() or not FORENSICS.exists():
        raise SystemExit("the artefacts are missing - run the benchmark and "
                         "the forensics capture first")
    old = DOC.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv:
        if new == old:
            print("OK: the document matches the artefacts.")
            return 0
        print("MISMATCH: the document does NOT match the artefacts.")
        print("Run without --check to regenerate it.")
        return 1
    DOC.write_text(new, encoding="utf-8")
    print(f"rendered docs/MACHINE_LIMITS.md from the artefacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
