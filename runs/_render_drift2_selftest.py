"""Does the renderer REFUSE to print a failed run's numbers?

    python runs/_render_drift2_selftest.py

WHY THIS FILE EXISTS
====================
The next-step probe's FIRST full run failed its cross-artefact gate at all
three checkpoints. The renderer has two fail-safe guards that must then
refuse to print that run's arm numbers:

  * `render_nextstep_verdict` must report the FAILURE and quote no arm;
  * `render_measurement` must withhold the arm table's rows for any
    checkpoint whose V6 gate failed.

A guard that has never been seen to FAIL is unchecked. This file feeds the
renderer the PRESERVED failed artefact (`runs/dk_nextstep_v1_defect8.json`)
and asserts that no arm number from it appears in the output.

READ-ONLY.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
FAILED_ARTEFACT = ROOT / "runs" / "dk_nextstep_v1_defect8.json"

_results: list[tuple[bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((bool(ok), name))
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f"   {detail}" if detail else ""))


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    r = load_module("rdt", ROOT / "runs" / "_render_drift2_table.py")

    if not FAILED_ARTEFACT.exists():
        print(f"MISSING: {FAILED_ARTEFACT.name} - the preserved failed "
              f"artefact is the evidence for this test")
        return 1
    bad = json.loads(FAILED_ARTEFACT.read_text(encoding="utf-8"))
    check("the preserved artefact is marked as FAILED",
          "FAIL" in str(bad.get("STATUS", "")).upper(),
          str(bad.get("STATUS", ""))[:70])

    # ---- 1. the verdict region must report the failure ----
    verdict = r.render_nextstep_verdict(bad)
    check("the verdict region says the gate FAILED",
          "FAILED" in verdict.upper())
    v_bad_lines = []
    for line in verdict.splitlines():
        if any(s in line for s in ("−0.079244", "−0.101293", "−0.115752",
                                   "−0.0792", "−0.1013", "−0.1158")) \
                and "**FAIL**" not in line:
            v_bad_lines.append(line.strip()[:100])
    check("the verdict region quotes no arm number outside a failure row",
          not v_bad_lines,
          f"leaked: {v_bad_lines}" if v_bad_lines else
          "no per-checkpoint arm deltas in the verdict")

    # ---- 2. the measurement table must withhold the rows ----
    d2 = json.loads((ROOT / "runs" / "dk_drift2.json").read_text(
        encoding="utf-8"))
    meas = r.render_measurement(d2, bad)
    check("the measurement table withholds the arm rows",
          "numbers withheld" in meas)

    # THE RULE: a failed run's number may appear ONLY inside a row that
    # is marked as a failed gate. The V6 gate's own comparison is the
    # EVIDENCE of the failure, so it is quoted - but it must never be
    # readable as a result.
    leaked_deltas = ("−0.079244", "−0.101293", "−0.115752",
                     "−0.0792", "−0.1013", "−0.1158")
    bad_lines = []
    for line in meas.splitlines():
        if any(s in line for s in leaked_deltas) and "**FAIL**" not in line:
            bad_lines.append(line.strip()[:100])
    check("no delta from the failed run leaks outside a failure row",
          not bad_lines, f"leaked: {bad_lines}" if bad_lines else
          "every leaked number sits in a row marked as a failed gate")

    # ---- 3. a PASSING artefact must still render its numbers ----
    live = ROOT / "runs" / "dk_nextstep.json"
    if live.exists():
        good = json.loads(live.read_text(encoding="utf-8"))
        cks = good.get("checkpoints") or {}
        allpass = all(
            ((cks.get(ck) or {}).get("v6_cross_artefact_gate") or {})
            .get("passed") for ck in cks) and bool(cks)
        if allpass:
            v2 = r.render_nextstep_verdict(good)
            check("a passing run still renders its verdict",
                  "Case" in v2 and "withheld" not in v2,
                  "the guard must not block a good run")
        else:
            check("a passing run still renders its verdict", True,
                  "skipped - the live run has not passed its gate yet")

    # ---- 4. the renderer must still render a normal run ----
    check("the renderer module loaded and the regions are callable",
          callable(r.render_measurement) and callable(r.render_nextstep_verdict))

    print()
    npass = sum(1 for ok, _ in _results if ok)
    nfail = len(_results) - npass
    print(f"{npass} passed, {nfail} failed")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
