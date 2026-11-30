"""An INDEPENDENT check that the next-step probe's numbers are in the document.

    python runs/_verify_nextstep_claims.py

WHY THIS FILE EXISTS
====================
`runs/_render_drift2_table.py` renders the next-step table into
`docs/PRETRAIN_DIVERGENCE.md` from `runs/dk_nextstep.json`, and its
`--check` mode proves the document still matches. That is one reading.

This is the SECOND reading, done independently: it reads the artefact
again, formats the numbers with its own code, and requires the document to
contain them. Two independent readings of the same artefact against the
same document.

The reason is this project's own experience: a rendered table can agree
with its artefact and still be attached to a claim the artefact does not
support. The **V6 cross-artefact gate** is the important one here - if the
probe's comparison arm does not reproduce the OTHER probe's census arm,
then the probe's optimiser-state handling is wrong and everything it says
- including its headline arm - is void. This script checks that the
document reports that gate's verdict.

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
DOC = ROOT / "docs" / "PRETRAIN_DIVERGENCE.md"
NEXT = ROOT / "runs" / "dk_nextstep.json"
DRIFT2 = ROOT / "runs" / "dk_drift2.json"

CK = ("step_1000.pt", "step_1250.pt", "step_1500.pt")
SHORT = {"step_1000.pt": "step 1000", "step_1250.pt": "step 1250",
         "step_1500.pt": "step 1500"}

_results: list[tuple[bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _results.append((bool(ok), name))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"   {detail}" if detail else ""))


def signed(x: float, nd: int = 4) -> str:
    """The project's number format: an explicit sign, and a typographic
    minus (the document uses U+2212, not ASCII '-')."""
    if x is None:
        return "n/a"
    return ("+" if x >= 0 else "−") + f"{abs(float(x)):.{nd}f}"


def tol_for(nd: int) -> float:
    """The tolerance a number written to `nd` decimal places can carry."""
    return 0.51 * (10.0 ** (-nd))


def claim(doc: str, name: str, literal: str, value: float, nd: int) -> None:
    """The document must contain the literal AND the literal must match the
    artefact's value to within the precision it was written with.

    The comparison is between the NUMBER IN THE DOCUMENT and the artefact's
    value - not between the artefact's value and a tolerance. (Getting that
    backwards compares a number of order 0.05 with a tolerance of order
    0.00005 and fails everything.)
    """
    present = literal in doc
    if not present:
        check(name, False, f"the document does not contain {literal!r}")
        return
    # parse the literal back: the project writes U+2212 (a REAL minus) and
    # may write a leading '+'
    txt = literal.replace("−", "-").replace(",", "").replace("+", "").strip()
    try:
        got = float(txt)
    except ValueError:
        check(name, False, f"could not parse the literal {literal!r}")
        return
    ok = abs(got - float(value)) <= tol_for(nd)
    check(name, ok, f"document {got:+.8f} vs artefact {float(value):+.8f}")


def main() -> int:
    print("=" * 74)
    print("CHECKING THE NEXT-STEP PROBE'S NUMBERS AGAINST ITS ARTEFACT")
    print("=" * 74)

    if not DOC.exists():
        check("docs/PRETRAIN_DIVERGENCE.md exists", False, "the file is missing")
        return report()
    doc = DOC.read_text(encoding="utf-8")

    if not NEXT.exists():
        check("runs/dk_nextstep.json exists", False,
              "the probe has not run (or has not finished)")
        return report()
    nxt = json.loads(NEXT.read_text(encoding="utf-8"))

    # ---- V1a: the structural order check ----
    v1a = nxt.get("v1a_order_structural") or {}
    if v1a.get("checked"):
        check("V1a the two independent reconstructions of the data order "
              "AGREE",
              bool(v1a.get("agree")),
              f"{len(v1a.get('our_starts') or {})} per-source start offsets")
        check("V1a's verdict is in the document",
              "reconstruction" in doc.lower()
              and "independent" in doc.lower())
    else:
        check("V1a was actually checked", False, "the artefact has no V1a")

    # ---- V1b: the numeric replay validation ----
    v1 = nxt.get("v1b_replay_validation") or nxt.get("v1_replay_validation") or {}
    if v1:
        check("V1b the replay validation passed", bool(v1.get("passed")),
              f"gap {v1.get('gap', 0.0):+.4f}, se {v1.get('std_error', 0.0):.4f}")
        claim(doc, "V1b's gap is in the document",
              signed(v1.get("gap", 0.0)), v1.get("gap", 0.0), 4)
        claim(doc, "V1b's standard error is in the document",
              f"{v1.get('std_error', 0.0):.4f}", v1.get("std_error", 0.0), 4)
    else:
        check("V1b was actually run", False, "the artefact has no V1b")

    # ---- the arms ----
    for ck in CK:
        row = (nxt.get("checkpoints") or {}).get(ck)
        if not row:
            check(f"the artefact has {ck}", False, "it is missing")
            continue
        bef = row.get("before", {})
        for key, label in (("v2_exact_next_step", "V2 the trainer's exact step"),
                           ("v3_lr0_control", "V3 the lr=0 control"),
                           ("v4_momentum_zeroed", "V4 the momentum-zeroed arm"),
                           ("v5_census_batch", "V5 the census's arm")):
            aft = (row.get(key) or {}).get("after", {})
            if not aft or not bef:
                check(f"{label} at {ck}", False, "the artefact has no 'after'")
                continue
            for src in ("fineweb-EVAL", "drills-EVAL"):
                if src not in aft or src not in bef:
                    continue
                d = aft[src] - bef[src]
                claim(doc, f"{label} at {ck} on {src}",
                      signed(d), d, 4)

    # ---- the lr=0 control must move EXACTLY nothing ----
    for ck in CK:
        row = (nxt.get("checkpoints") or {}).get(ck) or {}
        aft = (row.get("v3_lr0_control") or {}).get("after", {})
        bef = row.get("before", {})
        worst = 0.0
        for src in ("fineweb-EVAL", "drills-EVAL"):
            if src in aft and src in bef:
                worst = max(worst, abs(aft[src] - bef[src]))
        if worst or not aft:
            check(f"the lr=0 control at {ck} moves exactly nothing",
                  worst == 0.0, f"largest movement {worst:.3e}")

    # ---- V6: the cross-artefact gate ----
    if DRIFT2.exists():
        d2 = json.loads(DRIFT2.read_text(encoding="utf-8"))
        e8 = d2.get("e8_reconciliation", {})
        for ck in CK:
            row = (nxt.get("checkpoints") or {}).get(ck) or {}
            v6 = row.get("v6_cross_artefact_gate") or {}
            ref = (e8.get(ck) or {}).get("e8a_census_step", {}).get("delta")
            if not v6.get("checked") or ref is None:
                check(f"V6 the cross-artefact gate at {ck}", False,
                      "the gate was not checked")
                continue
            check(f"V6 at {ck}: the probe REPRODUCES the other probe's E8a",
                  bool(v6.get("passed")),
                  f"V5 {v6.get('v5_delta', 0.0):+.6f} vs E8a "
                  f"{ref:+.6f}, |diff| {v6.get('abs_diff', 0.0):.6f}")
            claim(doc, f"V6's E8a reference at {ck}",
                  signed(ref, 6), ref, 6)

    # ---- the LEDGER's Part F5 must not drift from the artefact ----
    # The ledger is "the single honest verdict file", and it now quotes the
    # next-step numbers. A summary that drifts from the thing it
    # summarises is worse than no summary, so its quotes are checked
    # against the ARTEFACT - the same rule the geometry quotes follow.
    ledger_path = ROOT / "docs" / "LEDGER.md"
    if ledger_path.exists():
        led = ledger_path.read_text(encoding="utf-8")
        check("the LEDGER has a Part F5 for the next step",
              "F5" in led and "CASE A" in led.upper())
        for ck in CK:
            row = (nxt.get("checkpoints") or {}).get(ck) or {}
            for key, label in (("v2_exact_next_step", "the LEDGER's V2"),
                               ("v4_momentum_zeroed", "the LEDGER's V4"),
                               ("v5_census_batch", "the LEDGER's V5")):
                aft = (row.get(key) or {}).get("after", {})
                bef = row.get("before", {})
                if "fineweb-EVAL" not in aft or "fineweb-EVAL" not in bef:
                    continue
                d = aft["fineweb-EVAL"] - bef["fineweb-EVAL"]
                claim(led, f"{label} at {ck}", signed(d), d, 4)
        # and the verdict itself
        v2s = []
        for ck in CK:
            row = (nxt.get("checkpoints") or {}).get(ck) or {}
            aft = (row.get("v2_exact_next_step") or {}).get("after", {})
            bef = row.get("before", {})
            if "fineweb-EVAL" in aft and "fineweb-EVAL" in bef:
                v2s.append(aft["fineweb-EVAL"] - bef["fineweb-EVAL"])
        if v2s and all(v < 0 for v in v2s):
            check("the LEDGER says CASE A, and the artefact agrees",
                  "CASE A" in led.upper() and "EXONERATED" in led.upper(),
                  "every V2 delta is downhill")
    else:
        check("the LEDGER exists", False, "docs/LEDGER.md is missing")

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
    print("Every next-step number in the document is in the artefact, and "
          "the gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
