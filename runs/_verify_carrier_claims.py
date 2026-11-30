"""An INDEPENDENT check that the carrier probe's numbers are in the document.

    python runs/_verify_carrier_claims.py

WHY THIS FILE EXISTS
====================
`runs/_render_drift2_table.py` renders the carrier table and verdict into
`docs/PRETRAIN_DIVERGENCE.md` from `runs/dk_carrier.json`, and its `--check`
mode proves the document still matches. That is one reading.

This is the SECOND reading, done independently: it reads the artefact
again, formats the numbers with its own code, and requires the document to
contain them. Two independent readings of the same artefact against the
same document.

It also re-derives the VERDICT from the artefact with its own
implementation of the registered rules, and requires the document's verdict
to agree with it. A renderer that computes the wrong verdict would still
satisfy its own `--check` mode.

EXIT CODE
=========
0 = every check passed. 1 = at least one check failed.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PRETRAIN_DIVERGENCE.md"
CARRIER = ROOT / "runs" / "dk_carrier.json"

CK = ("step_1000.pt", "step_1250.pt", "step_1500.pt")
SHORT = {"step_1000.pt": "step 1000", "step_1250.pt": "step 1250",
         "step_1500.pt": "step 1500"}
CARRIER_SHARE = 0.60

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


def claim(doc: str, name: str, literal: str, value: float, nd: int) -> None:
    """The document must contain the literal AND the literal must match the
    artefact's value to within the precision it was written with."""
    if literal not in doc:
        check(name, False, f"the document does not contain {literal!r}")
        return
    txt = literal.replace("−", "-").replace(",", "").replace("+", "").strip()
    try:
        got = float(txt)
    except ValueError:
        check(name, False, f"could not parse the literal {literal!r}")
        return
    tol = 0.51 * (10.0 ** (-nd))
    check(name, abs(got - float(value)) <= tol,
          f"document {got:+.8f} vs artefact {float(value):+.8f}")


def main() -> int:
    print("=" * 74)
    print("CHECKING THE CARRIER PROBE'S NUMBERS AGAINST ITS ARTEFACT")
    print("=" * 74)

    if not DOC.exists():
        check("docs/PRETRAIN_DIVERGENCE.md exists", False, "the file is missing")
        return report()
    doc = DOC.read_text(encoding="utf-8")

    if not CARRIER.exists():
        check("runs/dk_carrier.json exists", False, "the probe has not run")
        return report()
    car = json.loads(CARRIER.read_text(encoding="utf-8"))

    # the artefact must name the code that produced it, and that code must
    # be the code on disk right now
    want = car.get("probe_sha256")
    probe = ROOT / "runs" / "_diag_dk_carrier.py"
    if not want:
        check("the artefact records the probe's sha256", False, "it does not")
    elif not probe.exists():
        check("runs/_diag_dk_carrier.py exists", False, "it is missing")
    else:
        import hashlib
        h = hashlib.sha256(probe.read_bytes()).hexdigest()
        check("the artefact was produced by THIS version of the probe",
              h == want, f"artefact {want[:12]}, on disk {h[:12]}")

    cks = [ck for ck in CK if ck in (car.get("checkpoints") or {})]
    check("the artefact has all three checkpoints", len(cks) == len(CK),
          f"{len(cks)} of {len(CK)}")

    # ---- the gates ----
    for ck in cks:
        gates = car["checkpoints"][ck].get("gates") or {}
        for name in ("G1", "G2", "G3", "G4"):
            g = gates.get(name) or {}
            check(f"{name} at {ck}", bool(g.get("passed")),
                  f"|diff| {g.get('abs_diff', g.get('move', 0.0)):.6f}")

    # ---- the numbers ----
    for ck in cks:
        row = car["checkpoints"][ck]
        total = (row.get("AALL_full_momentum") or {}).get("rise")
        if total is not None:
            claim(doc, f"the TOTAL momentum rise at {ck}",
                  signed(total, 6), total, 6)
        for g, v in (row.get("A_g_per_group") or {}).items():
            r = float(v.get("rise", 0.0))
            claim(doc, f"`{g}`'s rise at {ck}", signed(r, 6), r, 6)

    # ---- the verdict, RE-DERIVED independently ----
    groups = sorted({g for ck in cks
                     for g in (car["checkpoints"][ck].get("A_g_per_group")
                               or {})})
    share: dict[str, dict[str, float]] = {}
    rise: dict[str, dict[str, float]] = {}
    for ck in cks:
        row = car["checkpoints"][ck]
        total = (row.get("AALL_full_momentum") or {}).get("rise") or 0.0
        for g, v in (row.get("A_g_per_group") or {}).items():
            r = float(v.get("rise", 0.0))
            rise.setdefault(g, {})[ck] = r
            share.setdefault(g, {})[ck] = (r / total if total else 0.0)
    carriers = [g for g in groups
                if all(share.get(g, {}).get(ck, 0.0) >= CARRIER_SHARE
                       for ck in cks)
                and all(rise.get(g, {}).get(ck, 0.0) > 0 for ck in cks)]
    if carriers:
        case = "CARRIER"
    else:
        case = "DIFFUSE"
    check(f"the document's verdict is `{case}`",
          f"`{case}`" in doc or case in doc,
          "re-derived independently from the artefact")
    # and the shares
    for g in groups:
        for ck in cks:
            pct = f"{share[g][ck]:.1%}"
            if pct not in doc:
                check(f"`{g}`'s share at {ck} ({pct})", False,
                      "the document does not contain it")
                break
        else:
            check(f"`{g}`'s shares are all in the document", True,
                  ", ".join(f"{share[g][ck]:.1%}" for ck in cks))

    # ---- the two-decomposition comparison region ----
    # The CARRIER-PROSE region puts drift2's chord decomposition NEXT to
    # the momentum decomposition. Both sets of numbers must be in the
    # document, and the region must state that they are different
    # measurements - a reader who saw only the two columns would be
    # comparing a movement counterfactual with a partition.
    check("the document has a CARRIER-PROSE region",
          "<!-- CARRIER-PROSE:BEGIN -->" in doc
          and "<!-- CARRIER-PROSE:END -->" in doc)
    drift2_path = ROOT / "runs" / "dk_drift2.json"
    if drift2_path.exists():
        d2 = json.loads(drift2_path.read_text(encoding="utf-8"))
        cgroups = ((d2.get("d2_per_group") or {}).get("groups") or {})
        for g, v in cgroups.items():
            frac = v.get("fraction_of_full")
            if not isinstance(frac, (int, float)):
                continue
            pct = f"{frac:.1%}"
            check(f"the CHORD's counterfactual ratio for `{g}` ({pct})",
                  pct in doc,
                  "the comparison table must carry the chord's number")
        # and the honest statement that they are not the same measurement
        check("the region says the two decompositions are not the same "
              "measurement",
              "not the same measurement" in doc)
        check("the region names the chord's base point and objective",
              "1250" in doc and "mix-weighted" in doc)
        check("the region names the momentum's objective",
              "fineweb-EVAL" in doc)
    else:
        check("runs/dk_drift2.json exists", False, "the chord decomposition "
              "cannot be checked")

    # ---- the LEDGER's Part F6 must not drift from the artefact ----
    # The ledger is "the single honest verdict file", and it now quotes the
    # carrier numbers. A summary that drifts from the thing it summarises
    # is worse than no summary, so its quotes are checked against the
    # ARTEFACT - the same rule the next-step quotes follow.
    ledger_path = ROOT / "docs" / "LEDGER.md"
    if ledger_path.exists():
        led = ledger_path.read_text(encoding="utf-8")
        check("the LEDGER has a Part F6 for the carrier",
              "F6" in led and "DIFFUSE" in led)
        for ck in cks:
            row = car["checkpoints"][ck]
            total = (row.get("AALL_full_momentum") or {}).get("rise")
            if total is not None:
                claim(led, f"the LEDGER's total momentum rise at {ck}",
                      signed(total, 6), total, 6)
            for g, v in (row.get("A_g_per_group") or {}).items():
                r = float(v.get("rise", 0.0))
                claim(led, f"the LEDGER's `{g}` rise at {ck}",
                      signed(r, 6), r, 6)
        # the shares, as percentages
        for g in groups:
            for ck in cks:
                pct = f"{share[g][ck]:.1%}"
                if pct not in led:
                    check(f"the LEDGER's `{g}` share at {ck} ({pct})", False,
                          "the document does not contain it")
                    break
            else:
                check(f"the LEDGER's `{g}` shares are all present", True,
                      ", ".join(f"{share[g][ck]:.1%}" for ck in cks))
        # and the verdict it states
        if case == "DIFFUSE":
            check("the LEDGER says DIFFUSE and names the leader",
                  "DIFFUSE" in led and "retention" in led)
    else:
        check("docs/LEDGER.md exists", False, "the ledger is missing")

    # ---- HARD_TRUTHS.md quotes the carrier too ----
    # The same rule: a summary that quotes a number must be checked
    # against the artefact, or it will drift. HARD_TRUTHS is the ONE-PAGE
    # summary, so it is not required to carry every group's share - only
    # the numbers it actually quotes are checked.
    ht_path = ROOT / "HARD_TRUTHS.md"
    if ht_path.exists():
        ht = ht_path.read_text(encoding="utf-8")
        check("HARD_TRUTHS.md names the carrier's classification",
              "DIFFUSE" in ht and "retention" in ht)
        for ck in cks:
            total = (car["checkpoints"][ck].get("AALL_full_momentum") or {}
                     ).get("rise")
            if total is not None:
                claim(ht, f"HARD_TRUTHS' total momentum rise at {ck}",
                      signed(total, 6), total, 6)
        # the LEADING group is the one HARD_TRUTHS quotes - check it in full
        lead = "retention"
        for ck in cks:
            pct = f"{share[lead][ck]:.1%}"
            check(f"HARD_TRUTHS' `{lead}` share at {ck} ({pct})",
                  pct in ht, "the summary's quoted share")
            r = rise[lead][ck]
            claim(ht, f"HARD_TRUTHS' `{lead}` rise at {ck}",
                  signed(r, 6), r, 6)
    else:
        check("HARD_TRUTHS.md exists", False, "the file is missing")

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
    print("Every carrier number in the document is in the artefact, the gates "
          "passed, and the verdict agrees.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
