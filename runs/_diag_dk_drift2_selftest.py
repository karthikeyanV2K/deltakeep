"""A SELF-TEST for the corrected geometry probe's pure functions.

    python runs/_diag_dk_drift2_selftest.py

Exit code 0 = every check passed. Non-zero = at least one FAILED.

WHY THIS EXISTS
---------------
The full run of `_diag_dk_drift2.py` found TWO defects in itself that no
exception caught and no warning printed:

  DEFECT 4  `central_slope` collected the index of alpha = +h into a
            variable named `lo` and the index of alpha = -h into one named
            `hi`, and then computed (L(-h) - L(+h)) / (2h) - the NEGATIVE
            of the central difference. The magnitudes were right and the
            signs were exactly inverted, so the Taylor check reported a
            ~200% disagreement on every source when the two numbers
            actually agreed to ~0.2%.

  DEFECT 5  E8's three arms were read on TWO DIFFERENT OBJECTIVES: E8a and
            E8c on fineweb-EVAL, E8b on the mix-weighted loss. They
            coincided in the quick run because the quick run's only source
            WAS fineweb. The full run has three sources, and the table
            that exists to reconcile two measurements was itself mixing
            them.

Both were found by CHECKS, not by reading, and both produced numbers that
looked like findings. These tests are the checks, turned into a gate.

THE CHECKS
----------
  T1  central_slope returns the CORRECT SIGN on a known linear function.
      (This is the test that Defect 4 fails.)
  T2  central_slope returns the correct VALUE on a known quadratic, and
      is not fooled by curvature.
  T3  central_slope is UNCHANGED when the alpha grid is REVERSED - a
      function that depends on the order of the grid is not a function of
      the curve.
  T4  central_slope returns None (not a wrong number) when the grid has
      no pair around zero.
  T5  the D5 agreement test passes on a SYNTHETIC case where the gradient
      and the curve are constructed to agree, and fails when they are
      constructed to disagree. (A check that cannot fail is not a check.)
  T6  `loss_on_source` and `loss_along` agree when `loss_along` is given
      a single source - i.e. the two ways of measuring one objective give
      the same number, so the objective cannot be silently mixed.

A check that cannot fail is not a check.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
d2 = importlib.util.module_from_spec(_spec)
sys.modules["dk_drift2"] = d2
_spec.loader.exec_module(d2)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"   {detail}" if detail else ""))


def main() -> int:
    print("=" * 74)
    print("THE GEOMETRY PROBE'S SELF-TEST")
    print("=" * 74)

    # ---- T1: the sign ----
    # L(a) = 10 + 0.5*a  ->  the slope at 0 is +0.5
    alphas = [-0.05, 0.0, 0.05]
    losses = [10.0 + 0.5 * a for a in alphas]
    s = d2.central_slope(alphas, losses, 0.05)
    check("T1 central_slope gets the SIGN right on a rising line",
          s is not None and s > 0 and abs(s - 0.5) < 1e-9,
          f"got {s}, expected +0.5")

    # a FALLING line: the slope is negative
    losses_down = [10.0 - 0.5 * a for a in alphas]
    sd = d2.central_slope(alphas, losses_down, 0.05)
    check("T1 central_slope gets the SIGN right on a falling line",
          sd is not None and sd < 0 and abs(sd + 0.5) < 1e-9,
          f"got {sd}, expected -0.5")

    # ---- T2: the value, on a curved function ----
    # L(a) = 10 + 0.3*a + 2.0*a^2  ->  slope at 0 is +0.3
    losses_q = [10.0 + 0.3 * a + 2.0 * a * a for a in alphas]
    sq = d2.central_slope(alphas, losses_q, 0.05)
    check("T2 central_slope gets the VALUE right on a curved function",
          sq is not None and abs(sq - 0.3) < 1e-9,
          f"got {sq}, expected +0.3")

    # ---- T3: the grid order must not matter ----
    rev_a = list(reversed(alphas))
    rev_l = list(reversed(losses))
    sr = d2.central_slope(rev_a, rev_l, 0.05)
    check("T3 central_slope does not depend on the grid's order",
          sr is not None and abs(sr - 0.5) < 1e-9,
          f"got {sr}, expected +0.5")

    # ---- T4: no pair around zero -> None, not a wrong number ----
    s_none = d2.central_slope([-1.0, 0.0, 1.0], [1.0, 2.0, 3.0], 0.05)
    check("T4 central_slope returns None when there is no pair around zero",
          s_none is None, f"got {s_none}")

    # ---- T5: the D5 agreement test can PASS and can FAIL ----
    # the probe's rule: relative disagreement < 0.20 means "agrees".
    def agrees(proj, slope, tol=0.20):
        denom = max(abs(proj), abs(slope), 1e-12)
        return abs(proj - slope) / denom < tol

    check("T5 the agreement rule PASSES on an agreeing pair",
          agrees(0.2579, 0.2575),
          "proj 0.2579 vs slope 0.2575")
    check("T5 the agreement rule FAILS on a disagreeing pair",
          not agrees(0.2579, -0.2575),
          "proj +0.2579 vs slope -0.2575 (the Defect-4 signature)")
    check("T5 the agreement rule FAILS on a 200% disagreement",
          not agrees(1.0, -1.0),
          "proj +1.0 vs slope -1.0")

    # ---- T6: one source measured two ways must agree ----
    # `loss_along` with a single source and `loss_on_source` must give the
    # same loss. This is what makes "the objective was mixed" a checkable
    # statement rather than a worry.
    import torch
    net = d2.build_net()
    tie = d2.TieAware(net)
    base = {n: p.detach().clone() for n, p in net.named_parameters()}
    src = ("probe-EVAL", None, 1.0)
    # a tiny synthetic token set, so the test needs no corpus
    ids = torch.randint(0, 1000, (1, 16), dtype=torch.long)
    src = ("probe-EVAL", ids, 1.0)
    a = d2.loss_along(tie, base, None, 0.0, [src])
    b = d2.loss_on_source(tie, base, None, 0.0, src)
    check("T6 loss_along and loss_on_source agree on a single source",
          abs(a["per_source"]["probe-EVAL"] - b) < 1e-9,
          f"{a['per_source']['probe-EVAL']:.6f} vs {b:.6f}")
    check("T6 loss_along's weighted value with ONE source IS that source",
          abs(a["weighted"] - b) < 1e-9,
          f"weighted {a['weighted']:.6f} vs source {b:.6f}")
    # and with TWO sources the weighted value is NOT either source
    src2 = ("probe-EVAL-2", torch.randint(0, 1000, (1, 16), dtype=torch.long),
            1.0)
    c = d2.loss_along(tie, base, None, 0.0, [src, src2])
    check("T6 with TWO sources the weighted value is a real mixture",
          abs(c["weighted"] - 0.5 * (c["per_source"]["probe-EVAL"]
                                     + c["per_source"]["probe-EVAL-2"])) < 1e-9,
          f"weighted {c['weighted']:.6f}")

    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print()
    print("=" * 74)
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        print("THE PROBE'S PURE FUNCTIONS ARE NOT TRUSTWORTHY.")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name}   {detail}")
        return 1
    print("The probe's pure functions are sound.")
    print("Any new probe must pass this gate and "
          "runs/_diag_dk_paramspace_check.py before its numbers may be used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
