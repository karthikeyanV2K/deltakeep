"""CHECK every number quoted in the write-up against the ARTEFACT.

    python runs/_verify_drift2_claims.py [extra_claims.json ...]

The point of this script is the one the whole project keeps relearning: a
number in a document is a CLAIM until something checks it against the thing
it came from. The documents here were written by reading the JSON, and
reading is exactly the step that goes wrong.

HOW IT WORKS
------------
For every claim: the document must CONTAIN the literal string, and the
artefact must CONTAIN the value that string represents. Both halves must
hold. A document that quotes a stale number fails even if the number looks
right, and a document that quietly drops a number fails too.

Exit code 0 = every claim passed. Non-zero = at least one FAILED.

The artefacts are:
    runs/dk_drift2.json      the corrected geometry probe
    runs/dk_nextstep.json    the trainer's exact next step
    runs/dk_window.json      the reconstructed training window

NOTE ON SCOPE. This script and `runs/_render_drift2_table.py` are two
different checks on the same document. The RENDERER writes the tables from
the artefact; this script checks that the numbers in the document are the
numbers in the artefact, using its OWN formatting rather than the
renderer's. If the renderer's template were wrong, the two would disagree.
Neither is a substitute for the other.

The artefacts are:
    runs/dk_drift2.json      the corrected geometry probe
    runs/dk_nextstep.json    the trainer's exact next step
    runs/dk_window.json      the reconstructed training window
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PRETRAIN_DIVERGENCE.md"
SEC = "## 3.5"
NEXT_SEC = "## 4."

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
          + (f"   {detail}" if detail else ""))


def section(text: str) -> str:
    """The body of section 3.5 of the divergence document."""
    i = text.find(SEC)
    if i < 0:
        return text
    j = text.find(NEXT_SEC, i + 1)
    return text[i:j] if j > 0 else text[i:]


def parse_literal(literal: str) -> float:
    """Parse a number as the DOCUMENT writes it.

    The documents use a REAL minus sign (U+2212), not a hyphen, and they
    put the sign in front: "+0.0142", "−0.0388". Getting this wrong makes
    a correct document fail its own check, which is how a checker gets
    ignored.
    """
    s = literal.strip()
    s = s.replace("*", "").replace("−", "-").replace("–", "-")
    s = s.replace(",", "").replace("%", "")
    s = s.replace("×", "").replace("x", "")
    return float(s)


def signed(x: float, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    return ("+" if x >= 0 else "−") + f"{abs(float(x)):.{nd}f}"


def tol_for(nd: int) -> float:
    """The tolerance a number written to `nd` decimal places can carry.

    A value quoted to two decimals can be off by up to 0.005 purely by
    rounding, so a 0.001 tolerance would fail a CORRECT document. The
    tolerance has to follow the precision the document chose - otherwise
    the checker becomes the thing that is wrong.
    """
    return 0.51 * (10.0 ** (-nd))


def claim(doc_text: str, name: str, literal: str, value: float | None,
          tol: float = 5e-4) -> None:
    """The document must contain `literal`, and `value` must agree with it."""
    in_doc = literal in doc_text
    if value is None:
        check(name, in_doc, "literal not found in the document")
        return
    ok = in_doc and abs(value - parse_literal(literal)) <= tol
    detail = ""
    if not in_doc:
        detail = f"the document does not contain {literal!r}"
    elif not ok:
        detail = f"the document says {literal!r}, the artefact says {value!r}"
    check(name, ok, detail)


def main(argv: list[str]) -> int:
    doc_text = section(DOC.read_text(encoding="utf-8"))
    full_text = DOC.read_text(encoding="utf-8")

    j2 = json.loads((ROOT / "runs" / "dk_drift2.json").read_text(encoding="utf-8"))
    npath = ROOT / "runs" / "dk_nextstep.json"
    jn = (json.loads(npath.read_text(encoding="utf-8"))
          if npath.exists() else None)
    jw = json.loads((ROOT / "runs" / "dk_window.json").read_text(encoding="utf-8"))

    print("=" * 74)
    print("CHECKING THE WRITE-UP AGAINST THE ARTEFACTS")
    print("=" * 74)

    # ---- the parameter space ----
    claim(doc_text, "121 unique parameters",
          "121", float(j2["unique_parameters"]), 0.5)
    claim(doc_text, "129 checkpoint keys", "129",
          float(j2["state_dict_keys"]), 0.5)

    # ---- |d| ----
    claim(doc_text, "the corrected |d|", "15.8598",
          float(j2["d1_along_chord"]["d_norm"]), 5e-4)

    # ---- the E8 reconciliation ----
    e8 = j2["e8_reconciliation"]
    for ck in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        claim(doc_text, f"E8a (the census's step) at {ck}",
              signed(e8[ck]["e8a_census_step"]["delta"]),
              e8[ck]["e8a_census_step"]["delta"], 5e-4)
        claim(doc_text, f"E8b (momentum only) at {ck}",
              signed(e8[ck]["e8b_momentum_only"]),
              e8[ck]["e8b_momentum_only"], 5e-4)
        claim(doc_text, f"E8c (fresh gradient only) at {ck}",
              signed(e8[ck]["e8c_fresh_gradient_only"]["delta"]),
              e8[ck]["e8c_fresh_gradient_only"]["delta"], 5e-4)
        # DEFECT 5: every arm must be on the SAME objective
        check(f"E8's objective is named at {ck}",
              e8[ck].get("objective") == "fineweb-EVAL",
              f"objective = {e8[ck].get('objective')!r}")

    # ---- the momentum-vs-gradient gap ----
    e7 = j2["e7_adam_update_direction"]
    for ck in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        claim(doc_text, f"cos(adam_update, chord) at {ck}",
              signed(e7[ck]["cos_adam_update_chord"]),
              e7[ck]["cos_adam_update_chord"], 5e-4)
        claim(doc_text, f"cos(grad, chord) at {ck}",
              signed(e7[ck]["cos_grad_chord"]),
              e7[ck]["cos_grad_chord"], 5e-4)

    # ---- the moment ratio ----
    mr = [e7[c]["moment_ratio_mean"] for c in e7]
    claim(doc_text, "the moment ratio, lowest mean",
          f"{min(mr):.2f}", min(mr), 6e-3)
    claim(doc_text, "the moment ratio, highest mean",
          f"{max(mr):.2f}", max(mr), 6e-3)

    # ---- the group decomposition ----
    g = j2["d2_per_group"]["groups"]
    for name in ("embed(tied head)", "mlp"):
        claim(doc_text, f"{name}'s share of the rise",
              f"{g[name]['fraction_of_full'] * 100:.1f}%",
              g[name]["fraction_of_full"] * 100, 6e-2)

    # ---- the gradient-noise census (P4) ----
    d4 = j2["d4_gradient_noise"]
    cos_min = min(v["mean_pairwise_cosine"] for v in d4.values())
    cos_max = max(v["mean_pairwise_cosine"] for v in d4.values())
    sig_min = min(v["signal_fraction"] for v in d4.values())
    sig_max = max(v["signal_fraction"] for v in d4.values())
    claim(doc_text, "the gradient-noise cosine, low end",
          signed(cos_min, 2), cos_min, 6e-3)
    claim(doc_text, "the gradient-noise cosine, high end",
          signed(cos_max, 2), cos_max, 6e-3)
    claim(doc_text, "the signal fraction, low end",
          f"{sig_min:.2f}", sig_min, 6e-3)
    claim(doc_text, "the signal fraction, high end",
          f"{sig_max:.2f}", sig_max, 6e-3)

    # ---- the random-direction control (the thing that killed the hypothesis)
    d3 = j2["d3_random_control"]
    claim(doc_text, "the chord's rise at alpha=1",
          f"{d3['chord_rise_at_1']:.4f}", d3["chord_rise_at_1"], 5e-4)
    claim(doc_text, "the random control's mean rise",
          f"{d3['random_mean_rise']:.4f}", d3["random_mean_rise"], 5e-4)
    claim(doc_text, "the chord/random ratio",
          f"{d3['ratio_chord_over_random']:.3f}",
          d3["ratio_chord_over_random"], 6e-4)

    # ---- the Taylor check, per source ----
    d5 = j2.get("d5_taylor_like_for_like", {})
    for src, r in d5.items():
        claim(doc_text, f"the Taylor check's gradient projection at {src}",
              signed(r["grad_projection_on_d"]),
              r["grad_projection_on_d"], 5e-4)
        if r.get("local_slope_from_curve") is not None:
            claim(doc_text, f"the Taylor check's local slope at {src}",
                  signed(r["local_slope_from_curve"]),
                  r["local_slope_from_curve"], 5e-4)
        # DEFECT 4: the signs must AGREE, and the magnitudes must agree
        proj = r.get("grad_projection_on_d")
        slope = r.get("local_slope_from_curve")
        if proj is not None and slope is not None:
            same_sign = (proj >= 0) == (slope >= 0)
            check(f"the Taylor check's SIGNS agree at {src}", same_sign,
                  f"grad.d = {proj:+.4f}, local slope = {slope:+.4f}")
            rel = abs(proj - slope) / max(abs(proj), abs(slope), 1e-12)
            check(f"the Taylor check's MAGNITUDES agree at {src}", rel < 0.02,
                  f"relative disagreement = {rel:.4f} (tolerance 0.02)")

    # ---- the training window ----
    starts = jw["starts"]
    claim(doc_text, "the fineweb training window's start",
          f"{starts['fineweb']:,}", float(starts["fineweb"]), 0.5)
    # every gradient batch the probe family used must have been FRESH
    for key, info in jw.get("gradient_batches", {}).items():
        seen = any(info.get("seen_at_step", {}).values())
        check(f"the gradient batch {key} was FRESH (never trained on)",
              not seen,
              f"in_window={info.get('in_window')}, "
              f"seen_at_step={info.get('seen_at_step')}")

    # ---- the LEDGER's Part F must not drift from the artefact ----
    # The ledger is "the single honest verdict file", and it quotes the
    # geometry numbers. A summary that drifts from the thing it summarises
    # is worse than no summary, so its quotes are checked against the
    # ARTEFACT (not against the write-up, which is itself rendered from
    # the artefact - the point is two independent readings).
    ledger_path = ROOT / "docs" / "LEDGER.md"
    if ledger_path.exists():
        led = ledger_path.read_text(encoding="utf-8")
        check("the LEDGER has a Part F for the divergence",
              "PART F" in led and "DIVERGENCE" in led.upper())
        e7 = j2["e7_adam_update_direction"]
        e8 = j2["e8_reconciliation"]
        cos_u = [e7[c]["cos_adam_update_chord"] for c in e7]
        cos_g = [e7[c]["cos_grad_chord"] for c in e7]
        claim(led, "the LEDGER's momentum-vs-gradient gap",
              signed(min(cos_u), 2), min(cos_u), tol_for(2))
        claim(led, "the LEDGER's momentum-vs-gradient gap (high end)",
              signed(max(cos_u), 2), max(cos_u), tol_for(2))
        claim(led, "the LEDGER's gradient-vs-chord cosine",
              signed(max(cos_g), 4), max(cos_g), tol_for(4))
        for ck, nd in (("step_1000.pt", 3), ("step_1250.pt", 3),
                       ("step_1500.pt", 3)):
            claim(led, f"the LEDGER's E8a at {ck}",
                  signed(e8[ck]["e8a_census_step"]["delta"], nd),
                  e8[ck]["e8a_census_step"]["delta"], tol_for(nd))
            claim(led, f"the LEDGER's E8b at {ck}",
                  signed(e8[ck]["e8b_momentum_only"], nd),
                  e8[ck]["e8b_momentum_only"], tol_for(nd))
            claim(led, f"the LEDGER's E8c at {ck}",
                  signed(e8[ck]["e8c_fresh_gradient_only"]["delta"], nd),
                  e8[ck]["e8c_fresh_gradient_only"]["delta"], tol_for(nd))
    else:
        check("the LEDGER exists", False, "docs/LEDGER.md is missing")

    # ---- the repeated ratio claim must be IDENTICAL everywhere ----
    # The same claim appears in four places (three prose sites plus the
    # rendered summary). If they drift apart, one of them is wrong and
    # nobody can tell which.
    ratios = re.findall(r"drift direction raises the loss \*\*([\d.]+)×",
                         full_text)
    check("the ratio claim appears in all FOUR places", len(ratios) == 4,
          f"found {len(ratios)} copies")
    if ratios:
        same = len(set(ratios)) == 1
        check("the ratio claim is IDENTICAL in all four places", same,
              f"the copies are {sorted(set(ratios))}")
        for r_ in ratios:
            claim(full_text, f"the repeated ratio claim ({r_}x)",
                  f"{r_}", d3["ratio_chord_over_random"], 6e-4)

    # ---- the next-step probe, if it ran ----
    if jn and jn.get("checkpoints"):
        for ck in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
            row = jn["checkpoints"].get(ck)
            if not row:
                continue
            v2 = row.get("v2_exact_next_step", {})
            v3 = row.get("v3_lr0_control", {})
            for src in ("fineweb-EVAL", "drills-EVAL"):
                if src in v2.get("after", {}) and src in row.get("before", {}):
                    d = v2["after"][src] - row["before"][src]
                    claim(doc_text,
                          f"the EXACT next step at {ck} on {src}",
                          signed(d, 4), d, 5e-4)
                if src in v3.get("after", {}) and src in row.get("before", {}):
                    d = v3["after"][src] - row["before"][src]
                    claim(doc_text,
                          f"the lr=0 control at {ck} on {src}",
                          signed(d, 4), d, 5e-4)

    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print()
    print("=" * 74)
    print(f"{n_pass} passed, {n_fail} failed")
    if n_fail:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name}   {detail}")
        return 1
    print("Every number in the write-up is in the artefact.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
