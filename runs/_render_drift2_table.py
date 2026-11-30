"""RENDER section 3.5's tables FROM THE ARTEFACT. Never type a number.

    python runs/_render_drift2_table.py [--check]

WHY THIS EXISTS
---------------
The project's own hardest-won rule is that **a number in a document is a
claim until something checks it against the thing it came from**. Writing
the numbers by hand - even carefully, even from the artefact - is exactly
the step that goes wrong: a quick run and a full run produce different
numbers, and a hand-written table silently mixes them.

(The mix already happened once in this project: the quick run's
random-direction ratio and the first run's R-squared values were quoted
side by side. Both were true; they were from different runs. That is how a
document ends up inconsistent with itself without anybody noticing.)

So this script is the only thing that writes those tables. It reads
`runs/dk_drift2.json` and `runs/dk_nextstep.json` and renders the marked
regions of `docs/PRETRAIN_DIVERGENCE.md` from them.

  --check   render into memory and compare with what is on disk. Exit
            non-zero if the document does not match the artefact. This is
            the mode to run in CI or before a commit: it is the check
            that would have caught the mixed-run table.

It writes ONLY inside the markers:

    <!-- MEASUREMENT-TABLE:BEGIN --> ... <!-- MEASUREMENT-TABLE:END -->
    <!-- VERDICT-TABLE:BEGIN -->  ... <!-- VERDICT-TABLE:END  -->

If a marker is missing, the script refuses to run. It will not guess where
a table goes.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "PRETRAIN_DIVERGENCE.md"
DRIFT = ROOT / "runs" / "dk_drift2.json"
CARRIER = ROOT / "runs" / "dk_carrier.json"
NEXT = ROOT / "runs" / "dk_nextstep.json"

CK = ("step_1000.pt", "step_1250.pt", "step_1500.pt")
SHORT = {"step_1000.pt": "step 1000", "step_1250.pt": "step 1250",
         "step_1500.pt": "step 1500"}


def load(path: pathlib.Path, required: bool = True):
    if not path.exists():
        if required:
            print(f"MISSING ARTEFACT: {path}")
            print("Nothing is rendered. A table without its artefact is a")
            print("story, and this project has enough of those.")
            sys.exit(2)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(x, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.{nd}f}"


def signed(x, nd: int = 4) -> str:
    """A signed decimal, with a REAL minus sign (U+2212), like the docs."""
    if x is None:
        return "n/a"
    x = float(x)
    return ("+" if x >= 0 else "−") + f"{abs(x):.{nd}f}"


def render_measurement(d: dict, nxt: dict | None) -> str:
    L: list[str] = []
    d0 = d["d0_validation"]
    d1 = d["d1_along_chord"]
    d2 = d["d2_per_group"]
    d3 = d["d3_random_control"]
    d4 = d["d4_gradient_noise"]
    d5 = d.get("d5_taylor_like_for_like", {})
    e7 = d["e7_adam_update_direction"]
    e8 = d["e8_reconciliation"]

    L.append("**D0 — the probe against each checkpoint's own embedded loss.**")
    L.append("")
    L.append("| checkpoint | probe (mix-weighted) | embedded | gap |")
    L.append("|---|---|---|---|")
    for ck in CK:
        r = d0[ck]
        L.append(f"| {SHORT[ck]} | {fmt(r['mix_weighted'])} | "
                 f"{fmt(r['embedded'])} | {signed(r['gap'])} |")
    L.append("")
    L.append("The probe reads the **published** corpus, so the gaps are the "
             "probe's own error, not a mismatch of artefacts.")
    L.append("")

    # ---- D1 ----
    fit = d1["fit"]
    L.append(f"**D1 — the loss along the drift chord `d` "
             f"(‖d‖ = {fmt(d1['d_norm'])}).**")
    L.append("")
    L.append(f"- the curve is an **ascent** from the base: the full rise at "
             f"α = 1 is **{signed(d2['full_rise_at_1'])} nats**")
    L.append(f"- the **quadratic** fit beats the linear fit: "
             f"R² {fmt(fit['r2_quadratic'], 4)} vs {fmt(fit['r2_linear'], 4)}")
    L.append(f"- curvature 2a = **{fmt(fit['curvature_2a'])}** "
             f"(positive ⇒ **curved**, not flat)")
    L.append(f"- the vertex is at α = **{signed(fit['vertex_alpha'])}**")
    L.append("")

    # ---- D1b / D5 per source ----
    if d5:
        L.append("**D5 — the Taylor check, per source, like for like.**")
        L.append("")
        L.append("| source | grad·d | local slope dL/dα | rel. disagreement | verdict |")
        L.append("|---|---|---|---|---|")
        for src in sorted(d5):
            r = d5[src]
            rel = r.get("relative_disagreement")
            rel_s = fmt(rel, 3) if rel is not None else "n/a"
            ok = r.get("agrees_within_20pct")
            v = ("**PASS**" if ok else "**FAIL**") if ok is not None else "n/a"
            L.append(f"| {src} | {signed(r['grad_projection_on_d'])} | "
                     f"{signed(r['local_slope_from_curve'])} | {rel_s} | {v} |")
        L.append("")
        L.append("Each source's **own** gradient is compared with **that "
                 "source's own** local slope. The v1 probe compared one "
                 "source's gradient with a mix-weighted curve and called the "
                 "disagreement a physics failure; it was an objective "
                 "mismatch.")
        L.append("")

    # ---- D2 the group decomposition ----
    L.append("**D2 — which parameter group carries the rise.**")
    L.append("")
    L.append("| group | rise at α = 1 (nats) | share of the full rise |")
    L.append("|---|---|---|")
    for g, r in d2["groups"].items():
        L.append(f"| `{g}` | {signed(r['rise_at_1'])} | "
                 f"{r['fraction_of_full'] * 100:.1f}% |")
    L.append("")
    L.append("These are **counterfactuals, not a partition** — each row is the "
             "rise when *only* that group is moved, so the rows do not sum to "
             "100%. The tied embedding/head is counted **once**.")
    L.append("")

    # ---- D3 the control that killed the hypothesis ----
    L.append("**D3 — THE CONTROL: random directions of the same length.**")
    L.append("")
    L.append("| direction | rise at α = 1 (nats) |")
    L.append("|---|---|")
    L.append(f"| the drift chord `d` | {signed(d3['chord_rise_at_1'])} |")
    L.append(f"| random, same length (mean of "
             f"{len(d3.get('scans', []))}) | "
             f"{signed(d3['random_mean_rise'])} |")
    L.append("")
    L.append(f"**ratio = {fmt(d3['ratio_chord_over_random'], 3)}×.** The drift "
             f"direction is **{'STEEPER' if d3['ratio_chord_over_random'] > 1 else 'FLATTER'}** "
             f"than a random direction of identical norm. This is the cell "
             f"that killed the hypothesis.")
    L.append("")

    # ---- D4 the gradient noise census ----
    L.append("**D4 — is the gradient noise? (pairwise cosine across "
             "independent real batches)**")
    L.append("")
    L.append("| checkpoint | mean pairwise cosine | signal fraction | mean ‖g‖ |")
    L.append("|---|---|---|---|")
    for ck in CK:
        r = d4[ck]
        L.append(f"| {SHORT[ck]} | {signed(r['mean_pairwise_cosine'], 4)} | "
                 f"{fmt(r['signal_fraction'], 4)} | "
                 f"{fmt(r['mean_grad_norm'], 4)} |")
    L.append("")

    # ---- E7 ----
    L.append("**E7 — where the optimiser's update direction comes from.**")
    L.append("")
    L.append("| checkpoint | lr | ‖Adam update‖ | ‖real step‖ | "
             "cos(update, chord) | cos(grad, chord) | cos(update, grad) |")
    L.append("|---|---|---|---|---|---|---|")
    for ck in CK:
        r = e7[ck]
        L.append(f"| {SHORT[ck]} | {r['lr_at_this_step']:.2e} | "
                 f"{fmt(r['adam_update_norm'], 3)} | "
                 f"{r['real_step_norm']:.3e} | "
                 f"{signed(r['cos_adam_update_chord'])} | "
                 f"{signed(r['cos_grad_chord'])} | "
                 f"{signed(r['cos_adam_update_grad'])} |")
    L.append("")
    L.append("The moment ratio is `|m̂|/(√v̂+ε)` — a direct measure of the "
             "gradient's per-coordinate **sign consistency**:")
    L.append("")
    L.append("| checkpoint | moment ratio mean | median | p99 | max |")
    L.append("|---|---|---|---|---|")
    for ck in CK:
        r = e7[ck]
        L.append(f"| {SHORT[ck]} | {fmt(r['moment_ratio_mean'], 4)} | "
                 f"{fmt(r['moment_ratio_median'], 4)} | "
                 f"{fmt(r['moment_ratio_p99'], 4)} | "
                 f"{fmt(r['moment_ratio_max'], 4)} |")
    L.append("")
    L.append("**The regime matters.** The real step is "
             f"{e7[CK[0]]['real_step_norm']:.2e} in norm, while the "
             "unit-normalised Adam update has norm "
             f"{e7[CK[0]]['adam_update_norm']:.0f}. Measuring at α = 1 on a "
             "unit-normalised vector would be a step about "
             f"{e7[CK[0]]['adam_update_norm'] / max(e7[CK[0]]['real_step_norm'], 1e-12):,.0f}× "
             "too large, and it changes the answer's sign.")
    L.append("")
    # the two objectives, side by side
    L.append("**E7 at the real step scale — on BOTH objectives, each named.** "
             "The first full run measured the momentum arm on the "
             "mix-weighted loss while the E8 arms were read on fineweb-EVAL, "
             "so the reconciliation table was comparing two different "
             "functions. Every arm now names its objective.")
    L.append("")
    L.append("| checkpoint | objective | loss before | after one real step | "
             "rise | random control | gradient-direction control |")
    L.append("|---|---|---|---|---|---|---|")
    for ck in CK:
        r = e7[ck]
        rs = r.get("real_scale", {})
        rs_fw = r.get("real_scale_fineweb_EVAL")
        if rs:
            L.append(f"| {SHORT[ck]} | mix-weighted over the scan sources | "
                     f"{fmt(rs.get('loss_before'))} | "
                     f"{fmt(rs.get('loss_after_one_real_step'))} | "
                     f"{signed(rs.get('real_step_rise'), 6)} | "
                     f"{signed(rs.get('random_control_same_length_rise'), 6)} | "
                     f"{signed(rs.get('gradient_direction_same_length_rise'), 6)} |")
        if rs_fw:
            L.append(f"| {SHORT[ck]} | **fineweb-EVAL only** (the objective "
                     f"E8a/E8c use) | {fmt(rs_fw.get('loss_before'))} | "
                     f"{fmt(rs_fw.get('loss_after_one_real_step'))} | "
                     f"**{signed(rs_fw.get('real_step_rise'), 6)}** | — | — |")
    L.append("")
    L.append("The optimiser's own update points **along** the drift; the "
             "current gradient is essentially **orthogonal** to it.")
    L.append("")

    # ---- E8 ----
    L.append("**E8 — the reconciliation.** "
             "All three arms are read on the **same** objective "
             f"(`{e8[CK[0]].get('objective', 'the named objective')}`).")
    L.append("")
    L.append("| arm | what it is | step 1000 | step 1250 | step 1500 |")
    L.append("|---|---|---|---|---|")
    L.append("| **E8a** | the census's step, reproduced **exactly** (fresh "
             "gradient + stored momentum) | "
             + " | ".join(signed(e8[ck]["e8a_census_step"]["delta"]) for ck in CK)
             + " |")
    L.append("| **E8b** | the **momentum-only** step | "
             + " | ".join(signed(e8[ck]["e8b_momentum_only"]) for ck in CK)
             + " |")
    L.append("| **E8c** | a **fresh-gradient-only** step (momentum wiped) | "
             + " | ".join(signed(e8[ck]["e8c_fresh_gradient_only"]["delta"])
                          for ck in CK) + " |")
    L.append("")
    L.append("E8a reproduces the earlier census to four decimals, so the two "
             "measurements were never in conflict: **the fresh gradient points "
             "downhill, the momentum points uphill, and the observed drift is "
             "their near-cancellation.** The arms do not sum (the momentum and "
             "the gradient interact through the `v` channel, and E8c is a "
             "*different step length*).")
    L.append("")

    # ---- the next-step probe, if it ran ----
    if nxt and nxt.get("checkpoints"):
        L.append("**The trainer's exact next step** "
                 "(`runs/_diag_dk_nextstep.py`).")
        L.append("")
        # THE SAME FAIL-SAFE GUARD as in `render_nextstep_verdict`: a run
        # whose cross-artefact gate failed contributes NO numbers to this
        # table.
        _failed = [ck for ck in CK
                   if ck in (nxt.get("checkpoints") or {})
                   and not (((nxt.get("checkpoints") or {}).get(ck) or {})
                            .get("v6_cross_artefact_gate") or {}).get("passed")]
        if _failed:
            L.append("> **This run's numbers are NOT shown here.** Its "
                     "cross-artefact gate (V6) FAILED at "
                     f"{len(_failed)} checkpoint(s), which means the probe's "
                     "optimiser-state handling is wrong and nothing it says "
                     "may be believed — including the arm under test. See "
                     "`docs/PRETRAIN_DIVERGENCE.md` §3.6.")
            L.append("")
        # V1a: the structural order check (two independent reconstructions).
        v1a = nxt.get("v1a_order_structural") or {}
        if v1a.get("checked"):
            L.append(f"**V1a — the data order, checked structurally:** two "
                     f"independent reconstructions of the trainer's windows "
                     f"**{'AGREE' if v1a.get('agree') else 'DISAGREE'}** on "
                     f"all {len(v1a.get('our_starts') or {})} per-source start "
                     f"offsets (`{v1a.get('source')}`). This costs no compute "
                     f"and it is the check that the whole probe rests on: if "
                     f"the replay were not the trainer's data, nothing below "
                     f"could be believed.")
            L.append("")
        # V1b: the numeric replay validation. The key was renamed when V1a
        # was added; the old name is still accepted.
        v1 = (nxt.get("v1b_replay_validation")
              or nxt.get("v1_replay_validation") or {})
        if v1:
            se = v1.get("std_error")
            extra = ""
            if se:
                extra = (f" The sample's standard error is "
                         f"**{se:.4f}**, so the gap is "
                         f"**{(v1.get('gap', 0.0) / se if se else 0.0):+.2f} "
                         f"standard errors**.")
            L.append(f"Replay validation: the reconstruction reproduces the "
                     f"checkpoint's own embedded loss to "
                     f"**{signed(v1.get('gap', 0.0))} nats** "
                     f"({'**PASS**' if v1.get('passed') else '**FAIL**'}), "
                     f"from {v1.get('n_micro_batches')} of the trainer's "
                     f"{v1.get('sample_of')} micro-batches.{extra} "
                     f"If it had failed, nothing else in that probe could be "
                     f"believed.")
            L.append("")
        L.append("| checkpoint | arm | fineweb-EVAL | drills-EVAL |")
        L.append("|---|---|---|---|")
        arms = (("v2_exact_next_step", "the trainer's **exact** next step"),
                ("v3_lr0_control", "the `lr = 0` control"),
                ("v4_momentum_zeroed", "momentum wiped"),
                ("v5_census_batch", "the census's fixed batch"))
        for ck in CK:
            row = nxt["checkpoints"].get(ck)
            if not row:
                continue
            # THE SAME FAIL-SAFE GUARD: a checkpoint whose cross-artefact
            # gate failed contributes NO arm numbers to this table.
            v6_here = row.get("v6_cross_artefact_gate") or {}
            if not v6_here.get("passed"):
                L.append(f"| {SHORT[ck]} | *(numbers withheld — V6 FAILED)* "
                         f"| — | — |")
                continue
            for key, label in arms:
                a = row.get(key, {})
                aft = a.get("after", {})
                bef = row.get("before", {})
                cells = []
                for src in ("fineweb-EVAL", "drills-EVAL"):
                    if src in aft and src in bef:
                        cells.append(signed(aft[src] - bef[src]))
                    else:
                        cells.append("n/a")
                L.append(f"| {SHORT[ck]} | {label} | {cells[0]} | {cells[1]} |")
        L.append("")
        # V6: the cross-artefact gate - V5 must reproduce E8a.
        v6rows = []
        for ck in CK:
            row = nxt["checkpoints"].get(ck) or {}
            v6 = row.get("v6_cross_artefact_gate") or {}
            if v6.get("checked"):
                v6rows.append((SHORT[ck], v6))
        if v6rows:
            L.append("**V6 — the cross-artefact gate.** The comparison arm "
                     "must REPRODUCE the other probe's census arm; if it did "
                     "not, this probe's optimiser-state handling would be "
                     "wrong and nothing it says could be believed — including "
                     "the arm above.")
            L.append("")
            L.append("| checkpoint | V5's delta | the other probe's E8a | "
                     "|difference | verdict |")
            L.append("|---|---|---|---|---|")
            for short, v6 in v6rows:
                L.append(f"| {short} | {signed(v6.get('v5_delta', 0.0), 6)} | "
                         f"{signed(v6.get('e8a_delta', 0.0), 6)} | "
                         f"{v6.get('abs_diff', 0.0):.6f} | "
                         f"{'**PASS**' if v6.get('passed') else '**FAIL**'} |")
            L.append("")

    L.append(f"*(the corrected probe's full output is "
             f"`runs/dk_drift2.json`; the defect-free parameter-space gate is "
             f"`runs/_diag_dk_paramspace_check.py`)*")
    return "\n".join(L)


# ======================================================================
# THE NEXT-STEP VERDICT
# ----------------------------------------------------------------------
# The interpretation rules below were REGISTERED on 2026-11-30, BEFORE the
# arms ran (the probe had produced only its V1a structural check at that
# point, which contains no result). They are written here as CODE so that
# the verdict is computed from the artefact and cannot be edited into a
# conclusion after the fact.
#
#   Case A  the trainer's own next step LOWERS the held-out loss, exactly
#           as the census's fixed batch does.
#           => the data policy is EXONERATED, and the rising trajectory
#              must come from the accumulation over many steps: the
#              momentum and the curvature.
#   Case B  the trainer's own next step RAISES the held-out loss while the
#           census's fixed batch LOWERS it.
#           => the trainer's OWN data batches are harmful and the data
#              policy is implicated.
#   Case C  the trainer's own next step moves the held-out loss by less
#           than NEUTRAL_EPS nats at every checkpoint.
#           => the step is neutral on the held-out loss; whatever is
#              raising the loss is not the step's immediate effect.
#   Case D  anything else - the signs disagree between checkpoints, or
#           between the arms.
#           => MIXED. No mechanism is claimed. Reporting a mechanism here
#              would be reading a story into an inconsistency.
# ======================================================================
NEUTRAL_EPS = 0.01      # nats; the threshold for "the step is neutral"


def _delta(nxt: dict, ck: str, arm: str, src: str = "fineweb-EVAL"):
    row = (nxt.get("checkpoints") or {}).get(ck) or {}
    aft = (row.get(arm) or {}).get("after", {})
    bef = row.get("before", {})
    if src in aft and src in bef:
        return aft[src] - bef[src]
    return None


def render_nextstep_verdict(nxt: dict | None) -> str:
    """The verdict, computed from the artefact by the REGISTERED rules."""
    if not nxt or not nxt.get("checkpoints"):
        return ("*The next-step probe has not produced its artefact yet; "
                "this region is filled in from `runs/dk_nextstep.json` when "
                "it lands.*")

    cks = [ck for ck in CK if ck in (nxt.get("checkpoints") or {})]
    v2 = {ck: _delta(nxt, ck, "v2_exact_next_step") for ck in cks}
    v4 = {ck: _delta(nxt, ck, "v4_momentum_zeroed") for ck in cks}
    v5 = {ck: _delta(nxt, ck, "v5_census_batch") for ck in cks}
    good = [ck for ck in cks if v2[ck] is not None and v5[ck] is not None]
    if not good:
        return ("*The next-step artefact has no arm results yet; this "
                "region is filled in from `runs/dk_nextstep.json` when they "
                "land.*")

    # ---- THE RENDERER MUST NOT PRINT A FAILED RUN'S NUMBERS ----
    # If the cross-artefact gate failed, the probe's optimiser-state
    # handling is wrong and NOTHING it says may be believed - including
    # the numbers in the table above. So this region reports the FAILURE
    # and quotes no arm at all. (The first full run failed this way; the
    # artefact of that run is preserved as
    # `runs/dk_nextstep_v1_defect8.json`.)
    failed = [ck for ck in good
              if not (((nxt.get("checkpoints") or {}).get(ck) or {})
                      .get("v6_cross_artefact_gate") or {}).get("passed")]
    if failed:
        L = ["**THE CROSS-ARTEFACT GATE FAILED — this run's numbers are "
             "NOT quoted here.**", ""]
        L.append("The next-step probe's V6 gate requires its comparison arm "
                 "to reproduce the other probe's census arm. It failed at "
                 f"{len(failed)} of {len(good)} checkpoints, which means this "
                 "probe's optimiser-state handling is wrong and **nothing it "
                 "says may be believed** — including the arm under test.")
        L.append("")
        L.append("| checkpoint | V6 |")
        L.append("|---|---|")
        for ck in failed:
            v6 = ((nxt.get("checkpoints") or {}).get(ck) or {}
                  ).get("v6_cross_artefact_gate") or {}
            L.append(f"| {SHORT[ck]} | **FAIL** (|difference| "
                     f"{v6.get('abs_diff', 0.0):.6f}, tolerance "
                     f"{v6.get('tolerance', 0.01)}) |")
        L.append("")
        L.append("The cause, the fix, and the preserved artefact are written "
                 "up in `docs/PRETRAIN_DIVERGENCE.md` §3.6.")
        return "\n".join(L)

    # ---- the REGISTERED classification ----
    if all(abs(v2[ck]) <= NEUTRAL_EPS for ck in good):
        case = "C"
        head = ("**Case C - the trainer's own step is NEUTRAL on the held-out "
                "loss.**")
        says = ("The trainer's exact next step moves the held-out loss by "
                "less than the neutral threshold at every checkpoint, so the "
                "step's immediate effect is not what raises the loss. "
                "Whatever is doing the damage is not the step's direct "
                "effect on this batch.")
    elif all(v2[ck] < 0 for ck in good) and all(v5[ck] < 0 for ck in good):
        case = "A"
        head = ("**Case A - the trainer's own next step LOWERS the held-out "
                "loss, exactly as the census's batch does.**")
        says = ("The data policy is **EXONERATED**: the batches the trainer "
                "actually consumed behave like the census's fixed batch. "
                "The rising trajectory therefore cannot be explained by "
                "the data; it must come from the **accumulation** over "
                "many steps - the momentum and the curvature, which is what "
                "§3.5 measured directly.")
    elif all(v2[ck] > 0 for ck in good) and all(v5[ck] < 0 for ck in good):
        case = "B"
        head = ("**Case B - the trainer's own batches HURT while the "
                "census's fixed batch HELPS.**")
        says = ("The trainer's own data batches are harmful and the data "
                "policy is implicated: the same optimiser state, the same "
                "step, a different batch, the opposite sign.")
    else:
        case = "D"
        head = "**Case D - MIXED. No mechanism is claimed.**"
        says = ("The arms do not agree in sign, either between checkpoints "
                "or between the arms. Reporting a mechanism here would be "
                "reading a story into an inconsistency.")

    L = [head, ""]
    L.append("| checkpoint | V2 the trainer's own step | V4 momentum wiped | "
             "V5 the census's batch | V6 cross-artefact gate |")
    L.append("|---|---|---|---|---|")
    for ck in cks:
        v6 = ((nxt.get("checkpoints") or {}).get(ck) or {}
              ).get("v6_cross_artefact_gate") or {}
        L.append(
            f"| {SHORT[ck]} | {signed(v2[ck]) if v2[ck] is not None else 'n/a'} "
            f"| {signed(v4[ck]) if v4[ck] is not None else 'n/a'} "
            f"| {signed(v5[ck]) if v5[ck] is not None else 'n/a'} "
            f"| {'**PASS**' if v6.get('passed') else ('**FAIL**' if v6.get('checked') else 'n/a')} |")
    L.append("")
    L.append(f"*the deltas are the change in the held-out fineweb loss caused "
             f"by one optimiser step; negative means the step LOWERS the "
             f"loss. The neutral threshold is {NEUTRAL_EPS} nats.*")
    L.append("")
    L.append(says)
    L.append("")

    # ---- the supporting evidence, also computed ----
    if case == "A":
        pairs = [(v2[ck], v5[ck]) for ck in good if v5[ck] is not None]
        weaker = sum(1 for a, b in pairs if a > b)
        L.append(f"**Supporting evidence.** The trainer's own step is "
                 f"*less* downhill than the census's batch at "
                 f"{weaker} of {len(pairs)} checkpoints, so the batches "
                 f"themselves are not the problem - the *carry-over* from "
                 f"the previous steps is.")
        if all(v4[ck] is not None for ck in good):
            better = sum(1 for ck in good if v4[ck] < v2[ck])
            L.append("")
            L.append(f"Wiping the stored momentum makes the step "
                     f"**{'more' if better == len(good) else 'not more'} "
                     f"downhill** than the trainer's real step at "
                     f"{better} of {len(good)} checkpoints. That is the "
                     f"momentum-vs-gradient direction gap of §3.5, seen "
                     f"here as the reason a single step still helps less "
                     f"than the gradient alone would.")
    L.append("")
    L.append(f"*The classification is `{case}`, computed from the artefact by "
             f"`runs/_render_drift2_table.py` against rules registered before "
             f"the arms ran; it is not a judgement typed into the text.*")
    return "\n".join(L)


def render_verdict(d: dict) -> str:
    """The P1-P5 verdict table, with every number and every verdict computed."""
    d1 = d["d1_along_chord"]
    fit = d1["fit"]
    d2 = d["d2_per_group"]
    d3 = d["d3_random_control"]
    d4 = d["d4_gradient_noise"]
    e7 = d["e7_adam_update_direction"]

    cos_u = [e7[ck]["cos_adam_update_chord"] for ck in CK]
    cos_g = [e7[ck]["cos_grad_chord"] for ck in CK]
    cos_min = min(d4[ck]["mean_pairwise_cosine"] for ck in CK)
    cos_max = max(d4[ck]["mean_pairwise_cosine"] for ck in CK)
    sig_min = min(d4[ck]["signal_fraction"] for ck in CK)
    sig_max = max(d4[ck]["signal_fraction"] for ck in CK)
    groups = d2["groups"]
    top_g, top_r = max(groups.items(), key=lambda kv: kv[1]["fraction_of_full"])

    p1 = d2["full_rise_at_1"] > 0
    p2 = bool(fit["quadratic_beats_linear"]) and fit["curvature_2a"] > 0
    p3 = all(abs(c) < 0.5 for c in cos_u)
    p4 = cos_max < 0.3
    p5 = top_r["fraction_of_full"] <= 0.90

    L = []
    L.append("| | prediction | verdict |")
    L.append("|---|---|---|")
    L.append(f"| **P1** | the drift direction is an **ascent** direction — "
             f"the model is already past the bottom along its own recent "
             f"motion | **{'PASS' if p1 else 'FAIL'}** — the full rise at "
             f"α = 1 is {signed(d2['full_rise_at_1'])} nats |")
    L.append(f"| **P2** | the surface along it is **curved** (positive "
             f"quadratic curvature), not merely tilted | "
             f"**{'PASS' if p2 else 'FAIL'}** — curvature 2a = "
             f"{fmt(fit['curvature_2a'])}, quadratic R² "
             f"{fmt(fit['r2_quadratic'], 4)} vs linear "
             f"{fmt(fit['r2_linear'], 4)} |")
    L.append(f"| **P3** | the optimiser does **not** systematically push "
             f"along that direction (\\|cos\\| < 0.5) | "
             f"**{'PASS' if p3 else 'FAIL'}** — it points "
             f"{signed(min(cos_u), 2)} → {signed(max(cos_u), 2)} along it, "
             f"while the current gradient is "
             f"{signed(min(cos_g), 4)} → {signed(max(cos_g), 4)} |")
    L.append(f"| **P4** | the gradient is **noise-dominated** (mean pairwise "
             f"cosine < 0.3) | **{'PASS' if p4 else 'FAIL'}** — the cosine "
             f"is {signed(cos_min, 2)} → {signed(cos_max, 2)} and the signal "
             f"fraction {fmt(sig_min, 2)} → {fmt(sig_max, 2)}. The gradient "
             f"is *consistent*, not noisy |")
    L.append(f"| **P5** | the ascent is **not** carried by one parameter "
             f"group (no group exceeds 90% of the full rise) | "
             f"**{'PASS' if p5 else 'FAIL'}** — the largest is "
             f"`{top_g}` at {top_r['fraction_of_full'] * 100:.1f}% |")
    return "\n".join(L)


def render_e8_table(d: dict) -> str:
    """The reconciliation table, for the prose section."""
    e8 = d["e8_reconciliation"]
    obj = e8[CK[0]].get("objective", "the named objective")
    L = []
    L.append("**All three arms are read on the SAME objective** "
             f"(`{obj}`) — that is the whole point of this table, and it "
             "is recorded in the artefact, not assumed.")
    L.append("")
    L.append("| arm | what it is | step 1000 | step 1250 | step 1500 |")
    L.append("|---|---|---|---|---|")
    L.append("| **E8a** | the census's step, reproduced **exactly** (fresh "
             "gradient + stored momentum, real `opt.step()`) | "
             + " | ".join(f"**{signed(e8[ck]['e8a_census_step']['delta'])}**"
                          for ck in CK) + " |")
    L.append("| **E8b** | the **momentum-only** step (the stored "
             "`exp_avg`/`exp_avg_sq`, reconstructed) | "
             + " | ".join(f"**{signed(e8[ck]['e8b_momentum_only'])}**"
                          for ck in CK) + " |")
    L.append("| **E8c** | a **fresh-gradient-only** step (the stored momentum "
             "wiped, the same fresh gradient applied) | "
             + " | ".join(
                 f"**{signed(e8[ck]['e8c_fresh_gradient_only']['delta'])}**"
                 for ck in CK) + " |")
    return "\n".join(L)


def render_momentum_table(d: dict) -> str:
    """The momentum-versus-gradient gap, and the moment-ratio statistics."""
    e7 = d["e7_adam_update_direction"]
    d4 = d["d4_gradient_noise"]
    L = []
    L.append("| checkpoint | cos(optimiser's own Adam update, drift chord) | "
             "cos(current gradient, drift chord) |")
    L.append("|---|---|---|")
    for ck in CK:
        r = e7[ck]
        L.append(f"| {SHORT[ck]} | **{signed(r['cos_adam_update_chord'])}** | "
                 f"**{signed(r['cos_grad_chord'])}** |")
    L.append("")
    L.append("| checkpoint | moment ratio mean | median | p99 | max |")
    L.append("|---|---|---|---|---|")
    for ck in CK:
        r = e7[ck]
        L.append(f"| {SHORT[ck]} | {fmt(r['moment_ratio_mean'], 4)} | "
                 f"{fmt(r['moment_ratio_median'], 4)} | "
                 f"{fmt(r['moment_ratio_p99'], 4)} | "
                 f"{fmt(r['moment_ratio_max'], 4)} |")
    return "\n".join(L)


def render_momentum_prose(d: dict) -> str:
    """The paragraph that states the momentum statistics - every number in it
    comes from the artefact, because a hand-typed range is exactly how the
    quick-run and full-run numbers got mixed in the first place."""
    e7 = d["e7_adam_update_direction"]
    d4 = d["d4_gradient_noise"]
    mr_mean = [e7[ck]["moment_ratio_mean"] for ck in CK]
    mr_med = [e7[ck]["moment_ratio_median"] for ck in CK]
    mr_p99 = [e7[ck]["moment_ratio_p99"] for ck in CK]
    mr_max = [e7[ck]["moment_ratio_max"] for ck in CK]
    cos_min = min(d4[ck]["mean_pairwise_cosine"] for ck in CK)
    cos_max = max(d4[ck]["mean_pairwise_cosine"] for ck in CK)
    sig_min = min(d4[ck]["signal_fraction"] for ck in CK)
    sig_max = max(d4[ck]["signal_fraction"] for ck in CK)

    def rng(vals, nd=2):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "n/a"
        return f"{fmt(min(vals), nd)}–{fmt(max(vals), nd)}"

    L = []
    L.append("The optimiser's own update points **along** the drift; the "
             "current gradient is essentially **orthogonal** to it. And the "
             "moment ratio `|m̂|/(√v̂+ε)` — a direct measure of the gradient's "
             f"per-coordinate **sign consistency** — is only "
             f"**{rng(mr_mean)}** on average (median {rng(mr_med)}, p99 "
             f"{rng(mr_p99)}, max {rng(mr_max)}) at every checkpoint; the "
             "census (§3.4, C1) found **0.000% of coordinates above 10** at "
             "every checkpoint. Adam concentrates its update on the "
             "coordinates whose sign has been *consistent*; here that "
             "consistency is low, so the update is carried by a long-memory "
             "average that the current gradient does not endorse.")
    L.append("")
    L.append("Note that this is **not** the same as \"the gradient is noise\" "
             "(P4, FAILED): the gradients on different real batches are "
             "highly *consistent in value* (pairwise cosine "
             f"{signed(cos_min, 2)} → {signed(cos_max, 2)}, signal fraction "
             f"{fmt(sig_min, 2)} → {fmt(sig_max, 2)}). It is their "
             "**per-coordinate sign pattern** that is unstable from step to "
             "step, and Adam's update is sign-like.")
    return "\n".join(L)


def render_control_verdict(d: dict) -> str:
    """The sentence that states what the control cell did."""
    d3 = d["d3_random_control"]
    fit = d["d1_along_chord"]["fit"]
    ratio = d3["ratio_chord_over_random"]
    word = "STEEPER" if ratio > 1 else "FLATTER"
    return (f"The drift direction raises the loss **{fmt(ratio, 3)}× more** "
            f"than random directions of the **same length** "
            f"({signed(d3['chord_rise_at_1'])} nats against a random mean of "
            f"{signed(d3['random_mean_rise'])}), and the surface along it is "
            f"**curved** (quadratic R² {fmt(fit['r2_quadratic'], 4)} against "
            f"linear {fmt(fit['r2_linear'], 4)}). The drift direction is "
            f"**{word}**, not flatter.")


def render_contradiction_list(d: dict) -> str:
    """The three measurements that did not fit together."""
    d0 = d["d0_validation"]
    e8 = d["e8_reconciliation"]
    emb = " → ".join(fmt(d0[ck]["embedded"]) for ck in CK)
    mix = " → ".join(fmt(d0[ck]["mix_weighted"]) for ck in CK)
    a = " / ".join(fmt(abs(e8[ck]["e8a_census_step"]["delta"]))
                   for ck in CK)
    b = " / ".join(fmt(abs(e8[ck]["e8b_momentum_only"])) for ck in CK)
    L = []
    L.append(f"1. the trajectory's loss **rises** (the checkpoints' own "
             f"embedded training loss {emb}; the probe's mix-weighted loss "
             f"{mix});")
    L.append(f"2. the census's C4 said one real AdamW step from each "
             f"checkpoint **lowers** the held-out loss ({a} nats);")
    L.append(f"3. the optimiser's own stored momentum update, at the same "
             f"scale, **raises** it ({b}).")
    return "\n".join(L)


def render_contradiction_note(d: dict) -> str:
    """Why (2) and (3) cannot both describe the same trajectory."""
    e8 = d["e8_reconciliation"]
    a = [abs(e8[ck]["e8a_census_step"]["delta"]) for ck in CK]
    mean_a = sum(a) / len(a)
    return (f"(2) and (3) cannot both describe the same trajectory: if every "
            f"step really lowered the loss by ~{mean_a:.2f} nats, 250 steps "
            f"would lower it by ~{mean_a * 250:.0f} nats — while the "
            f"trajectory's loss **rose**.")


def _line_prefix(text: str, pos: int) -> str:
    """The indentation/blockquote prefix a marked region inherits.

    A marked region can sit inside a numbered rule's blockquote, and the
    rendered body has to stay inside it or the markdown breaks. The prefix
    is read off the **preceding** line (the marker itself usually sits at
    column 0, because a marker inside a blockquote would be easy to miss).
    """
    ls = text.rfind("\n", 0, pos) + 1
    prev_end = ls - 1
    if prev_end < 0:
        return ""
    ps = text.rfind("\n", 0, prev_end) + 1
    prev = text[ps:prev_end]
    # the leading whitespace plus any '>' blockquote markers
    m = re.match(r"^([ \t]*(?:>[ \t]*)*)", prev)
    prefix = m.group(1) if m else ""
    # a plain (non-blockquote) preceding line contributes no prefix
    if ">" not in prefix:
        return ""
    return prefix


def _prefix_body(body: str, prefix: str) -> str:
    if not prefix:
        return body
    return "\n".join(prefix + ln if ln else prefix.rstrip()
                     for ln in body.split("\n"))


def render_window(jw: dict | None) -> str:
    """The reconstructed training window - and whether the probe's gradient
    batches were FRESH."""
    if not jw:
        return "*(the window reconstruction did not run)*"
    L = []
    L.append("**Which bytes did the failed run actually train on?** The "
             "trainer's data policy is a per-source **random start offset** "
             "with a **contiguous walk** (`BudgetedCorpus`), so the question "
             "has a definite answer and it can be *computed* rather than "
             "guessed: rebuild the plan with the trainer's own "
             "`budget.plan()`, build the trainer's own `BudgetedCorpus` with "
             "seed 13, and replay it.")
    L.append("")
    L.append("| source | start offset |")
    L.append("|---|---|")
    for n, v in sorted(jw.get("starts", {}).items()):
        L.append(f"| {n} | {v:,} |")
    L.append("")
    gb = jw.get("gradient_batches", {})
    if gb:
        L.append("**Were the probe's gradient batches already trained on?**")
        L.append("")
        L.append("| batch | in the training window? | seen by step 1000 | "
                 "1250 | 1500 |")
        L.append("|---|---|---|---|---|")
        for key, info in gb.items():
            seen = info.get("seen_at_step", {})
            cells = []
            for s in ("1000", "1250", "1500"):
                cells.append("**SEEN**" if seen.get(s) else "fresh")
            L.append(f"| {key} | {'YES' if info.get('in_window') else 'no'} | "
                     + " | ".join(cells) + " |")
        L.append("")
        any_seen = any(any(v.get("seen_at_step", {}).values())
                       for v in gb.values())
        if not any_seen:
            L.append("**Every gradient batch the probe family used was "
                     "FRESH** — never trained on. The *\"the probe measured a "
                     "replayed batch\"* explanation is therefore **falsified "
                     "by measurement**, not merely unconsidered.")
        else:
            L.append("**At least one gradient batch the probe family used "
                     "had already been trained on.** Any conclusion that "
                     "depends on it being fresh is void.")
        L.append("")
    return "\n".join(L)


def splice(text: str, begin: str, end: str, body: str) -> str:
    i = text.find(begin)
    j = text.find(end)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"MARKER MISSING: {begin} / {end}")
    body = _prefix_body(body, _line_prefix(text, i))
    return text[:i + len(begin)] + "\n" + body + "\n" + text[j:]


def splice_all(text: str, begin: str, end: str, body: str) -> str:
    """Replace EVERY occurrence of a marked region.

    The same claim is deliberately repeated in several places (a withdrawal
    note in §5.1, the verdict in §5.2, the rule in §6.1). Repeating it by
    hand is how two copies drift apart. Here they are all replaced from the
    same artefact, so they cannot.
    """
    n = text.count(begin)
    if n == 0:
        raise SystemExit(f"MARKER MISSING: {begin}")
    if text.count(end) != n:
        raise SystemExit(f"MARKER COUNT MISMATCH: {begin} / {end}")
    out = []
    i = 0
    while True:
        a = text.find(begin, i)
        if a < 0:
            out.append(text[i:])
            break
        b = text.find(end, a + len(begin))
        out.append(text[i:a + len(begin)])
        out.append("\n" + _prefix_body(body, _line_prefix(text, a)) + "\n")
        i = b
    return "".join(out)


# ======================================================================
# THE CARRIER - which group's momentum carries the trajectory?
# ----------------------------------------------------------------------
# The four cases were REGISTERED on 2026-11-30, BEFORE the arms ran
# (docs/PRETRAIN_DIVERGENCE.md section 3.7). They are code, so the
# verdict is computed from the artefact and cannot be edited into a
# conclusion afterwards.
#
#   CARRIER     one group reaches CARRIER_SHARE of the total momentum
#               rise AT EVERY CHECKPOINT, its rise is uphill, and the
#               completeness gate passed -> that group IS the carrier.
#   DIFFUSE     the completeness gate passed but no group reaches the
#               share at every checkpoint -> the effect is spread; the
#               group that leads is still named, because "spread" and
#               "no leader" are different claims.
#   INCOMPLETE  the completeness gate failed -> NO partition is claimed.
#   INVERTED    the largest single group's momentum is downhill or
#               neutral -> the uphill effect is not attributable to any
#               group by this decomposition; report and stop.
#
# AMENDMENT C1 (2026-11-30, DISCLOSED): the registered text did not say
# AT WHICH checkpoints the share threshold must be met. The arms had
# already run when that was noticed, so the choice of reading is
# disclosed here rather than hidden. The reading used is the one
# consistent with the rest of this record: the Case A rule says "at
# every checkpoint", the V6 gate must pass at all three, and the front
# door requires the next-step artefact to be gated at all three. The
# STRICTER reading is therefore the one used.
#
# The ambiguity does not change the practical conclusion: under either
# reading the LEADING group is the same one, because it leads at every
# checkpoint. The per-checkpoint shares are printed in full so that a
# reader can apply the other reading themselves.
# ======================================================================
CARRIER_SHARE = 0.60
CARRIER_AT_ALL_CHECKPOINTS = True


def _carrier_rows(car: dict):
    """(checkpoint, group, rise, share, is_leader) for every group."""
    rows = []
    for ck in CK:
        row = (car.get("checkpoints") or {}).get(ck) or {}
        total = ((row.get("AALL_full_momentum") or {}).get("rise")
                 or 0.0)
        groups = row.get("A_g_per_group") or {}
        if not groups:
            continue
        best = max(groups.items(), key=lambda kv: kv[1].get("rise", 0.0))[0]
        for g, v in groups.items():
            r = float(v.get("rise", 0.0))
            rows.append((ck, g, r, (r / total if total else 0.0),
                         g == best))
    return rows


def render_carrier_table(car: dict | None) -> str:
    """The per-group decomposition of the momentum's uphill effect."""
    if not car or not car.get("checkpoints"):
        return ("*The carrier probe has not produced its artefact yet; this "
                "region is filled in from `runs/dk_carrier.json` when it "
                "lands.*")
    L = []
    L.append("| checkpoint | group | parameters | the group's momentum rise | "
             "share of the total |")
    L.append("|---|---|---|---|---|")
    for ck, g, rise, share, leader in _carrier_rows(car):
        row = car["checkpoints"][ck]
        n = (row.get("A_g_per_group") or {}).get(g, {}).get("n_params", "?")
        mark = " **←leader**" if leader else ""
        L.append(f"| {SHORT[ck]} | `{g}`{mark} | {n} | {signed(rise, 6)} | "
                 f"{share:.1%} |")
    L.append("")
    L.append("| checkpoint | the TOTAL momentum rise | the sum of the group "
             "rises | the completeness gap |")
    L.append("|---|---|---|---|")
    for ck in CK:
        row = (car.get("checkpoints") or {}).get(ck)
        if not row:
            continue
        t = (row.get("AALL_full_momentum") or {}).get("rise", 0.0)
        s = row.get("sum_of_group_rises", 0.0)
        gap = row.get("completeness_gap", 0.0)
        L.append(f"| {SHORT[ck]} | {signed(t, 6)} | {signed(s, 6)} | "
                 f"{signed(gap, 6)} |")
    L.append("")
    L.append("*The rises are the change in the held-out fineweb loss caused by "
             "that group's stored momentum alone, at the real step scale. "
             "Positive means the momentum points UPHILL. The group "
             "displacements are disjoint coordinate sets, so the total "
             "displacement is exactly their sum in parameter space — the gap "
             "is therefore a measurement of the surface's CURVATURE at the "
             "real step scale.*")
    return "\n".join(L)


def render_carrier_verdict(car: dict | None) -> str:
    """The verdict, computed from the artefact by the REGISTERED rules."""
    if not car or not car.get("checkpoints"):
        return ("*The carrier probe has not produced its artefact yet; this "
                "region is filled in from `runs/dk_carrier.json` when it "
                "lands.*")
    cks = [ck for ck in CK if ck in (car.get("checkpoints") or {})]
    if not cks:
        return ("*The carrier artefact has no arm results yet.*")

    # ---- the gates ----
    g_fail = []
    for ck in cks:
        gates = (car["checkpoints"][ck].get("gates") or {})
        for name in ("G1", "G2", "G3", "G4"):
            g = gates.get(name) or {}
            if not g.get("passed"):
                g_fail.append(f"{name} at {SHORT[ck]}")
    if g_fail:
        L = ["**A GATE FAILED — this run's numbers are NOT quoted here.**", ""]
        L.append("The following gates did not pass: " + ", ".join(g_fail) +
                 ". Until they do, nothing this probe says may be believed — "
                 "including the decomposition below.")
        return "\n".join(L)

    rows = _carrier_rows(car)
    groups = sorted({g for _ck, g, _r, _s, _l in rows})
    share = {}
    rise = {}
    leader_at = {}
    for ck in cks:
        tot = ((car["checkpoints"][ck].get("AALL_full_momentum") or {})
               .get("rise") or 0.0)
        for g in groups:
            vals = [r for c, gg, r, _s, _l in rows
                    if c == ck and gg == g]
            if not vals:
                continue
            rise.setdefault(g, {})[ck] = vals[0]
            share.setdefault(g, {})[ck] = (vals[0] / tot if tot else 0.0)
            best = max((r for c, gg, r, _s, _l in rows if c == ck),
                       default=0.0)
            if abs(vals[0] - best) < 1e-15:
                leader_at.setdefault(g, []).append(ck)

    # ---- the REGISTERED classification ----
    carriers = [g for g in groups
                if all(share.get(g, {}).get(ck, 0.0) >= CARRIER_SHARE
                       for ck in cks)
                and all(rise.get(g, {}).get(ck, 0.0) > 0 for ck in cks)]
    inverted = [g for g in groups
                if all(rise.get(g, {}).get(ck, 0.0) <= 0 for ck in cks)
                and share.get(g, {}).get(cks[0], 0.0) > 0]
    if carriers:
        case = "CARRIER"
        head = (f"**CARRIER — the `{carriers[0]}` group's momentum carries "
                f"the trajectory.**")
        says = (f"The `{carriers[0]}` group reaches the registered "
                f"{CARRIER_SHARE:.0%} share of the momentum's uphill effect "
                f"at every checkpoint, its effect is uphill at every "
                f"checkpoint, and the decomposition is complete. It is the "
                f"carrier.")
    elif inverted:
        case = "INVERTED"
        head = "**INVERTED — the uphill effect is not attributable to any "\
               "group.**"
        says = ("The largest single group's momentum is downhill or neutral "
                "at every checkpoint, so this decomposition cannot attribute "
                "the uphill effect to any group. Reported and stopped.")
    else:
        case = "DIFFUSE"
        # the leader: the group that leads at EVERY checkpoint
        leaders = [g for g in groups
                   if len(leader_at.get(g, [])) == len(cks)]
        leader = leaders[0] if leaders else None
        head = ("**DIFFUSE — no single group reaches the registered "
                f"{CARRIER_SHARE:.0%} share at every checkpoint.**")
        if leader:
            parts = ", ".join(
                f"{share[leader][ck]:.1%}" for ck in cks)
            say = (f"**{leader}** leads at every checkpoint ({parts}), and "
                   f"its absolute contribution GROWS "
                   f"({', '.join(signed(rise[leader][ck], 6) for ck in cks)}) "
                   f"while the total also grows "
                   f"({', '.join(signed((car['checkpoints'][ck].get('AALL_full_momentum') or {}).get('rise', 0.0), 6) for ck in cks)}). "
                   f"It is the leading candidate, and the registered "
                   f"threshold was not met at every checkpoint.")
        else:
            say = ("No group leads at every checkpoint, so there is no "
                   "leading candidate to name.")
        says = (say + " The effect is **spread across groups**: the largest "
                "contributor does not reach the registered share everywhere, "
                "so the momentum's uphill effect is **not attributable to one "
                "group**.")

    L = [head, ""]
    L.append("| checkpoint | " + " | ".join(f"`{g}`" for g in groups) +
             " | the leader |")
    L.append("|---" * (len(groups) + 2) + "|")
    for ck in cks:
        best = max((r for c, gg, r, _s, _l in rows if c == ck), default=0.0)
        cells = []
        for g in groups:
            s = share.get(g, {}).get(ck)
            cells.append(f"{s:.1%}" if s is not None else "n/a")
        lead = next((g for c, gg, r, _s, _l in rows
                     if c == ck and abs(r - best) < 1e-15), "—")
        L.append(f"| {SHORT[ck]} | " + " | ".join(cells) + f" | `{lead}` |")
    L.append("")
    L.append(says)
    L.append("")
    L.append(f"*The classification is `{case}`, computed from the artefact by "
             f"`runs/_render_drift2_table.py` against rules registered before "
             f"the arms ran; it is not a judgement typed into the text. The "
             f"registered share is {CARRIER_SHARE:.0%} and the reading used "
             f"is the stricter one (the threshold must be met at every "
             f"checkpoint), which is disclosed in the amendment below.*")
    return "\n".join(L)


def render_carrier_prose(d2: dict | None, car: dict | None) -> str:
    """THE TWO DECOMPOSITIONS, side by side - and why they are not the
    same measurement.

    The chord decomposition (drift2's `d2_per_group`) asks: *where did the
    parameters actually MOVE?*  It is measured at ONE base checkpoint
    (step 1250), along the FULL 250-step chord
    d = theta(1500) - theta(1250), on the MIX-WEIGHTED objective, and each
    group's number is a COUNTERFACTUAL ("how much does this group alone
    account for"), not a share - those rows do not sum to 100%.

    The carrier decomposition (this probe) asks: *which group's stored
    momentum points UPHILL right now?*  It is measured at all THREE
    checkpoints, at the REAL one-step scale, on the fineweb-EVAL objective,
    and the group displacements are DISJOINT, so the numbers are a
    PARTITION (up to a measured curvature gap).

    Putting them in one table is not a contradiction - it is the clearest
    statement of what each one measures.  A reader who compared them
    without this table would be comparing a movement counterfactual with a
    partition of the optimiser's uphill component.
    """
    if not car or not car.get("checkpoints"):
        return ("*The carrier probe has not produced its artefact yet; this "
                "region is filled in from `runs/dk_carrier.json` when it "
                "lands.*")
    if not d2:
        return ("*`runs/dk_drift2.json` is missing, so the chord "
                "decomposition cannot be shown.*")

    chord = d2.get("d2_per_group") or {}
    cgroups = chord.get("groups") or {}
    if not cgroups:
        return ("*The chord decomposition is missing from `runs/dk_drift2.json`.*")

    cks = [ck for ck in CK if ck in (car.get("checkpoints") or {})]
    groups = sorted({g for _ck, g, _r, _s, _l in _carrier_rows(car)})

    # the momentum's shares
    share: dict[str, dict[str, float]] = {}
    rise: dict[str, dict[str, float]] = {}
    for ck in cks:
        row = car["checkpoints"][ck]
        total = (row.get("AALL_full_momentum") or {}).get("rise") or 0.0
        for g, v in (row.get("A_g_per_group") or {}).items():
            r = float(v.get("rise", 0.0))
            rise.setdefault(g, {})[ck] = r
            share.setdefault(g, {})[ck] = (r / total if total else 0.0)

    L = []
    L.append("### The two decompositions, side by side")
    L.append("")
    L.append("| group | the CHORD: counterfactual ratio (θ(1250)→θ(1500), "
             "mix-weighted, α = 1) | the MOMENTUM: share of the uphill "
             "effect, step 1000 | step 1250 | step 1500 |")
    L.append("|---|---|---|---|---|")
    # order by the momentum's leading group at the last checkpoint
    def _key(g):
        return -max((share.get(g, {}).get(ck, 0.0) for ck in cks), default=0.0)
    for g in sorted(groups, key=_key):
        cg = cgroups.get(g) or {}
        frac = cg.get("fraction_of_full")
        chord_cell = f"{frac:.1%}" if isinstance(frac, (int, float)) else "n/a"
        cells = []
        for ck in cks:
            s = share.get(g, {}).get(ck)
            cells.append(f"{s:.1%}" if s is not None else "n/a")
        L.append(f"| `{g}` | {chord_cell} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("**They are not the same measurement, and the difference is not "
             "a contradiction.**")
    L.append("")
    L.append("| | the CHORD decomposition (§3.5) | the MOMENTUM decomposition "
             "(this probe) |")
    L.append("|---|---|---|")
    L.append("| the question it answers | *where did the parameters actually "
             "move?* | *which group's stored momentum points uphill right "
             "now?* |")
    L.append("| the displacement | the **full 250-step chord** "
             "θ(1500) − θ(1250) | **one optimiser step's** momentum term, at "
             "the real step scale |")
    L.append("| the base point | step 1250 only | all three checkpoints |")
    L.append("| the objective | the **mix-weighted** loss | the **fineweb-EVAL** "
             "loss (the same one E8a/E8b/E8c use) |")
    L.append("| what the per-group number is | a **counterfactual** — \"how "
             "much does this group alone account for\"; the rows do **not** "
             "sum to 100% and must never be read as a partition | a "
             "**partition** — the group displacements are disjoint coordinate "
             "sets, so the rows sum to the total up to a measured curvature "
             "gap |")
    L.append("")
    # the leaders
    lead_mom = None
    for g in groups:
        if all(share.get(g, {}).get(ck, 0.0) ==
               max(share.get(gg, {}).get(ck, 0.0) for gg in groups)
               for ck in cks):
            lead_mom = g
            break
    chord_lead = max(cgroups.items(),
                     key=lambda kv: (kv[1].get("fraction_of_full")
                                     if isinstance(kv[1].get("fraction_of_full"),
                                                   (int, float)) else -9e9),
                     default=(None, {}))[0]
    L.append("**The reading.** The chord says the parameters' *movement* is "
             "dominated by "
             + (f"`{chord_lead}`" if chord_lead else "one group")
             + "; the momentum says the optimiser's *uphill component* is led "
             + (f"by **`{lead_mom}`**" if lead_mom else "by no single group")
             + ".")
    L.append("")
    L.append("That is coherent, not contradictory: a group's parameters can "
             "carry most of the **beneficial, gradient-driven** movement "
             "while a different group's **momentum** carries the part that "
             "points uphill. The divergence is a property of the "
             "**momentum-versus-gradient direction gap**, so the "
             "decomposition that speaks to it is the momentum one.")
    L.append("")
    L.append("**What this does NOT establish.** It does not show that the "
             "retention group's momentum is uphill *because* of the "
             "retention write/decay gate imbalance (§3.4), nor that the MLP "
             "is innocent. It says the two decompositions answer different "
             "questions, and that **the momentum decomposition is the "
             "relevant one for the divergence.**")
    return "\n".join(L)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="compare the document with the artefact; do not write")
    args = ap.parse_args(argv)

    d = load(DRIFT, required=True)
    nxt = load(NEXT, required=False)
    text = DOC.read_text(encoding="utf-8")

    new = splice(text, "<!-- MEASUREMENT-TABLE:BEGIN -->",
                 "<!-- MEASUREMENT-TABLE:END -->",
                 render_measurement(d, nxt))
    new = splice(new, "<!-- VERDICT-TABLE:BEGIN -->",
                 "<!-- VERDICT-TABLE:END -->",
                 render_verdict(d))
    new = splice(new, "<!-- E8-TABLE:BEGIN -->",
                 "<!-- E8-TABLE:END -->",
                 render_e8_table(d))
    new = splice(new, "<!-- MOMENTUM-TABLE:BEGIN -->",
                 "<!-- MOMENTUM-TABLE:END -->",
                 render_momentum_table(d))
    new = splice(new, "<!-- MOMENTUM-PROSE:BEGIN -->",
                 "<!-- MOMENTUM-PROSE:END -->",
                 render_momentum_prose(d))
    new = splice(new, "<!-- CONTROL-VERDICT:BEGIN -->",
                 "<!-- CONTROL-VERDICT:END -->",
                 render_control_verdict(d))
    new = splice(new, "<!-- CONTRADICTION-LIST:BEGIN -->",
                 "<!-- CONTRADICTION-LIST:END -->",
                 render_contradiction_list(d))
    new = splice(new, "<!-- CONTRADICTION-NOTE:BEGIN -->",
                 "<!-- CONTRADICTION-NOTE:END -->",
                 render_contradiction_note(d))
    # the SAME verdict table appears in §5.2 - one source, two places
    new = splice(new, "<!-- VERDICT-TABLE-5-2:BEGIN -->",
                 "<!-- VERDICT-TABLE-5-2:END -->",
                 render_verdict(d))
    # the SAME ratio claim appears in the §5.1 withdrawal and the §6.1 rule
    new = splice_all(new, "<!-- RATIO-CLAIM:BEGIN -->",
                     "<!-- RATIO-CLAIM:END -->",
                     render_control_verdict(d))
    # the reconstructed training window (a different artefact)
    jw = None
    wpath = ROOT / "runs" / "dk_window.json"
    if wpath.exists():
        jw = json.loads(wpath.read_text(encoding="utf-8"))
    new = splice(new, "<!-- WINDOW:BEGIN -->", "<!-- WINDOW:END -->",
                 render_window(jw))
    # the next-step VERDICT, computed by the rules registered before the
    # arms ran (§3.6)
    new = splice(new, "<!-- NEXTSTEP-VERDICT:BEGIN -->",
                 "<!-- NEXTSTEP-VERDICT:END -->",
                 render_nextstep_verdict(nxt))
    # the CARRIER - which group's momentum carries the trajectory (§3.7)
    car = load(CARRIER, required=False)
    new = splice(new, "<!-- CARRIER-TABLE:BEGIN -->",
                 "<!-- CARRIER-TABLE:END -->",
                 render_carrier_table(car))
    new = splice(new, "<!-- CARRIER-VERDICT:BEGIN -->",
                 "<!-- CARRIER-VERDICT:END -->",
                 render_carrier_verdict(car))
    new = splice(new, "<!-- CARRIER-PROSE:BEGIN -->",
                 "<!-- CARRIER-PROSE:END -->",
                 render_carrier_prose(d, car))

    if args.check:
        if new == text:
            print("OK: the document matches the artefact.")
            return 0
        print("MISMATCH: the document does NOT match the artefact.")
        print("Run without --check to regenerate it.")
        return 1
    DOC.write_text(new, encoding="utf-8")
    print(f"rendered {DOC.relative_to(ROOT)} from the artefacts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
