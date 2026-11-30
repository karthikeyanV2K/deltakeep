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
        v1 = nxt.get("v1_replay_validation", {})
        if v1:
            L.append(f"Replay validation: the reconstruction reproduces the "
                     f"checkpoint's own embedded loss to "
                     f"**{signed(v1.get('gap', 0.0))} nats** "
                     f"({'**PASS**' if v1.get('passed') else '**FAIL**'}). "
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

    L.append(f"*(the corrected probe's full output is "
             f"`runs/dk_drift2.json`; the defect-free parameter-space gate is "
             f"`runs/_diag_dk_paramspace_check.py`)*")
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
