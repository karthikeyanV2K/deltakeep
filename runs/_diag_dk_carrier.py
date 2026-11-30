"""WHICH PARAMETER GROUP'S MOMENTUM CARRIES THE TRAJECTORY?  (0 GPU-hours)

    python runs/_diag_dk_carrier.py

THE QUESTION
============
Case A (the next-step probe) exonerated the DATA. §3.5 measured the
geometry: the surface along the drift is CURVED, and the optimiser's own
update points ALONG the drift while the current gradient is ORTHOGONAL to
it. E8b measured the stored momentum alone: it points UPHILL.

So the momentum is what carries the trajectory, and it carries it uphill.
§3.5 also measured a parameter-space decomposition of the DRIFT CHORD (the
MLP 96.5%), but the chord is not what moves the model - the MOMENTUM
UPDATE is. The carrier question has never actually been asked.

THE DESIGN
==========
At each checkpoint, read the checkpoint's OWN stored optimiser state (m, v),
form the bias-corrected update  upd = -m_hat/(sqrt(v_hat)+eps), and form
the displacement one optimiser step would make:

    delta = lr * upd + (-lr * wd * p)

Then measure the held-out loss (fineweb-EVAL - the SAME objective E8a, E8b
and E8c use) under four kinds of displacement:

    A0      the weight-decay term only, no momentum anywhere  (the baseline)
    AALL    the full momentum-only displacement               (the total)
    A_g     only group g's momentum, plus the weight decay    (one group)
    AGRAD   the full real optimiser step                      (comparability)

The group displacements are DISJOINT coordinate sets, so the total
displacement is exactly the sum of the six group displacements in
parameter space. The only reason the losses do not add up is the CURVATURE
of the surface - which makes the completeness check (G3) a MEASUREMENT OF
THE CURVATURE AT THE REAL STEP SCALE, not a nuisance.

THE GATES (registered before the arms ran)
==========================================
  G1  AALL's rise reproduces E8b's recorded real_step_rise to within
      0.005 nats - this probe computes the same quantity E8b did.
  G2  AGRAD reproduces E8a's recorded delta to within 0.01 nats - the
      CROSS-ARTEFACT gate. If this probe cannot reproduce the other
      probe's arm, nothing it says may be believed.
  G3  sum_g(group_g_rise) equals total_momentum_rise to within 0.005 nats.
      If it FAILS, no partition is claimed.
  G4  A0 moves the loss by less than 0.001 nats - weight decay alone must
      be negligible, or the baseline is wrong.

DEFECTS THIS PROBE MUST NOT REPEAT
==================================
  * Defect 8 - the saved optimiser state is ALIASED, not copied. Every
    load_state_dict here gets a copy.deepcopy.
  * Defect 9 - a gradient must be computed at the state it claims to
    describe. The AGRAD arm reloads the base state first.
  * Defect 5 - one objective. EVERY arm here is read on fineweb-EVAL.
  * Defect 1  - the tied head. The tie-aware state dict re-establishes it.

READ-ONLY with respect to the checkpoints.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "dk_carrier.json"
DRIFT2 = ROOT / "runs" / "dk_drift2.json"

CK = ("step_1000.pt", "step_1250.pt", "step_1500.pt")
SHORT = {"step_1000.pt": "step 1000", "step_1250.pt": "step 1250",
         "step_1500.pt": "step 1500"}

# ---- the REGISTERED thresholds -------------------------------------------
TOL_G1 = 0.005       # nats - AALL must reproduce E8b
TOL_G2 = 0.01        # nats - AGRAD must reproduce E8a
TOL_G3 = 0.005       # nats - the group rises must sum to the total
TOL_G4 = 0.001       # nats - the weight-decay-only baseline must be still
CARRIER_SHARE = 0.60  # the share a single group must reach to be the carrier


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _lower_priority() -> str:
    try:
        os_nice = __import__("os").nice
        os_nice(5)
        return "nice(5)"
    except Exception:
        try:
            import ctypes
            BELOW_NORMAL = 0x00004000
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)
            return "BELOW_NORMAL_PRIORITY_CLASS"
        except Exception:
            return "unchanged"


def main() -> int:
    t0 = time.time()
    prio = _lower_priority()
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")

    print("=" * 78)
    print("THE CARRIER - which group's momentum carries the trajectory?")
    print("=" * 78)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, "
          f"priority {prio}")
    print(f"registered thresholds: G1 {TOL_G1}, G2 {TOL_G2}, G3 {TOL_G3}, "
          f"G4 {TOL_G4}, carrier share {CARRIER_SHARE}")

    net = d2.build_net()
    tie = d2.TieAware(net)
    names = list(tie.canonical)
    groups = d2.group_slices(names)
    print(f"unique parameters {len(names)} in {len(groups)} groups: "
          + ", ".join(f"{g} ({len(v)})" for g, v in groups.items()))

    # the ONE held-out source - every arm is read on it (Defect 5)
    fineweb_src = ("fineweb-EVAL",
                   d2.shard_tokens("fineweb", "eval", 0), 0.4555)
    train_ids = d2.shard_tokens("fineweb", "train", 3_000_000)

    drift2 = None
    if DRIFT2.exists():
        drift2 = json.loads(DRIFT2.read_text(encoding="utf-8"))
    else:
        print("runs/dk_drift2.json is MISSING - G1 and G2 cannot run")
        return 1

    out = {
        "probe": pathlib.Path(__file__).name,
        "probe_sha256": hashlib.sha256(
            pathlib.Path(__file__).read_bytes()).hexdigest(),
        "objective": "fineweb-EVAL",
        "thresholds": {"G1": TOL_G1, "G2": TOL_G2, "G3": TOL_G3,
                       "G4": TOL_G4, "carrier_share": CARRIER_SHARE},
        "groups": {g: len(v) for g, v in groups.items()},
        "checkpoints": {},
    }

    for ck in CK:
        print()
        print("=" * 78)
        print(f"checkpoint {ck}")
        print("=" * 78)
        # a FRESH net per checkpoint: the model object is mutated by the
        # arms, and a shared one would carry state between checkpoints
        # (the same mistake as Defect 9, one level up).
        net = d2.build_net()
        blob = d2.load_blob(ROOT / "runs" / "s13_output" / "ckpts" / ck)
        ck_step = int(blob.get("step", 0) or 0)
        lr = d2.lr_at(ck_step)
        base = tie.canonical_from_state_dict(blob["model"])

        # ---- the momentum's displacement, from the checkpoint's OWN state --
        tie.base_now = base
        info = d2.adam_update_direction(blob, tie, lr)
        if info is None:
            print("  no usable optimiser state - skipping")
            continue
        upd = info["update"]
        wd_term = info["wd"]

        # the TOTAL momentum-only displacement
        full = {n: lr * upd[n] + wd_term[n] for n in tie.canonical}
        # the BASELINE: weight decay only
        base_only = {n: wd_term[n] for n in tie.canonical}

        def loss_with(displacement: dict) -> float:
            return d2.loss_on_source(tie, base, displacement, 1.0, fineweb_src)

        l_base = loss_with(base_only)
        l_full = loss_with(full)
        print(f"  A0   weight-decay only        loss {l_base:.6f}")
        print(f"  AALL the full momentum step  loss {l_full:.6f}   "
              f"rise {l_full - l_base:+.6f}")

        # ---- the per-group arms ----
        per_group = {}
        for g in d2.GROUPS:
            members = set(groups[g])
            if not members:
                continue
            disp = {n: (lr * upd[n] + wd_term[n] if n in members
                        else wd_term[n]) for n in tie.canonical}
            lg = loss_with(disp)
            per_group[g] = {"loss": lg, "rise": lg - l_base,
                            "n_params": len(members)}
            print(f"  A_{g:<20} loss {lg:.6f}   rise {lg - l_base:+.6f}")
            gc.collect()

        # ---- AGRAD: the full real optimiser step (the comparability arm) --
        # DEFECT 9 FIX: reload the BASE state first, so the gradient is the
        # gradient at the checkpoint's weights.
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        before = d2.eval_loss(net, fineweb_src[1])
        net.zero_grad(set_to_none=True)
        lg_ = net(train_ids[:, :-1])
        loss_ = nn.functional.cross_entropy(
            lg_.reshape(-1, lg_.shape[-1]).float(), train_ids[:, 1:].reshape(-1))
        loss_.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), d2.CLIP))
        # DEFECT 8 FIX: deepcopy the saved state before loading it.
        opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=d2.BETAS,
                                weight_decay=d2.WD)
        opt.load_state_dict(copy.deepcopy(blob["opt"]))
        for gp in opt.param_groups:
            gp["lr"] = lr
        opt.step()
        after = d2.eval_loss(net, fineweb_src[1])
        agrad = {"before": before, "after": after, "delta": after - before,
                 "grad_norm_preclip": gnorm}
        print(f"  AGRAD the full real step     loss {after:.6f}   "
              f"delta {after - before:+.6f}")
        del opt
        gc.collect()

        # ---- the gates ----
        e8 = drift2.get("e8_reconciliation", {}).get(ck, {})
        e8a = (e8.get("e8a_census_step") or {}).get("delta")
        e8b = e8.get("e8b_momentum_only")

        total_rise = l_full - l_base
        g1_diff = abs(total_rise - e8b) if e8b is not None else None
        g1 = (g1_diff is not None and g1_diff <= TOL_G1)
        g2_diff = abs(agrad["delta"] - e8a) if e8a is not None else None
        g2 = (g2_diff is not None and g2_diff <= TOL_G2)
        g4 = abs(l_base - before) <= TOL_G4
        sum_group = sum(v["rise"] for v in per_group.values())
        g3_diff = abs(sum_group - total_rise)
        g3 = g3_diff <= TOL_G3

        print()
        print(f"  G1 AALL reproduces E8b ({e8b:+.6f}): "
              f"{'PASS' if g1 else 'FAIL'}   |diff| {g1_diff:.6f}")
        print(f"  G2 AGRAD reproduces E8a ({e8a:+.6f}): "
              f"{'PASS' if g2 else 'FAIL'}   |diff| {g2_diff:.6f}")
        print(f"  G3 the group rises sum to the total: "
              f"{'PASS' if g3 else 'FAIL'}   |diff| {g3_diff:.6f}   "
              f"(sum {sum_group:+.6f} vs total {total_rise:+.6f})")
        print(f"  G4 the weight-decay baseline is still: "
              f"{'PASS' if g4 else 'FAIL'}   moved {l_base - before:+.6f}")

        out["checkpoints"][ck] = {
            "checkpoint_step": ck_step,
            "lr": lr,
            "A0_weight_decay_only": {"loss": l_base,
                                     "move": l_base - before},
            "AALL_full_momentum": {"loss": l_full, "rise": total_rise},
            "A_g_per_group": per_group,
            "AGRAD_full_step": agrad,
            "sum_of_group_rises": sum_group,
            "completeness_gap": sum_group - total_rise,
            "gates": {
                "G1": {"checked": True, "passed": bool(g1),
                       "e8b_momentum_only": e8b, "ours": total_rise,
                       "abs_diff": g1_diff, "tolerance": TOL_G1},
                "G2": {"checked": True, "passed": bool(g2),
                       "e8a_delta": e8a, "ours": agrad["delta"],
                       "abs_diff": g2_diff, "tolerance": TOL_G2},
                "G3": {"checked": True, "passed": bool(g3),
                       "sum_of_group_rises": sum_group,
                       "total_momentum_rise": total_rise,
                       "abs_diff": g3_diff, "tolerance": TOL_G3},
                "G4": {"checked": True, "passed": bool(g4),
                       "move": l_base - before, "tolerance": TOL_G4},
            },
        }
        # write after every checkpoint: an interrupted run keeps its work
        OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  wrote {OUT.relative_to(ROOT)}")
        blob = None
        del base, info, upd, wd_term, full, base_only, net
        gc.collect()

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {OUT.relative_to(ROOT)}  ({out['elapsed_s']:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
