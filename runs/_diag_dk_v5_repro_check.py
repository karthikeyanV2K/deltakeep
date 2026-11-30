"""Does the Defect 8 fix make V5 reproduce the census arm? ONE checkpoint.

    python runs/_diag_dk_v5_repro_check.py

WHY THIS FILE EXISTS
====================
The next-step probe's V6 cross-artefact gate FAILED: its V5 arm (the
census's fixed batch) did not reproduce the other probe's E8a arm. The
cause was Defect 8 - `Optimizer.load_state_dict` ALIASES the saved state
tensors, and `opt.step()` mutates them in place, so every arm that loaded
the same checkpoint's optimiser state advanced a SHARED momentum.

This script is the CHEAP test of the fix: it runs the corrected V5 arm at
ONE checkpoint and requires it to reproduce the other probe's E8a. It
costs about a minute, so the expensive re-run is only scheduled once the
cheap test says the fix works.

It also asserts the fix's MECHANISM directly: after the arm has stepped,
the checkpoint's saved optimiser state must be UNCHANGED.

THE RULES
=========
* A fix that is not proved against the real artefact is not a fix.
* A check that cannot fail is not a check. This one CAN fail - and did:
  the first version of the probe failed it, at all three checkpoints.

READ-ONLY with respect to the checkpoints.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CK = "step_1000.pt"
TOL = 0.01          # the V6 gate's tolerance, in nats


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    net = d2.build_net()
    tie = d2.TieAware(net)
    blob = d2.load_blob(ROOT / "runs" / "s13_output" / "ckpts" / CK)
    lr = d2.lr_at(int(blob.get("step", 0) or 0))
    opt_state = blob["opt"]
    train_ids = d2.shard_tokens("fineweb", "train", 3_000_000)
    eval_ids = d2.shard_tokens("fineweb", "eval", 0)

    print("=" * 76)
    print("DEFECT 8 FIX - does V5 reproduce the census arm?")
    print("=" * 76)
    print(f"checkpoint {CK}, lr {lr}")

    # the saved state's fingerprint, BEFORE anything steps
    def fingerprint(state) -> float:
        k = next(iter(state["state"].keys()))
        e = state["state"][k]["exp_avg"]
        return float(e.detach().float().abs().sum().item())

    fp_before = fingerprint(opt_state)

    # ---- the corrected V5 arm ----
    base = tie.canonical_from_state_dict(blob["model"])
    net.load_state_dict(tie.to_state_dict(base, None, 0.0))
    before = d2.eval_loss(net, eval_ids)

    net.zero_grad(set_to_none=True)
    lg = net(train_ids[:, :-1])
    loss = nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(), train_ids[:, 1:].reshape(-1))
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), d2.CLIP))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, betas=d2.BETAS,
                            weight_decay=d2.WD)
    opt.load_state_dict(copy.deepcopy(opt_state))
    for g in opt.param_groups:
        g["lr"] = lr
    opt.step()
    after = d2.eval_loss(net, eval_ids)
    delta = after - before

    fp_after = fingerprint(opt_state)

    # ---- the reference ----
    d2a = json.loads((ROOT / "runs" / "dk_drift2.json").read_text(
        encoding="utf-8"))
    e8a = d2a["e8_reconciliation"][CK]["e8a_census_step"]["delta"]
    diff = abs(delta - e8a)

    print()
    print("1. THE CORRECTED V5 ARM")
    print(f"   held-out fineweb-EVAL  {before:.6f} -> {after:.6f}")
    print(f"   delta                   {delta:+.6f}")
    print(f"   grad_norm_preclip       {gnorm:.6f}")
    print()
    print("2. THE OTHER PROBE'S E8a (the reference)")
    print(f"   delta                   {e8a:+.6f}")
    print(f"   |difference|            {diff:.6f}   (tolerance {TOL})")
    print()
    print("3. THE FIX'S MECHANISM - the checkpoint's saved state must be "
          "UNCHANGED")
    print(f"   exp_avg fingerprint before {fp_before:.10f}")
    print(f"   exp_avg fingerprint after  {fp_after:.10f}")
    print(f"   unchanged?                {fp_before == fp_after}")

    ok_repro = diff <= TOL
    ok_state = fp_before == fp_after
    print()
    print("=" * 76)
    print(f"  reproduces E8a within {TOL} nats : {'PASS' if ok_repro else 'FAIL'}")
    print(f"  the saved state is untouched      : {'PASS' if ok_state else 'FAIL'}")
    print("=" * 76)

    out = {"checkpoint": CK, "lr": lr,
           "v5_delta_fixed": delta, "e8a_delta": e8a,
           "abs_diff": diff, "tolerance": TOL,
           "reproduces": bool(ok_repro),
           "grad_norm_preclip": gnorm,
           "saved_state_fingerprint_before": fp_before,
           "saved_state_fingerprint_after": fp_after,
           "saved_state_untouched": bool(ok_state),
           "probe": pathlib.Path(__file__).name,
           "probe_sha256": hashlib.sha256(
               pathlib.Path(__file__).read_bytes()).hexdigest()}
    p = ROOT / "runs" / "dk_defect8_fix_check.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {p.relative_to(ROOT)}")
    return 0 if (ok_repro and ok_state) else 1


if __name__ == "__main__":
    sys.exit(main())
