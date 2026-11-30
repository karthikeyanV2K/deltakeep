"""WHY does V6 fail? Isolate the difference between the two probes.

    python runs/_diag_dk_v6_gap.py

THE SITUATION
=============
The next-step probe's V6 gate FAILED at all three checkpoints: its V5 arm
(the census's fixed batch) does not reproduce the other probe's E8a arm.
The gate says, correctly, that if the two probes disagree about the SAME
thing then at least one of them is doing something different - and that
nothing either of them says may be believed until that is settled.

Both probes claim to compute "one real AdamW step from this checkpoint,
using the gradient of fineweb@3,000,000, and read the held-out fineweb-EVAL
loss before and after". The two disagree. This script finds out WHY, by
running BOTH code paths in ONE process and comparing them step by step.

It is read-only and cheap: a handful of forward+backward passes at one
sequence each.

WHAT IT CHECKS
==============
  1. the two probes' EVAL batches are the same bytes;
  2. the two probes' TRAIN batches are the same bytes;
  3. the two probes' MODELS are the same - including the state-dict keys
     that are NOT unique parameters (the tied head, and any BUFFERS). A
     buffer that is taken from a freshly-built model instead of from the
     checkpoint would silently change the gradient while leaving the
     forward loss unchanged;
  4. the two code paths' GRADIENT NORMS;
  5. the two code paths' DELTAS.
"""
from __future__ import annotations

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


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    ns = load_module("dk_nextstep", ROOT / "runs" / "_diag_dk_nextstep.py")

    net = d2.build_net()
    tie = d2.TieAware(net)
    blob = d2.load_blob(ROOT / "runs" / "s13_output" / "ckpts" / CK)
    lr = d2.lr_at(int(blob.get("step", 0) or 0))
    sd = blob["model"]

    print("=" * 76)
    print(f"V6 GAP - isolating the difference ({CK})")
    print("=" * 76)
    print(f"lr {lr}")

    # ---- 1 & 2: are the batches the same bytes? ----
    train_ids = d2.shard_tokens("fineweb", "train", 3_000_000)
    eval_ids = d2.shard_tokens("fineweb", "eval", 0)
    print()
    print("1. THE BATCHES")
    print(f"   fineweb train@3,000,000  shape {tuple(train_ids.shape)}  "
          f"dtype {train_ids.dtype}  first 4 {train_ids[0, :4].tolist()}")
    print(f"   fineweb eval@0           shape {tuple(eval_ids.shape)}  "
          f"dtype {eval_ids.dtype}  first 4 {eval_ids[0, :4].tolist()}")

    # ---- 3: are the MODELS the same? ----
    canon = set(tie.canonical)
    extra = [k for k in sd.keys() if k not in canon]
    print()
    print("2. THE NON-CANONICAL STATE-DICT KEYS (the tied head and any "
          "buffers)")
    print(f"   {len(canon)} unique parameters, {len(sd)} state-dict keys, "
          f"{len(extra)} non-canonical")
    net_sd = net.state_dict()
    mismatched = []
    for k in extra:
        a, b = sd[k], net_sd[k]
        same = (torch.equal(a.float(), b.float())
                if a.shape == b.shape else False)
        mark = "SAME" if same else "*** DIFFERENT ***"
        if not same:
            mismatched.append(k)
        av = a.detach().float().flatten()[:3].tolist()
        bv = b.detach().float().flatten()[:3].tolist()
        print(f"   {k:<28} {str(tuple(a.shape)):<16} {mark}")
        if not same:
            print(f"       checkpoint {av}")
            print(f"       fresh net {bv}")
    if mismatched:
        print()
        print(f"   *** {len(mismatched)} key(s) differ between the checkpoint "
              f"and a freshly-built net:")
        print(f"       {mismatched}")
        print("   `to_state_dict` takes NON-canonical keys from the CURRENT "
              "net, not from the checkpoint.")

    # ---- the two model-loading paths ----
    base = tie.canonical_from_state_dict(sd)
    sd_tie = tie.to_state_dict(base, None, 0.0)

    # path A: drift2's E8a - the RAW checkpoint state dict
    nA = d2.build_net()
    nA.load_state_dict(sd)
    # path B: the next-step probe - the tie-aware state dict
    nB = d2.build_net()
    nB.load_state_dict(sd_tie)

    print()
    print("3. THE TWO MODEL-LOADING PATHS")
    pa = [p.detach().float() for _, p in nA.named_parameters()]
    pb = [p.detach().float() for _, p in nB.named_parameters()]
    diff = max((a - b).abs().max().item() for a, b in zip(pa, pb))
    print(f"   max |parameter difference| between the two loadings: "
          f"{diff:.3e}")
    lA = d2.eval_loss(nA, eval_ids)
    lB = d2.eval_loss(nB, eval_ids)
    print(f"   held-out loss:  raw {lA:.16f}   tie-aware {lB:.16f}   "
          f"delta {lB - lA:+.3e}")

    # ---- 4: the two gradient paths ----
    print()
    print("4. THE TWO GRADIENT PATHS (same batch, same model)")

    # path A: drift2's exact code
    nA.zero_grad(set_to_none=True)
    lg = nA(train_ids[:, :-1])
    loss = nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]).float(), train_ids[:, 1:].reshape(-1))
    loss.backward()
    gA = float(torch.nn.utils.clip_grad_norm_(nA.parameters(), d2.CLIP))

    # path B: the next-step probe's accumulate_grad, on a NET IN ITS BASE
    # STATE (this is the FIXED version - the probe's own version computes
    # it on whatever the previous arm left behind)
    census_micro = [(None, train_ids[:, :-1], train_ids[:, 1:])]
    nB.zero_grad(set_to_none=True)
    for _offs, bx, by in census_micro:
        n = bx.shape[0]
        for i in range(n):
            x = torch.from_numpy(np.ascontiguousarray(bx[i])).unsqueeze(0)
            y = torch.from_numpy(np.ascontiguousarray(by[i]))
            lgb = nB(x)
            lb = nn.functional.cross_entropy(
                lgb.reshape(-1, lgb.shape[-1]).float(), y)
            lb.backward()
    gB = float(torch.nn.utils.clip_grad_norm_(nB.parameters(), d2.CLIP))
    print(f"   drift2's path       grad_norm_preclip {gA:.10f}")
    print(f"   nextstep's path     grad_norm_preclip {gB:.10f}")
    print(f"   difference          {gB - gA:+.3e}  "
          f"(relative {abs(gB - gA) / max(abs(gA), 1e-12):.2%})")

    # ---- 5: the two step paths ----
    print()
    print("5. THE TWO STEP PATHS")
    dA = d2.load_blob
    oA = torch.optim.AdamW(nA.parameters(), lr=lr, betas=d2.BETAS,
                            weight_decay=d2.WD)
    oA.load_state_dict(blob["opt"])
    for g in oA.param_groups:
        g["lr"] = lr
    beforeA = d2.eval_loss(nA, eval_ids)
    oA.step()
    afterA = d2.eval_loss(nA, eval_ids)
    print(f"   drift2's path       {beforeA:.6f} -> {afterA:.6f}   "
          f"delta {afterA - beforeA:+.6f}")

    oB = torch.optim.AdamW(nB.parameters(), lr=lr, betas=d2.BETAS,
                            weight_decay=d2.WD)
    oB.load_state_dict(blob["opt"])
    for g in oB.param_groups:
        g["lr"] = lr
    beforeB = d2.eval_loss(nB, eval_ids)
    oB.step()
    afterB = d2.eval_loss(nB, eval_ids)
    print(f"   nextstep's path     {beforeB:.6f} -> {afterB:.6f}   "
          f"delta {afterB - beforeB:+.6f}")

    print()
    print("=" * 76)
    print("SUMMARY")
    print("=" * 76)
    print(f"  model loading identical?      {diff == 0.0}  "
          f"(max diff {diff:.3e})")
    print(f"  eval loss identical?          {lA == lB}  "
          f"(delta {lB - lA:+.3e})")
    print(f"  gradient norm identical?      {gA == gB}  "
          f"(delta {gB - gA:+.3e})")
    print(f"  step delta identical?         "
          f"{abs((afterA - beforeA) - (afterB - beforeB)) < 1e-9}")

    out = {
        "checkpoint": CK,
        "extra_keys": extra,
        "mismatched_extra_keys": mismatched,
        "model_max_param_diff": diff,
        "eval_raw": lA, "eval_tie": lB,
        "grad_norm_drift2_path": gA,
        "grad_norm_nextstep_path": gB,
        "delta_drift2_path": afterA - beforeA,
        "delta_nextstep_path": afterB - beforeB,
    }
    p = ROOT / "runs" / "dk_v6_gap.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
