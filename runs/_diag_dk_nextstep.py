"""THE TRAINER'S EXACT NEXT STEP. 0 GPU-hours.

    python runs/_diag_dk_nextstep.py

THE PARADOX THIS RESOLVES
-------------------------
Three measurements are now on the table, and they do not obviously fit
together:

  (a) The trajectory's loss RISES: the checkpoints' own embedded training
      loss goes 6.1354 (step 1000) -> 6.6021 (step 1250) -> 6.6737
      (step 1500), and the held-out fineweb-EVAL loss goes 7.5253 ->
      7.8721 -> 8.2287.

  (b) One real AdamW step from each of those checkpoints, using the
      gradient of one fineweb training batch, LOWERS the held-out loss by
      0.039 / 0.053 / 0.063 nats (the census's C4, reproduced exactly in
      `_diag_dk_drift2.py`'s E8a).

  (c) The optimiser's own momentum update, at the same scale, RAISES the
      loss by 0.014 / 0.022 / 0.018 nats (E7's momentum-only arm).

(a) and (b) cannot both describe the same trajectory: if every step really
lowers the held-out loss by ~0.05 nats, 250 steps would lower it by ~12
nats, not raise it by 0.35.

THE HYPOTHESIS THIS TESTS
-------------------------
(b) used the gradient of ONE fixed batch, and the trainer never used that
batch: the trainer's data policy is a per-source RANDOM START OFFSET with
a CONTIGUOUS walk (`BudgetedCorpus`). The trainer's step S+1 therefore used
a *different* batch, from a *different* part of the corpus, and the
question is whether the trainer's own next step behaves like (b) or like
the rising trajectory in (a).

Because the data order is deterministic (seed 13, the trainer's own
`budget.plan` and `BudgetedCorpus`), the trainer's EXACT next step can be
reconstructed - not approximated.

THE CHECKS
----------
  V1  REPLAY VALIDATION. Reconstruct the 100 micro-batch losses that the
      checkpoint's embedded loss is the mean of, and compare the mean with
      the embedded value. If the replay is wrong, this fails and NOTHING
      else in this script may be believed. (The trainer computed those
      losses with bf16 autocast; this probe uses fp32, so a small
      difference is expected and a LARGE one is a failure.)

  V2  THE EXACT NEXT STEP. The trainer's real step S+1 - the real four
      micro-batches, the real accumulated gradient, the real clipping, the
      real lr from the schedule - applied to the checkpoint, and the
      held-out loss measured before and after.

  V3  THE lr = 0 CONTROL. The same gradient, no step. Must move exactly
      0.0000. A control that cannot fail is not a control.

  V4  THE MOMENTUM-ZEROED ARM. The same fresh gradient with the stored
      momentum wiped, so the step is carried by the fresh gradient alone.

  V5  THE CENSUS'S ARM, for comparison. The same thing but with the
      gradient of the one fixed batch the census used, so V2 and V5 differ
      in exactly one thing: WHICH BATCH the trainer actually saw.

READ-ONLY with respect to the checkpoints. Writes runs/dk_nextstep.json.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "runs" / "corpus_real"
OUT = ROOT / "runs" / "dk_nextstep.json"

SEED = 13
TOKENS = 178_416_000
BATCH = 8
ACCUM = 4
SEQ = 1024
CLIP = 1.0
CKPTS = (1000, 1250, 1500)
EVAL_BATCH = 1_000_000        # fineweb@3M is the census's train batch


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _lower_priority() -> str:
    try:
        os.nice(5)
        return "os.nice(5)"
    except (AttributeError, OSError):
        pass
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
        return "Win32 BELOW_NORMAL_PRIORITY_CLASS"
    except Exception as e:
        return f"could not lower the priority ({type(e).__name__}: {e})"


PRIORITY = _lower_priority()


def main() -> int:
    t0 = time.time()
    print("=" * 76)
    print("THE TRAINER'S EXACT NEXT STEP")
    print("=" * 76)
    print(f"priority {PRIORITY}")

    # ---- the probe helpers (reuse the corrected probe, do not re-implement)
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    build_net = d2.build_net
    load_blob = d2.load_blob
    lr_at = d2.lr_at
    TieAware = d2.TieAware
    shard_tokens = d2.shard_tokens
    eval_loss = d2.eval_loss

    # ---- the trainer's own data policy
    sys.path.insert(0, str(ROOT / "train"))
    from budget import plan as make_plan            # noqa: E402
    p3 = load_module("dk_pretrain_v3", ROOT / "train" / "pretrain_v3.py")
    BudgetedCorpus = p3.BudgetedCorpus

    pl = make_plan(CORPUS_DIR, TOKENS)
    corpus = BudgetedCorpus(CORPUS_DIR, pl, SEED, SEQ)
    print(f"data policy: seed {SEED}, per-source random start offsets, "
          f"contiguous walk")

    # ---- the replay: capture micro-batches, instrumented ----
    print()
    print("replaying the trainer's data order ...")
    wanted_next = {s + 1 for s in CKPTS}
    next_micro: dict[int, list] = {}
    ring: list = []
    window_1250: list = []
    micro_index = 0
    step = 0
    # The micro-batches of optimizer step N are drawn while the counter
    # still reads N-1, so the loop must run one step PAST the last
    # checkpoint to capture step 1501.
    while step <= max(CKPTS):
        before = dict(corpus.pos)
        picks: list[str] = []
        orig_pick = corpus._pick

        def pick():
            s = orig_pick()
            picks.append(s)
            return s
        corpus._pick = pick
        bx, by = corpus.next_batch(BATCH)
        corpus._pick = orig_pick
        # where each sequence came from
        cur = dict(before)
        offs = []
        for s in picks:
            offs.append((s, corpus.starts[s] + cur[s] * SEQ))
            cur[s] += 1
        micro = (offs, bx, by)
        if step + 1 in wanted_next:
            next_micro.setdefault(step + 1, []).append(micro)
        ring.append(micro)
        if len(ring) > 100:
            ring.pop(0)
        micro_index += 1
        if micro_index % ACCUM == 0:
            step += 1
            if step == 1250:
                # the last 100 micro-batches before the checkpoint was
                # saved - the trainer's embedded loss is the mean of these
                window_1250 = list(ring)
    print(f"  replayed {micro_index} micro-batches = {step} optimizer steps")
    print(f"  captured the exact next step for {sorted(next_micro)}")
    print(f"  captured {len(window_1250)} micro-batches before step 1250")
    print()

    net = build_net()
    tie = TieAware(net)
    out: dict = {"priority": PRIORITY, "seed": SEED,
                 "tokens_requested": TOKENS,
                 "starts": {n: int(corpus.starts[n]) for n in corpus.starts},
                 "checkpoints": {}}

    # ==================================================================
    # V1  REPLAY VALIDATION
    # ==================================================================
    print("=" * 76)
    print("V1  REPLAY VALIDATION - does the reconstruction reproduce the")
    print("    checkpoint's OWN embedded loss?")
    print("=" * 76)
    blob = load_blob(ROOT / "runs" / "s13_output" / "ckpts" / "step_1250.pt")
    base = tie.canonical_from_state_dict(blob["model"])
    embedded = float(blob.get("loss"))
    net.load_state_dict(tie.to_state_dict(base, None, 0.0))
    losses = []
    with torch.no_grad():
        for offs, bx, by in window_1250:
            x = torch.from_numpy(bx)
            y = torch.from_numpy(by)
            lg = net(x)
            l = nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)).item()
            losses.append(l)
    mean = float(np.mean(losses))
    gap = mean - embedded
    print(f"  reconstructed mean over the last 100 micro-batches : {mean:.4f}")
    print(f"  the checkpoint's OWN embedded loss                  : {embedded:.4f}")
    print(f"  gap                                                  : {gap:+.4f}")
    ok = abs(gap) < 0.10
    print(f"  V1 {'PASS' if ok else 'FAIL'}  (the replay reproduces the artefact)")
    out["v1_replay_validation"] = {"reconstructed_mean": mean,
                                   "embedded": embedded, "gap": gap,
                                   "passed": bool(ok),
                                   "n_micro_batches": len(losses)}
    if not ok:
        print()
        print("  V1 FAILED: the replay does not reproduce the checkpoint's own")
        print("  loss. NOTHING ELSE IN THIS SCRIPT MAY BE BELIEVED.")
        OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return 1
    del blob
    print()

    # ==================================================================
    # V2 / V3 / V4 / V5
    # ==================================================================
    eval_sets = {
        "fineweb-EVAL": shard_tokens("fineweb", "eval", 0),
        "drills-EVAL": shard_tokens("drills", "eval", 0),
    }
    fixed_train = shard_tokens("fineweb", "train", EVAL_BATCH)

    def held_out(net_obj) -> dict:
        return {k: eval_loss(net_obj, v) for k, v in eval_sets.items() if v is not None}

    def make_optimizer(blob_obj, lr):
        o = torch.optim.AdamW(net.parameters(), lr=lr, betas=d2.BETAS,
                               weight_decay=d2.WD)
        o.load_state_dict(blob_obj["opt"])
        for g in o.param_groups:
            g["lr"] = lr
        return o

    def step_with(net_obj, opt_obj, micros, lr, zero_momentum=False):
        """The trainer's own step: ACCUM micro-batches, CE/accum, clip, step."""
        if zero_momentum:
            for st in opt_obj.state.values():
                if "exp_avg" in st:
                    st["exp_avg"].zero_()
        net_obj.zero_grad(set_to_none=True)
        for _offs, bx, by in micros:
            x = torch.from_numpy(bx)
            y = torch.from_numpy(by)
            lg = net_obj(x)
            loss = nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)) / ACCUM
            loss.backward()
        for g in opt_obj.param_groups:
            g["lr"] = lr
        gnorm = float(torch.nn.utils.clip_grad_norm_(net_obj.parameters(), CLIP))
        opt_obj.step()
        return gnorm

    print("=" * 76)
    print("V2  THE EXACT NEXT STEP  vs  V5  THE CENSUS'S BATCH")
    print("=" * 76)
    for s in CKPTS:
        print()
        print(f"  checkpoint step_{s}.pt")
        blob = load_blob(ROOT / "runs" / "s13_output" / "ckpts" / f"step_{s}.pt")
        base = tie.canonical_from_state_dict(blob["model"])
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        before = held_out(net)
        lr = lr_at(s)             # the trainer sets lr_at(step) for the
                                  # step that takes theta_s to theta_{s+1}
        row = {"lr": lr, "before": before}

        # ---- V2: the trainer's EXACT next step ----
        micros = next_micro[s + 1]
        opt = make_optimizer(blob, lr)
        gnorm = step_with(net, opt, micros, lr)
        after = held_out(net)
        row["v2_exact_next_step"] = {"after": after, "grad_norm_preclip": gnorm}
        print(f"    V2 exact next step (the trainer's own 4 micro-batches):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after[k]:.4f}   "
                  f"delta {after[k] - before[k]:+.4f}")

        # ---- V3: lr = 0 control ----
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        opt = make_optimizer(blob, 0.0)
        step_with(net, opt, micros, 0.0)
        after0 = held_out(net)
        row["v3_lr0_control"] = {"after": after0}
        print(f"    V3 lr=0 control (must move exactly 0.0000):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after0[k]:.4f}   "
                  f"delta {after0[k] - before[k]:+.4f}")

        # ---- V4: momentum zeroed ----
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        opt = make_optimizer(blob, lr)
        step_with(net, opt, micros, lr, zero_momentum=True)
        after4 = held_out(net)
        row["v4_momentum_zeroed"] = {"after": after4}
        print(f"    V4 the same fresh gradient with the momentum WIPED:")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after4[k]:.4f}   "
                  f"delta {after4[k] - before[k]:+.4f}")

        # ---- V5: the census's batch ----
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        opt = make_optimizer(blob, lr)
        net.zero_grad(set_to_none=True)
        x = fixed_train[:, :-1]
        y = fixed_train[:, 1:]
        lg = net(x)
        loss = nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        loss.backward()
        for g in opt.param_groups:
            g["lr"] = lr
        gn5 = float(torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP))
        opt.step()
        after5 = held_out(net)
        row["v5_census_batch"] = {"after": after5,
                                  "grad_norm_preclip": gn5}
        print(f"    V5 the census's fixed batch (fineweb@{EVAL_BATCH:,}):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after5[k]:.4f}   "
                  f"delta {after5[k] - before[k]:+.4f}")
        print(f"    (V2 and V5 differ in exactly ONE thing: which batch the "
              f"trainer actually saw.)")

        out["checkpoints"][f"step_{s}.pt"] = row
        del blob, opt
        import gc
        gc.collect()

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {OUT.relative_to(ROOT)}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
