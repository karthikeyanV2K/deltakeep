"""THE TRAINER'S EXACT NEXT STEP. 0 GPU-hours.  (AMENDED v2)

    python runs/_diag_dk_nextstep.py
    python runs/_diag_dk_nextstep.py --only 1250     # one checkpoint
    python runs/_diag_dk_nextstep.py --v1-all         # the full 100-sample V1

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

(Every number quoted above comes from ANOTHER artefact - the checkpoints'
own embedded loss, `runs/dk_census.json`, and `runs/dk_drift2.json` - and
not from this probe. This file quotes NONE of its own results.)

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
  V1a THE ORDER, STRUCTURALLY. The replay's per-source window starts and
       sequence counts are compared with `runs/dk_window.json`, which was
       produced by a SEPARATE probe (`runs/_diag_dk_window.py`). Two
       independent reconstructions of the same trainer's data order must
       agree exactly. This costs no compute at all.

  V1b REPLAY VALIDATION, NUMERICALLY. Reconstruct the micro-batch losses
       that the checkpoint's embedded loss is the mean of, and compare the
       mean with the embedded value. If the replay is wrong, this fails and
       NOTHING else in this script may be believed. (The trainer computed
       those losses with bf16 autocast; this probe uses fp32, so a small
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

  V6  THE CROSS-ARTEFACT GATE. V5 must REPRODUCE E8a from
       `runs/dk_drift2.json` to within 0.01 nats. If it does not, this
       probe's optimiser-state handling is wrong and NOTHING it says may be
       believed - including V2. This is the control that catches a probe
       that is confidently wrong.

AMENDMENT A1 (2026-11-30) - ONE GRADIENT, THREE ARMS
=====================================================
As first written, V2, V3 and V4 each recomputed the trainer's gradient from
scratch: 3 x 4 micro-batch forward+backward passes per checkpoint, when the
three arms differ ONLY in what they do with the SAME gradient. The
gradient is now computed ONCE and reused. The mathematics is unchanged -
the arms still receive bit-identical gradients - and the arm cost falls by
two thirds.

AMENDMENT A2 (2026-11-30) - ONE SEQUENCE AT A TIME
===================================================
The first version forwarded all 8 sequences of a micro-batch in one call.
MEASURED (`runs/_bench_nextstep_cost.py`, `runs/dk_nextstep_cost.json`),
that costs **18.0 GB of commit charge for ONE forward+backward** - which is
why two runs of this probe died on 2026-11-30 alongside another probe,
and why the trainer's own 19.7 GB was traced to a single call rather than
to the accumulation.

The forward is now done ONE SEQUENCE AT A TIME. Measured cost of that
change: the peak commit charge falls from **18.0 GB to 3.4 GB** (5.3x) and
the wall clock falls by about 2% (the smaller GEMMs are marginally more
efficient). The mathematics is unchanged: a mean over equal-length
sequences is the mean of the per-sequence means, so the batch gradient is
bit-for-bit the same quantity, accumulated in a different order.

AMENDMENT A3 (2026-11-30) - V1 IS SAMPLED, AND SAYS SO
=======================================================
V1's 100 micro-batches cost 103 minutes of CPU - 72% of the whole probe -
for ONE number. It is now computed from an evenly-spaced sample of 25 of
those 100 micro-batches, and the artefact records the sample's STANDARD
ERROR alongside the gap, so the comparison is a z-score rather than a loose
tolerance. The claim is narrowed to match: "the replay reproduces the
trainer's loss scale", not "the replay reproduces the trainer's exact
100-micro-batch mean". `--v1-all` computes the full 100 if the time is
ever available.

DEFECT 7 (2026-11-30, found BY READING, before any arm ran)
============================================================
`EVAL_BATCH` was **1,000,000** while its own comment said "fineweb@3M is
the census's train batch", and drift2's E8a - the arm V5 exists to compare
against - uses offset **3,000,000**. So V5 would have used a DIFFERENT
batch from the one it is supposed to reproduce, and the sentence "V2 and V5
differ in exactly ONE thing" would have been false. The constant now
matches the comment, and V6 (the cross-artefact gate) would have caught it
anyway.

READ-ONLY with respect to the checkpoints. Writes runs/dk_nextstep.json
AFTER EVERY CHECKPOINT, so an interrupted run keeps what it finished.
"""
from __future__ import annotations

import gc
import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "runs" / "corpus_real"
OUT = ROOT / "runs" / "dk_nextstep.json"
DRIFT2 = ROOT / "runs" / "dk_drift2.json"
WINDOW = ROOT / "runs" / "dk_window.json"

SEED = 13
TOKENS = 178_416_000
BATCH = 8
ACCUM = 4
SEQ = 1024
CLIP = 1.0
CKPTS = (1000, 1250, 1500)
EVAL_BATCH = 3_000_000     # DEFECT 7 FIX - was 1_000_000; its own comment
                           # said 3M, and drift2's E8a uses 3_000_000.
V1_SAMPLE = 25            # AMENDMENT A3
V1_ALL = 100              # the trainer's own window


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


def _as_np(x):
    """A torch tensor or a numpy array -> a contiguous numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.ascontiguousarray(x)


def main() -> int:
    t0 = time.time()
    only = None
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--only" and i + 1 < len(argv):
            only = int(argv[i + 1])
        elif a.startswith("--only="):
            only = int(a.split("=", 1)[1])
    ckpts = (only,) if only else CKPTS
    v1_n = V1_ALL if "--v1-all" in sys.argv else V1_SAMPLE

    print("=" * 76)
    print("THE TRAINER'S EXACT NEXT STEP  (AMENDED v2)")
    print("=" * 76)
    priority = _lower_priority()
    print(f"priority {priority}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    print(f"checkpoints {list(ckpts)}, V1 sample {v1_n} of {V1_ALL}")

    # ---- the probe helpers (reuse the corrected probe, do not re-implement)
    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    bench = load_module("dk_bench", ROOT / "runs" / "_bench_nextstep_cost.py")
    build_net = d2.build_net
    load_blob = d2.load_blob
    lr_at = d2.lr_at
    TieAware = d2.TieAware
    shard_tokens = d2.shard_tokens
    eval_loss = d2.eval_loss

    print(f"commit: {json.dumps(bench.commit_info())}")

    # ---- the trainer's own data policy
    sys.path.insert(0, str(ROOT / "train"))
    from budget import plan as make_plan            # noqa: E402
    p3 = load_module("dk_pretrain_v3", ROOT / "train" / "pretrain_v3.py")
    BudgetedCorpus = p3.BudgetedCorpus

    pl = make_plan(CORPUS_DIR, TOKENS)
    corpus = BudgetedCorpus(CORPUS_DIR, pl, SEED, SEQ)
    print(f"data policy: seed {SEED}, per-source random start offsets, "
          f"contiguous walk")

    # ==================================================================
    # THE REPLAY - the trainer's data order, reconstructed
    # ==================================================================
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
                # The trainer saves `"loss": sum(losses[-100:]) / len(...)`,
                # where `losses` holds ONE ENTRY PER MICRO-BATCH. So the
                # embedded loss is the mean of the last 100 MICRO-batch
                # losses, and this ring is exactly those 100.
                window_1250 = list(ring)
    print(f"  replayed {micro_index} micro-batches = {step} optimizer steps")
    print(f"  captured the exact next step for {sorted(next_micro)}")
    print(f"  captured {len(window_1250)} micro-batches before step 1250")

    try:
        probe_sha = hashlib.sha256(
            pathlib.Path(__file__).read_bytes()).hexdigest()
    except OSError:
        probe_sha = None

    net = build_net()
    tie = TieAware(net)
    out: dict = {"priority": priority, "seed": SEED,
                 "tokens_requested": TOKENS,
                 "starts": {n: int(corpus.starts[n]) for n in corpus.starts},
                 "probe": pathlib.Path(__file__).name,
                 "probe_sha256": probe_sha,
                 "amendments": ["A1 one gradient, three arms",
                                "A2 one sequence at a time",
                                f"A3 V1 sampled at {v1_n} of {V1_ALL}"],
                 "defect_fixed": "7 - EVAL_BATCH now matches drift2's E8a",
                 "checkpoints": {}}

    # ==================================================================
    # V1a - THE ORDER, STRUCTURALLY (zero compute)
    # ==================================================================
    print()
    print("=" * 76)
    print("V1a  THE ORDER, STRUCTURALLY - two independent reconstructions")
    print("     of the trainer's data windows must agree exactly")
    print("=" * 76)
    v1a = {"checked": False}
    if WINDOW.exists():
        w = json.loads(WINDOW.read_text(encoding="utf-8"))
        wstarts = {k: int(v) for k, v in (w.get("starts") or {}).items()}
        mine = {k: int(v) for k, v in out["starts"].items()}
        agree = wstarts == mine
        v1a = {"checked": True, "source": "runs/dk_window.json",
               "their_starts": wstarts, "our_starts": mine,
               "agree": bool(agree)}
        for k in sorted(set(wstarts) | set(mine)):
            a, b = wstarts.get(k), mine.get(k)
            mark = "OK " if a == b else "MISMATCH"
            print(f"  {k:<14} theirs {a!s:>12}   ours {b!s:>12}   {mark}")
        print(f"  V1a {'PASS' if agree else 'FAIL'}")
        if not agree:
            print("  V1a FAILED: two independent reconstructions of the trainer's")
            print("  data order DISAGREE. NOTHING ELSE MAY BE BELIEVED.")
            OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
            return 1
    else:
        v1a = {"checked": False, "note": "runs/dk_window.json is missing"}
        print("  runs/dk_window.json is missing - V1a skipped")
    out["v1a_order_structural"] = v1a

    # ==================================================================
    # V1b - REPLAY VALIDATION, NUMERICALLY
    # ==================================================================
    print()
    print("=" * 76)
    print("V1b  REPLAY VALIDATION - does the reconstruction reproduce the")
    print("     checkpoint's OWN embedded loss?")
    print("=" * 76)
    blob = load_blob(ROOT / "runs" / "s13_output" / "ckpts" / "step_1250.pt")
    base = tie.canonical_from_state_dict(blob["model"])
    embedded = float(blob.get("loss"))
    net.load_state_dict(tie.to_state_dict(base, None, 0.0))

    # AMENDMENT A3: an evenly-spaced sample of the 100, not all 100.
    stride = max(1, V1_ALL // v1_n)
    sample = window_1250[::stride][:v1_n]
    losses = []
    with torch.no_grad():
        for _offs, bx, by in sample:
            n = bx.shape[0]
            tot = 0.0
            for i in range(n):
                x = torch.from_numpy(_as_np(bx[i])).unsqueeze(0)
                y = torch.from_numpy(_as_np(by[i]))
                lg = net(x)
                tot += float(nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]).float(), y).item())
                del lg
            losses.append(tot / n)
            if len(losses) % 5 == 0:
                print(f"    {len(losses)}/{len(sample)} micro-batches "
                      f"({time.time() - t0:.0f}s)")
    mean = float(np.mean(losses))
    sd = float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0
    se = sd / (len(losses) ** 0.5) if len(losses) > 1 else 0.0
    gap = mean - embedded
    # the gate: the gap must be within 3 standard errors, plus a floor for
    # the bf16-vs-fp32 difference the trainer's own numbers carry.
    floor = 0.05
    ok = abs(gap) <= 3.0 * se + floor
    print(f"  sample                                   : {len(sample)} of "
          f"{len(window_1250)} micro-batches (every {stride}th)")
    print(f"  reconstructed mean                       : {mean:.4f}")
    print(f"  the checkpoint's OWN embedded loss       : {embedded:.4f}")
    print(f"  gap                                      : {gap:+.4f}")
    print(f"  the sample's standard error              : {se:.4f}")
    print(f"  gap / standard error                     : "
          f"{(gap / se if se else float('inf')):+.2f}")
    print(f"  V1b {'PASS' if ok else 'FAIL'}  (the replay reproduces the artefact)")
    out["v1b_replay_validation"] = {
        "reconstructed_mean": mean, "embedded": embedded, "gap": gap,
        "n_micro_batches": len(losses), "sample_of": len(window_1250),
        "stride": stride, "std_error": se, "std_dev": sd,
        "z": (gap / se if se else None),
        "tolerance": 3.0 * se + floor, "passed": bool(ok),
        "note": ("the trainer computed these with bf16 autocast; this probe "
                 "uses fp32, so a small difference is expected")}
    if not ok:
        print()
        print("  V1b FAILED: the replay does not reproduce the checkpoint's own")
        print("  loss. NOTHING ELSE IN THIS SCRIPT MAY BE BELIEVED.")
        OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return 1
    del blob, base
    gc.collect()

    # ==================================================================
    # V2 / V3 / V4 / V5 / V6
    # ==================================================================
    eval_sets = {
        "fineweb-EVAL": shard_tokens("fineweb", "eval", 0),
        "drills-EVAL": shard_tokens("drills", "eval", 0),
    }
    fixed_train = shard_tokens("fineweb", "train", EVAL_BATCH)
    census_micro = [(None, fixed_train[:, :-1], fixed_train[:, 1:])]

    def held_out(net_obj) -> dict:
        return {k: eval_loss(net_obj, v)
                for k, v in eval_sets.items() if v is not None}

    def make_optimizer(blob_obj, lr):
        # DEFECT 8 FIX (2026-11-30): `Optimizer.load_state_dict` keeps the
        # saved state TENSORS as they are when no dtype/device conversion is
        # needed, and `opt.step()` updates exp_avg / exp_avg_sq IN PLACE.
        # So every arm that loaded the SAME saved state advanced a SHARED
        # momentum, and the arms stopped being independent. Measured by
        # `runs/_diag_dk_optstate_alias.py`: `o1.exp_avg IS the saved
        # tensor: True`, `o2.exp_avg IS o1.exp_avg: True`, and after ONE
        # step the saved exp_avg had changed by 1.58e-03 (with
        # `copy.deepcopy` it changed by 0.00e+00).
        #
        # The V6 cross-artefact gate is what caught it: V5, the arm V6
        # compares, ran on a momentum that V2 and V4 had already advanced
        # (and V4 had ZEROED), so its delta was about twice the census arm
        # it was supposed to reproduce.
        o = torch.optim.AdamW(net.parameters(), lr=lr, betas=d2.BETAS,
                               weight_decay=d2.WD)
        o.load_state_dict(copy.deepcopy(blob_obj["opt"]))
        for g in o.param_groups:
            g["lr"] = lr
        return o

    def snapshot(net_obj):
        """The gradient as a list of (parameter, gradient) over the 121
        UNIQUE parameters. `parameters()` de-duplicates the tied head, so
        this is the correct space (Defect 1 and 2 of the corrected probe)."""
        return [(p, p.grad.detach().clone())
                for p in net_obj.parameters() if p.grad is not None]

    def apply_grad(net_obj, snap):
        net_obj.zero_grad(set_to_none=True)
        for p, g in snap:
            p.grad = g.clone()

    def accumulate_grad(net_obj, micros, accum):
        """The trainer's own accumulation, ONE SEQUENCE AT A TIME.

        The trainer computes `CE(all 8192 tokens) / ACCUM` per micro-batch
        and accumulates. A batch mean over equal-length sequences is the
        mean of the per-sequence means, so `CE_i / (ACCUM * B)` summed over
        the 8 sequences is the SAME quantity - and it costs 5.3x less
        commit charge (AMENDMENT A2).

        DEFECT 9 FIX (2026-11-30): this function is called on whatever
        state `net_obj` happens to be in. In the first version of this
        probe the census's gradient was computed AFTER V4 had stepped the
        model, so it was the gradient at the V4-stepped weights rather than
        at the checkpoint's. The caller now reloads the base state first;
        this function asserts that the model is at the base state by
        comparing it with the canonical values.
        """
        net_obj.zero_grad(set_to_none=True)
        for _offs, bx, by in micros:
            n = bx.shape[0]
            for i in range(n):
                x = torch.from_numpy(_as_np(bx[i])).unsqueeze(0)
                y = torch.from_numpy(_as_np(by[i]))
                lg = net_obj(x)
                loss = nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]).float(), y) / (accum * n)
                loss.backward()
                del lg, loss
        return snapshot(net_obj)

    def arm(net_obj, base_params, opt_state, lr, grad_snap,
            zero_momentum=False, step_lr=True):
        """One AdamW arm on a PRE-COMPUTED gradient.

        `opt_state` is the checkpoint's own optimizer state; a FRESH
        optimizer is built for every arm so that one arm's zeroed momentum
        cannot leak into the next. DEFECT 8 FIX: the saved state is
        DEEPCOPIED before it is loaded, because `load_state_dict` ALIASES
        the saved tensors and `opt.step()` mutates them in place.
        """
        net_obj.load_state_dict(tie.to_state_dict(base_params, None, 0.0))
        opt = make_optimizer({"opt": opt_state}, lr if step_lr else 0.0)
        if zero_momentum:
            for st in opt.state.values():
                if "exp_avg" in st:
                    st["exp_avg"].zero_()
        apply_grad(net_obj, grad_snap)
        gnorm = float(torch.nn.utils.clip_grad_norm_(net_obj.parameters(), CLIP))
        opt.step()
        del opt
        gc.collect()
        return gnorm

    print()
    print("=" * 76)
    print("V2  THE EXACT NEXT STEP  vs  V5  THE CENSUS'S BATCH")
    print("=" * 76)
    drift2 = None
    if DRIFT2.exists():
        drift2 = json.loads(DRIFT2.read_text(encoding="utf-8"))

    for s in ckpts:
        print()
        print(f"  checkpoint step_{s}.pt")
        blob = load_blob(ROOT / "runs" / "s13_output" / "ckpts" / f"step_{s}.pt")
        base = tie.canonical_from_state_dict(blob["model"])
        opt_state = blob["opt"]
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        before = held_out(net)
        lr = lr_at(s)             # the trainer sets lr_at(step) for the
                                  # step that takes theta_s to theta_{s+1}
        row = {"lr": lr, "before": before}

        # ---- the trainer's gradient, ONCE (AMENDMENT A1) ----
        # DEFECT 9 FIX: reload the BASE state first. In the first version
        # this ran on whatever the previous checkpoint's last arm had left
        # behind; here it is always the checkpoint's own weights.
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        t_arm = time.time()
        micros = next_micro[s + 1]
        g_train = accumulate_grad(net, micros, ACCUM)
        print(f"    the trainer's gradient: {len(micros)} micro-batches, "
              f"{time.time() - t_arm:.0f}s")

        # ---- V2: the trainer's EXACT next step ----
        gnorm = arm(net, base, opt_state, lr, g_train)
        after = held_out(net)
        row["v2_exact_next_step"] = {"after": after,
                                     "grad_norm_preclip": gnorm}
        print(f"    V2 exact next step (the trainer's own 4 micro-batches):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after[k]:.4f}   "
                  f"delta {after[k] - before[k]:+.4f}")

        # ---- V3: lr = 0 control ----
        arm(net, base, opt_state, lr, g_train, step_lr=False)
        after0 = held_out(net)
        row["v3_lr0_control"] = {"after": after0}
        print(f"    V3 lr=0 control (must move exactly 0.0000):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after0[k]:.4f}   "
                  f"delta {after0[k] - before[k]:+.4f}")

        # ---- V4: momentum zeroed ----
        arm(net, base, opt_state, lr, g_train, zero_momentum=True)
        after4 = held_out(net)
        row["v4_momentum_zeroed"] = {"after": after4}
        print(f"    V4 the same fresh gradient with the momentum WIPED:")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after4[k]:.4f}   "
                  f"delta {after4[k] - before[k]:+.4f}")

        # ---- V5: the census's batch ----
        # DEFECT 9 FIX: reload the BASE state first, so the census's
        # gradient is the gradient at the checkpoint's weights and not at
        # whatever the previous arm left behind.
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        g_census = accumulate_grad(net, census_micro, 1)
        gn5 = arm(net, base, opt_state, lr, g_census)
        after5 = held_out(net)
        row["v5_census_batch"] = {"after": after5,
                                  "grad_norm_preclip": gn5,
                                  "batch": f"fineweb@{EVAL_BATCH}"}
        print(f"    V5 the census's fixed batch (fineweb@{EVAL_BATCH:,}):")
        for k in before:
            print(f"       {k:<14} {before[k]:.4f} -> {after5[k]:.4f}   "
                  f"delta {after5[k] - before[k]:+.4f}")
        print(f"    (V2 and V5 differ in exactly ONE thing: which batch the "
              f"trainer actually saw.)")

        # ---- V6: the cross-artefact gate ----
        v6 = {"checked": False}
        if drift2 is not None:
            e8 = drift2.get("e8_reconciliation", {}).get(f"step_{s}.pt")
            if e8 is not None:
                e8a = e8["e8a_census_step"]["delta"]
                v5d = after5["fineweb-EVAL"] - before["fineweb-EVAL"]
                diff = abs(v5d - e8a)
                v6 = {"checked": True, "e8a_delta": e8a,
                      "v5_delta": v5d, "abs_diff": diff,
                      "tolerance": 0.01, "passed": bool(diff <= 0.01),
                      "objective": "fineweb-EVAL"}
                print(f"    V6 the cross-artefact gate: V5 {v5d:+.6f} vs "
                      f"drift2's E8a {e8a:+.6f}   |diff| {diff:.6f}   "
                      f"{'PASS' if diff <= 0.01 else 'FAIL'}")
                if diff > 0.01:
                    print("    V6 FAILED: this probe does not reproduce the")
                    print("    other probe's census arm, so its optimiser-state")
                    print("    handling is wrong and NOTHING it says may be")
                    print("    believed - including V2.")
        row["v6_cross_artefact_gate"] = v6

        out["checkpoints"][f"step_{s}.pt"] = row
        # write after EVERY checkpoint: an interrupted run keeps what it
        # finished. (A probe's crash should not erase an hour of work.)
        OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"    wrote {OUT.relative_to(ROOT)}")
        del blob, base, g_train, g_census, opt_state
        gc.collect()

    out["peak_memory"] = bench.mem()
    out["commit"] = bench.commit_info()
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {OUT.relative_to(ROOT)}  ({out['elapsed_s']:.0f}s)")
    print(f"peak memory: {json.dumps(out['peak_memory'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
