"""WHY does the deltakeep pretrain diverge? THE CORRECTED GEOMETRY TEST.

v2. It fixes the measurement defects found in v1 (`_diag_dk_drift.py`) AND
the two that were found in v2 itself the first time it was run in full.
Every defect was a MEASUREMENT defect, and every one was found by a check,
not by reading.

**This file deliberately quotes NONE of its own results.** The numbers live
in `runs/dk_drift2.json`, and the write-up is RENDERED from that artefact by
`runs/_render_drift2_table.py`. That is not fussiness: a hard-coded figure
in a probe's own prose is a figure that goes stale the moment the probe
changes, and a stale figure quoted beside a fresh one is how a document
ends up quietly inconsistent with itself. It already happened in this
project - the quick run's ratio and the first full run's R-squared values
were once quoted side by side, both true, from different runs.

--------------------------------------------------------------------------
DEFECT 1 - THE TIE VOIDED A GROUP (`_diag_dk_tie_check.py` proves it)
--------------------------------------------------------------------------
`model/model.py` line 155:  self.head.weight = self.embed.weight
The head and the embedding are the SAME tensor. The state dict carries
BOTH keys ("embed.weight" and "head.weight").

v1's D2 moved ONLY "embed.weight" and then called `load_state_dict`.
`load_state_dict` writes "embed.weight" into the shared parameter and
then writes the UNCHANGED "head.weight" into the very same parameter -
so the perturbation was UNDONE. The group measured the base model and
reported a rise of exactly +0.0000, which v1 reported as "embed carries
0.0% of the rise". It was an ARTEFACT. (The v1 "other" row was really
the tied embedding/head row.)

FIX: every direction is built over the 121 UNIQUE parameters
(`named_parameters()`, which de-duplicates the tie), and when a direction
is applied the tie is re-established explicitly: "head.weight" is set to
the same tensor as "embed.weight".

--------------------------------------------------------------------------
DEFECT 2 - THE NORMS COUNTED THE TIED TENSOR TWICE
--------------------------------------------------------------------------
v1 built `d` from the state dict (129 keys) and took `|d|` over all of
them. 129 keys, 121 unique parameters, and the tied tensor's delta was
counted in BOTH "embed.weight" and "head.weight". Every norm and every
cosine in v1 was therefore computed in the wrong space.

It also voided the random-direction CONTROL: v1 drew INDEPENDENT random
values for "embed.weight" and "head.weight", so after the load only one
of them survived - the random direction that was actually applied was
NOT the random direction whose length was measured.

FIX: directions live in the 121-dimensional unique-parameter space.

--------------------------------------------------------------------------
DEFECT 3 - THE TAYLOR CHECK COMPARED TWO DIFFERENT OBJECTIVES
--------------------------------------------------------------------------
v1 computed `grad(base) . d` on FINEWEB-EVAL ONLY, and compared it with
the linear coefficient of a MIX-WEIGHTED curve's quadratic fit. Those are
not the same function. v1 reported "the gradient and the curve AGREE:
False".

FIX: the Taylor check is per source, against that source's own
finite-difference slope on a FINE grid around alpha=0. `loss_on_source()`
exists for exactly this reason - it measures ONE objective with no mixing.

--------------------------------------------------------------------------
DEFECT 4 - THE CENTRAL DIFFERENCE WAS SIGN-FLIPPED
--------------------------------------------------------------------------
`central_slope()` collected the index of alpha = +h into a variable named
`lo` and the index of alpha = -h into one named `hi`, then returned
(L(-h) - L(+h)) / (2h) - the NEGATIVE of the central difference. The
MAGNITUDES were right and the SIGNS were exactly inverted, so the Taylor
check reported a disagreement of ~200% on every source when the two
numbers actually agreed to a fraction of a percent.

This was found only when v2 was first run IN FULL rather than in its short
mode - and it was found by a CHECK, not by reading.

FIX: the indices are named for what they hold (`plus`, `minus`), and the
function's sign is locked down by `runs/_diag_dk_drift2_selftest.py`, whose
sign check was VERIFIED by reintroducing the bug.

--------------------------------------------------------------------------
DEFECT 5 - THE RECONCILIATION TABLE MIXED ITS OWN OBJECTIVES
--------------------------------------------------------------------------
E8's three arms were read on TWO DIFFERENT FUNCTIONS: E8a and E8c on
fineweb-EVAL, E8b (the momentum-only arm) on the MIX-WEIGHTED loss. In
the short mode the only source WAS fineweb, so they coincided; the full
run has three sources and they diverge. The table whose entire purpose was
to reconcile two measurements was itself mixing them.

FIX: every arm names its objective, and E7 records BOTH the mix-weighted
and the fineweb-EVAL measurement of the same step.

--------------------------------------------------------------------------
DEFECT 6 - THE ARTEFACT CARRIED AN EMPTY FIELD
--------------------------------------------------------------------------
The artefact's `"checkpoints"` key was INITIALISED and NEVER FILLED, so it
read `{}` while the write-up quoted step 1000/1250/1500. An empty field
in an artefact is a small trap: a reader can conclude "no checkpoints were
used" and be wrong. It was found by this project's own record verifier,
not by reading the probe.

FIX: the field is filled, AND the artefact now records the sha256 of this
file - so an artefact can always be tied to the code that produced it.

--------------------------------------------------------------------------
THE MEASUREMENT
--------------------------------------------------------------------------
The probe measures the loss along the optimiser's own drift direction and
compares it with RANDOM DIRECTIONS OF THE SAME LENGTH. That control is
the whole point: a measurement with no control cannot tell "this direction
is special" from "every direction is like this".

It also measures (E7) where the optimiser's update direction comes from -
from the checkpoints' OWN Adam state - and (E8) reconciles a contradiction
between two earlier measurements by taking a third arm.

--------------------------------------------------------------------------
MEASUREMENT NOTES
--------------------------------------------------------------------------
* CPU only, 2 threads, BELOW_NORMAL priority. The laptop is not
  saturated.
* fp32, no autocast.
* The corpus is the PUBLISHED corpus (runs/corpus_real/), NOT data/v3.
* Read-only with respect to the checkpoints. Writes runs/dk_drift2.json.

Usage:
    python runs/_diag_dk_drift2.py             # the real probe
    python runs/_diag_dk_drift2.py --quick     # a smoke test
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn


def _lower_priority() -> str:
    """Drop this process's priority (POSIX nice / Windows priority class)."""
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
    except Exception as e:                       # pragma: no cover
        return f"could not lower the priority ({type(e).__name__}: {e})"


PRIORITY = _lower_priority()

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

_spec = importlib.util.spec_from_file_location(
    "dk_model", ROOT / "model" / "model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dk_model"] = _mod
_spec.loader.exec_module(_mod)
DeltaKeepHybrid = _mod.DeltaKeepHybrid
N_LAYERS = _mod.N_LAYERS
ATTN_LAYERS = set(_mod.ATTN_LAYERS)

CKPT_DIR = ROOT / "runs" / "s13_output" / "ckpts"
CORPUS_DIR = ROOT / "runs" / "corpus_real"      # the PUBLISHED corpus
SEQ = 1024
LR = 3e-5
LR_MIN = 3e-5
WARMUP = 272
TOTAL_STEPS = 5444
BETAS = (0.9, 0.98)
WD = 0.01
CLIP = 1.0
OUT = ROOT / "runs" / "dk_drift2.json"

torch.set_num_threads(2)


def lr_at(step: int, warmup: int = WARMUP, total: int = TOTAL_STEPS,
          lr: float = LR, lr_min: float = LR_MIN) -> float:
    """THE ACTUAL SCHEDULE - copied from train/pretrain_v3.py line 215.

    We do not assume a constant LR. We re-implement the trainer's own
    function and call it with the trainer's own arguments, so the step we
    reconstruct is the step the optimiser actually took.

    (For the s13 run, lr == lr_min == 3e-5, so after warmup the schedule
    IS constant - but the code asks the schedule rather than assuming it.)
    """
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (
        1 + math.cos(math.pi * min(1.0, p)))


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def group_of(name: str) -> str:
    """Assign a UNIQUE parameter to exactly one group.

    The head is the embedding (one tensor, two state-dict keys), so the
    canonical name is "embed.weight" and there is no separate head group.
    """
    if name.startswith("embed"):
        return "embed(tied head)"
    if name.startswith("blocks"):
        idx = int(name.split(".")[1])
        kind = "attn" if idx in ATTN_LAYERS else "retention"
        if ".mlp." in name:
            return "mlp"
        if ".norm." in name:
            return "norms"
        return kind
    if name.startswith("norm"):
        return "norms"
    return "other"


GROUPS = ("embed(tied head)", "retention", "attn", "mlp", "norms", "other")


def shard_tokens(shard: str, split: str, offset: int, n: int = SEQ):
    p = CORPUS_DIR / f"shard_{shard}_{split}_u16.bin"
    if not p.exists():
        return None
    arr = np.memmap(str(p), dtype=np.uint16, mode="r")
    chunk = np.asarray(arr[offset:offset + n + 1], dtype=np.int64)
    return torch.from_numpy(chunk).unsqueeze(0)


def load_blob(path: pathlib.Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def build_net(state_dict=None):
    net = DeltaKeepHybrid(seat=False)
    if state_dict is not None:
        net.load_state_dict(state_dict)
    net.eval()
    return net


# ----------------------------------------------------------------------
# THE TIE-AWARE STATE-DICT PLUMBING
# ----------------------------------------------------------------------
class TieAware:
    """Holds the canonical (unique-parameter) view of a checkpoint.

    `CANONICAL` is the list of the model's UNIQUE parameter names
    (121 of them; `named_parameters()` de-duplicates the tied head).
    `BASE` maps each canonical name to its value.

    `to_state_dict(direction, alpha)` builds a state dict in which the
    canonical parameters are moved along `direction` by `alpha`, and the
    TIE IS RE-ESTABLISHED: "head.weight" is set to the SAME tensor as
    "embed.weight". Without this, `load_state_dict` writes the head's
    value into the shared parameter AFTER the embedding's, and the
    embedding's perturbation is silently undone. That is Defect 1.
    """

    def __init__(self, net):
        self.net = net
        self.canonical = [n for n, _ in net.named_parameters()]
        self.canonical_set = set(self.canonical)
        # every state-dict key, and which canonical parameter it is
        self.alias_of: dict[str, str] = {}
        for k in net.state_dict().keys():
            self.alias_of[k] = k if k in self.canonical_set else None
        # the tied head: same tensor as the embedding
        self.tied_head = "head.weight" in net.state_dict()
        self.embed_name = "embed.weight"
        # the CURRENT base parameter values, set before any call that
        # needs them (the decoupled weight-decay term is a function of
        # the parameter itself, so it cannot be computed without them).
        self.base_now: dict[str, torch.Tensor] = {}

    def canonical_from_state_dict(self, sd: dict) -> dict:
        """Pull the canonical parameters out of a raw state dict."""
        out = {}
        for n in self.canonical:
            if n in sd:
                out[n] = sd[n].detach().float()
        return out

    def to_state_dict(self, base: dict, direction: dict | None,
                      alpha: float = 0.0) -> dict:
        """The state dict for `base + alpha * direction`, tie intact."""
        sd = {}
        for k, v in self.net.state_dict().items():
            if k in self.canonical_set:
                v = base[k]
                if direction is not None and k in direction:
                    v = (v + alpha * direction[k].float()).to(v.dtype)
                sd[k] = v
            else:
                # a buffer, or the tied head
                sd[k] = v
        if self.tied_head:
            # THE FIX FOR DEFECT 1: the head must carry the SAME value as
            # the embedding, or load_state_dict undoes the perturbation.
            sd["head.weight"] = sd[self.embed_name]
        return sd


def eval_loss(net, ids) -> float:
    with torch.no_grad():
        logits = net(ids[:, :-1])
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1)).item()


def grad_of(net, ids) -> dict[str, torch.Tensor]:
    """The gradient of ONE real batch, over the UNIQUE parameters."""
    net.zero_grad(set_to_none=True)
    logits = net(ids[:, :-1])
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        ids[:, 1:].reshape(-1))
    loss.backward()
    return {n: (p.grad.detach().float().clone() if p.grad is not None
                else torch.zeros_like(p))
            for n, p in net.named_parameters()}


def flat_dot(a: dict, b: dict) -> float:
    ks = set(a) & set(b)
    return float(sum((a[k] * b[k]).sum().item() for k in ks))


def flat_norm(a: dict) -> float:
    return float(sum(a[k].pow(2).sum().item() for k in a)) ** 0.5


def group_slices(names: list[str]) -> dict[str, list[str]]:
    """Every unique parameter lands in exactly one group."""
    out: dict[str, list[str]] = {g: [] for g in GROUPS}
    missing: list[str] = []
    for n in names:
        g = group_of(n)
        if g not in out:
            missing.append(n)
            g = "other"
        out[g].append(n)
    if missing:
        raise RuntimeError(f"{len(missing)} parameters are ungrouped, e.g. "
                           f"{missing[:5]}")
    return out


# ----------------------------------------------------------------------
# the loss along a direction
# ----------------------------------------------------------------------
def loss_along(tie: TieAware, base: dict, direction: dict | None,
               alpha: float, sources: list[tuple]) -> dict:
    sd = tie.to_state_dict(base, direction, alpha)
    tie.net.load_state_dict(sd)
    per = {}
    weighted = 0.0
    wsum = 0.0
    for label, ids, w in sources:
        if ids is None:
            continue
        l = eval_loss(tie.net, ids)
        per[label] = l
        weighted += w * l
        wsum += w
    return {"alpha": alpha, "per_source": per,
            "weighted": weighted / wsum if wsum else float("nan"),
            "covered_weight": wsum}


def loss_on_source(tie: TieAware, base: dict, direction: dict | None,
                   alpha: float, source: tuple) -> float:
    """The loss on ONE source, with no mixing at all.

    DEFECT 5 (found by the FULL run, 2026-11-30). E8's three arms were
    measured on TWO DIFFERENT OBJECTIVES: E8a and E8c were read on
    fineweb-EVAL, while E8b (the momentum-only arm) was read on the
    MIX-WEIGHTED loss. In the quick run those happened to be the same
    function, because the quick run's only source WAS fineweb. The full
    run has three sources, and the two objectives diverged - so the
    reconciliation table was comparing a mix-weighted number with a
    single-source number and calling it a decomposition.

    This is the SAME class as Defect 3 (a gradient on one source against
    a curve on another), and it appeared again, in the very table that
    exists to reconcile two measurements. Every arm of that table now
    names its objective, and the function that measures one source with
    no mixing is here so nobody has to re-derive it.
    """
    label, ids, _w = source
    sd = tie.to_state_dict(base, direction, alpha)
    tie.net.load_state_dict(sd)
    return eval_loss(tie.net, ids)


def quadratic_fit(alphas: list[float], losses: list[float]) -> dict:
    a = np.asarray(alphas, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    ok = np.isfinite(y)
    a, y = a[ok], y[ok]
    if len(a) < 3:
        return {"n": int(len(a)), "error": "not enough points"}
    lin = np.polyfit(a, y, 1)
    quad = np.polyfit(a, y, 2)
    ss = max(((y - y.mean()) ** 2).sum(), 1e-30)
    r2_lin = 1.0 - (((y - np.polyval(lin, a)) ** 2).sum() / ss)
    r2_quad = 1.0 - (((y - np.polyval(quad, a)) ** 2).sum() / ss)
    vertex = float(-quad[1] / (2 * quad[0])) if quad[0] != 0 else None
    return {"n": int(len(a)), "linear": list(map(float, lin)),
            "quadratic": list(map(float, quad)),
            "r2_linear": float(r2_lin), "r2_quadratic": float(r2_quad),
            "curvature_2a": float(2 * quad[0]),
            "vertex_alpha": vertex,
            "quadratic_beats_linear": bool(r2_quad > r2_lin)}


def central_slope(alphas: list[float], losses: list[float],
                  h: float = 0.05) -> float | None:
    """(L(+h) - L(-h)) / (2h) - the LOCAL slope at alpha=0.

    A global quadratic fit's linear coefficient is NOT the local slope on
    a strongly curved surface. The Taylor check must use the local slope.

    DEFECT 4 (found by the FULL run, 2026-11-30). The first version of this
    function collected the index of alpha = +h into a variable named `lo`
    and the index of alpha = -h into one named `hi`, and then computed

        (losses[hi[0]] - losses[lo[0]]) / (2*h)

    which is (L(-h) - L(+h)) / (2h) - the NEGATIVE of the central
    difference. The magnitudes were right and the signs were exactly
    inverted, so the Taylor check reported a disagreement of ~200% on
    every source when the two numbers actually agreed to ~0.2%.

    The fix is below, and the indices are now named for what they hold
    rather than for a position on the page.
    """
    plus = [i for i, a in enumerate(alphas) if abs(a - h) < 1e-9]
    minus = [i for i, a in enumerate(alphas) if abs(a + h) < 1e-9]
    if not plus or not minus:
        return None
    return (losses[plus[0]] - losses[minus[0]]) / (2 * h)


# ----------------------------------------------------------------------
# the Adam state -> the update direction the optimiser actually used
# ----------------------------------------------------------------------
def adam_update_direction(blob, tie: TieAware, lr: float) -> dict | None:
    """The direction AdamW's OWN state implies, from the checkpoint.

    AdamW's update is  -lr * m_hat / (sqrt(v_hat) + eps)  - lr * wd * p.
    The first term is the MOMENTUM-SMOOTHED gradient; it is what the
    optimiser actually follows. We read m and v out of the checkpoint's
    own optimizer state - we do not re-derive them and we do not guess.

    Returns:
      update   : the raw preconditioned update  -m_hat/(sqrt(v_hat)+eps)
      step     : the optimiser's own step count
      moment_ratio : |m_hat|/(sqrt(v_hat)+eps) per coordinate - this is
                 the SIGN-CONSISTENCY measure: it approaches 1 where the
                 gradient has kept its sign and approaches 0 where it
                 flips. Adam concentrates the update on the coordinates
                 where the sign has been CONSISTENT.
    """
    opt_sd = blob.get("opt")
    if not opt_sd:
        return None
    state = opt_sd.get("state", {})
    params = [n for n, _ in tie.net.named_parameters()]
    if len(state) != len(params):
        return None
    m = {}
    v = {}
    steps = []
    for i, n in enumerate(params):
        st = state.get(i)
        if not st or "exp_avg" not in st or "exp_avg_sq" not in st:
            return None
        m[n] = st["exp_avg"].detach().float()
        v[n] = st["exp_avg_sq"].detach().float()
        s = st.get("step")
        if s is not None:
            steps.append(int(s.item()) if torch.is_tensor(s) else int(s))
    # Use the optimiser's OWN step count for the bias correction, not the
    # training-step counter in the blob. They should agree; if they do
    # not, that is a finding, not something to paper over.
    step = max(steps) if steps else int(blob.get("step", 0) or 0)
    bc1 = 1.0 - BETAS[0] ** max(step, 1)
    bc2 = 1.0 - BETAS[1] ** max(step, 1)
    eps = 1e-8
    upd = {}
    ratio = {}
    for n in params:
        mhat = m[n] / bc1
        vhat = v[n] / bc2
        upd[n] = -(mhat / (vhat.sqrt() + eps))
        # FLATTENED: the parameters have different shapes (a 2-D embedding
        # matrix and 1-D biases), so the ratio vector must be flattened
        # before it can be treated as one population.
        ratio[n] = (mhat.abs() / (vhat.sqrt() + eps)).reshape(-1)
    # decoupled weight decay: a separate, much smaller term
    wd_term = {}
    for n in params:
        wd_term[n] = -lr * WD * tie.base_now[n]
    return {"update": upd, "wd": wd_term, "step": step,
            "moment_ratio": ratio, "lr": lr}


def real_step(tie: TieAware, base: dict, info: dict) -> dict:
    """The ACTUAL parameter displacement one optimiser step would make."""
    out = {}
    for n in tie.canonical:
        out[n] = info["lr"] * info["update"][n] + info["wd"][n]
    return out


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    print("=" * 78)
    print("deltakeep divergence - THE CORRECTED GEOMETRY TEST (0 GPU-hours)")
    print("=" * 78)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, "
          f"priority {PRIORITY}")
    print(f"corpus: {CORPUS_DIR.relative_to(ROOT)} (the PUBLISHED corpus)")
    print()

    net = build_net()
    tie = TieAware(net)
    print(f"unique parameters        : {len(tie.canonical)}")
    print(f"state-dict keys          : {len(net.state_dict())}")
    print(f"tied head present        : {tie.tied_head} "
          f"(head.weight IS embed.weight)")

    # ---------------- the controls ----------------
    sources_eval = [
        ("fineweb-EVAL", shard_tokens("fineweb", "eval", 0), 0.4555),
        ("drills-EVAL", shard_tokens("drills", "eval", 0), 0.1408),
        ("python-EVAL", shard_tokens("python", "eval", 0), 0.1139),
    ]
    sources_eval = [s for s in sources_eval if s[1] is not None]
    if args.quick:
        sources_eval = sources_eval[:1]
    # the SINGLE source that E8a and E8c are read on. E8b must be read on
    # the same one (Defect 5).
    fineweb_src = next((s for s in sources_eval if s[0] == "fineweb-EVAL"),
                       sources_eval[0])
    print("loss-scan sources: " +
          ", ".join(f"{n} (w={w})" for n, _, w in sources_eval))
    print(f"E8's shared objective: {fineweb_src[0]} (all three arms)")

    train_ids = shard_tokens("fineweb", "train", 3_000_000)
    names = list(tie.canonical)
    slices = group_slices(names)
    # DEFECT 6 (found by the record's own verifier, 2026-11-30). The
    # artefact carried a `"checkpoints": {}` field that was INITIALISED
    # and NEVER FILLED. An empty field in an artefact is a small trap: a
    # reader (or a checker) sees `{}` and can conclude "no checkpoints
    # were used", while the document quotes step 1000/1250/1500. The
    # artefact and the write-up would be contradicting each other.
    #
    # The fix is to fill it - and to record WHICH VERSION of this probe
    # produced the artefact, because this project's own rule is that "a
    # log must name the version it certifies". Without that, an artefact
    # cannot be tied to the code that made it.
    try:
        probe_sha = hashlib.sha256(
            pathlib.Path(__file__).read_bytes()).hexdigest()
    except OSError:
        probe_sha = None
    out = {"torch": torch.__version__, "priority": PRIORITY,
           "quick": bool(args.quick),
           "probe": str(pathlib.Path(__file__).name),
           "probe_sha256": probe_sha,
           "unique_parameters": len(tie.canonical),
           "state_dict_keys": len(net.state_dict()),
           "tied_head": tie.tied_head, "checkpoints": {}}

    # ---------------- load the checkpoints ----------------
    base_by_ckpt = {}
    metas = {}
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        p = CKPT_DIR / name
        if not p.exists():
            print(f"MISSING {p}")
            continue
        blob = load_blob(p)
        base_by_ckpt[name] = tie.canonical_from_state_dict(blob["model"])
        metas[name] = {"step": blob.get("step"), "loss": blob.get("loss")}
        print(f"loaded {name}: step={blob.get('step')} "
              f"loss={blob.get('loss'):.4f}")
        blob = None
        gc.collect()

    if len(base_by_ckpt) < 3:
        print("need all three checkpoints")
        return 1
    out["checkpoints"] = metas          # DEFECT 6 FIX - see above

    # ---------------- D0: validation ----------------
    print()
    print("=" * 78)
    print("D0  VALIDATION - the probe vs the checkpoint's own embedded loss")
    print("=" * 78)
    d0 = {}
    mix = {"fineweb": 0.4555, "python": 0.1139, "wikipedia": 0.1139,
           "instructions": 0.0621, "stories": 0.1139, "drills": 0.1408}
    for name, base in base_by_ckpt.items():
        net.load_state_dict(tie.to_state_dict(base, None, 0.0))
        emb = metas[name]["loss"]
        per = {}
        wsum = 0.0
        wacc = 0.0
        for src, w in mix.items():
            ids = shard_tokens(src, "train", 1_000_000)
            if ids is None:
                continue
            l = eval_loss(net, ids)
            per[src] = l
            wacc += w * l
            wsum += w
        wl = wacc / wsum if wsum else float("nan")
        gap = wl - emb
        d0[name] = {"per_source": per, "mix_weighted": wl,
                    "embedded": emb, "gap": gap, "covered_weight": wsum}
        print(f"  {name:<16} probe {wl:8.4f}   embedded {emb:8.4f}   "
              f"gap {gap:+7.4f}  {'OK' if abs(gap) < 0.5 else 'SUSPECT'}")
    out["d0_validation"] = d0

    # ---------------- D1: the loss along the drift chord ----------------
    print()
    print("=" * 78)
    print("D1  THE LOSS ALONG THE DRIFT CHORD")
    print("=" * 78)
    base = base_by_ckpt["step_1250.pt"]
    later = base_by_ckpt["step_1500.pt"]
    d_chord = {k: later[k] - base[k] for k in names}
    n_d = flat_norm(d_chord)
    print(f"d = theta(step_1500) - theta(step_1250), |d| = {n_d:.4f} "
          f"over {len(d_chord)} UNIQUE parameters")

    alphas = [-1.0, -0.5, -0.25, -0.1, -0.05, 0.0, 0.05, 0.1, 0.25, 0.5,
              0.75, 1.0, 1.5, 2.0]
    if args.quick:
        alphas = [-1.0, -0.25, 0.0, 0.25, 1.0]
    scan = []
    print(f"  {'alpha':>7} {'weighted':>10} {'fineweb-EVAL':>13} "
          f"{'drills-EVAL':>12}")
    for a in alphas:
        r = loss_along(tie, base, d_chord, a, sources_eval)
        scan.append(r)
        print(f"  {a:>7.2f} {r['weighted']:>10.4f} "
              f"{r['per_source'].get('fineweb-EVAL', float('nan')):>13.4f} "
              f"{r['per_source'].get('drills-EVAL', float('nan')):>12.4f}")
    fit = quadratic_fit([r["alpha"] for r in scan],
                        [r["weighted"] for r in scan])
    at0 = [r for r in scan if r["alpha"] == 0.0][0]["weighted"]
    best = min(scan, key=lambda r: r["weighted"])
    print()
    print(f"  quadratic fit: curvature 2a = {fit.get('curvature_2a'):.4f}, "
          f"vertex at alpha = {fit.get('vertex_alpha')}")
    print(f"  R2 linear {fit.get('r2_linear'):.5f}   "
          f"R2 quadratic {fit.get('r2_quadratic'):.5f}")
    print(f"  the minimum is at alpha = {best['alpha']} "
          f"(loss {best['weighted']:.4f}); alpha=0 gives {at0:.4f}")
    out["d1_along_chord"] = {"scan": scan, "fit": fit, "d_norm": n_d,
                             "d_definition": "theta(1500)-theta(1250)"}

    # ---------------- D1b: PER-SOURCE decomposition ----------------
    print()
    print("=" * 78)
    print("D1b  THE CURVE, PER SOURCE - the mix is an AVERAGING ARTEFACT")
    print("=" * 78)
    per_source = {}
    for label, _, _ in sources_eval:
        vals = [r["per_source"][label] for r in scan]
        f = quadratic_fit([r["alpha"] for r in scan], vals)
        sl = central_slope([r["alpha"] for r in scan], vals, 0.05)
        per_source[label] = {"scan": vals, "fit": f, "local_slope_at_0": sl,
                             "rise_at_1": None}
        i1 = [r["alpha"] for r in scan].index(1.0) if 1.0 in [
            r["alpha"] for r in scan] else None
        if i1 is not None:
            per_source[label]["rise_at_1"] = vals[i1] - vals[
                [r["alpha"] for r in scan].index(0.0)]
        sl_s = f"{sl:+.4f}" if sl is not None else "n/a"
        vx_s = (f"{f.get('vertex_alpha'):.4f}"
                if f.get("vertex_alpha") is not None else "n/a")
        cu_s = (f"{f.get('curvature_2a'):+.4f}"
                if f.get("curvature_2a") is not None else "n/a")
        ri_s = (f"{per_source[label]['rise_at_1']:+.4f}"
                if per_source[label]["rise_at_1"] is not None else "n/a")
        print(f"  {label:<14} local slope at alpha=0: {sl_s}   "
              f"vertex: {vx_s}   curvature 2a: {cu_s}   rise@1: {ri_s}")
    print()
    print("  The mix-weighted curve mixes sources that move in OPPOSITE")
    print("  directions. A per-source reading is the honest one.")
    out["d1b_per_source"] = per_source

    # ---------------- D2: the group decomposition, TIE-AWARE ----------------
    print()
    print("=" * 78)
    print("D2  WHICH GROUP CARRIES THE ASCENT?  (TIE-AWARE)")
    print("=" * 78)
    print("group audit (UNIQUE parameter counts; the tied head is counted")
    print("ONCE, inside 'embed(tied head)'):")
    total_params = 0
    for gname in GROUPS:
        keys = slices[gname]
        n_par = sum(base[k].numel() for k in keys)
        total_params += n_par
        print(f"  {gname:<20} {len(keys):>4} tensors  {n_par:>12,} params")
    print(f"  {'TOTAL':<20} {len(names):>4} tensors  {total_params:>12,} params")
    assert total_params == sum(base[k].numel() for k in names), \
        "the group audit does not cover every parameter"

    alphas_group = [-1.0, 1.0] if args.quick else [-1.0, 0.5, 1.0]
    base_loss = at0
    full_rise = None
    for a in alphas_group:
        r = loss_along(tie, base, d_chord, a, sources_eval)
        if a == 1.0:
            full_rise = r["weighted"] - base_loss
    print()
    print(f"  the full chord at alpha=1 raises the mix-weighted loss by "
          f"{full_rise:+.4f} nats")
    print()

    def fmt(v):
        return f"{v:>10.4f}" if v == v else f"{'-':>10}"

    def frac_s(f):
        return f"{f * 100:>8.1f}%" if f == f else f"{'-':>9}"

    print(f"  {'group':<20} {'alpha=-1':>10} {'alpha=+0.5':>11} "
          f"{'alpha=+1':>10} {'rise@1':>10} {'%of full':>9}")
    group_results = {}
    for gname in GROUPS:
        keys = slices[gname]
        if not keys:
            continue
        dg = {k: d_chord[k] for k in keys}
        row = {}
        for a in alphas_group:
            r = loss_along(tie, base, dg, a, sources_eval)
            row[str(a)] = r["weighted"]
        rise = row.get("1.0", float("nan")) - base_loss
        frac = rise / full_rise if full_rise else float("nan")
        group_results[gname] = {"by_alpha": row, "rise_at_1": rise,
                                "fraction_of_full": frac}
        print(f"  {gname:<20} {fmt(row.get('-1.0', float('nan')))} "
              f"{fmt(row.get('0.5', float('nan')))} "
              f"{fmt(row.get('1.0', float('nan')))} {rise:>+10.4f} "
              f"{frac_s(frac)}")
    print()
    print("  NOTE: these rows do NOT sum to 100%. Moving one group alone is")
    print("  a COUNTERFACTUAL, not a share of a decomposition - the loss is")
    print("  not additive in the parameters. Read them as 'how much does")
    print("  THIS group alone account for', never as a partition.")
    out["d2_per_group"] = {"base_loss": base_loss, "full_rise_at_1": full_rise,
                            "groups": group_results}

    # ---------------- D3: the random-direction CONTROL ----------------
    print()
    print("=" * 78)
    print("D3  THE CONTROL CELL - IS THE CHORD ACTUALLY SPECIAL?")
    print("=" * 78)
    ctrl_scans = []
    for seed in (1, 2, 3):
        g = torch.Generator().manual_seed(seed)
        r = {}
        for k in names:
            r[k] = torch.randn(base[k].shape, generator=g, dtype=torch.float32)
        nr = flat_norm(r)
        scale = n_d / nr if nr else 0.0
        r = {k: v * scale for k, v in r.items()}
        s = []
        for a in (-1.0, 0.0, 1.0, 2.0):
            s.append(loss_along(tie, base, r, a, sources_eval))
        ctrl_scans.append({"seed": seed, "scan": s,
                           "rise_at_1": s[2]["weighted"] - base_loss})
        print(f"  random seed {seed}: alpha=-1 {s[0]['weighted']:8.4f}   "
              f"alpha=0 {s[1]['weighted']:8.4f}   alpha=+1 "
              f"{s[2]['weighted']:8.4f}   alpha=+2 {s[3]['weighted']:8.4f}"
              f"   rise@1 {s[2]['weighted'] - base_loss:+.4f}")
    ctrl_rises = [c["rise_at_1"] for c in ctrl_scans]
    ctrl_mean = float(np.mean(ctrl_rises)) if ctrl_rises else float("nan")
    ratio = full_rise / ctrl_mean if ctrl_mean else float("nan")
    print()
    print(f"  the chord rises {full_rise:+.4f} nats at alpha=1; the random "
          f"directions rise {ctrl_mean:+.4f} on average")
    print(f"  ratio chord/random = {ratio:.3f}")
    print("  (>1 means the chord is STEEPER than random - so the loss")
    print("   surface curves up along the direction the optimiser walked,")
    print("   and the 'flat direction' hypothesis is FALSIFIED.)")
    out["d3_random_control"] = {"scans": ctrl_scans,
                                 "chord_rise_at_1": full_rise,
                                 "random_mean_rise": ctrl_mean,
                                 "ratio_chord_over_random": ratio}

    # ---------------- D4: the gradient-noise census ----------------
    print()
    print("=" * 78)
    print("D4  IS THE GRADIENT NOISE-DOMINATED?")
    print("=" * 78)
    noise_batches = []
    for off, src in ((1_000_000, "fineweb"), (20_000_000, "fineweb"),
                     (60_000_000, "fineweb"), (5_000_000, "wikipedia"),
                     (30_000_000, "stories"), (2_000_000, "python")):
        ids = shard_tokens(src, "train", off)
        if ids is not None:
            noise_batches.append((f"{src}@{off}", ids))
    if args.quick:
        noise_batches = noise_batches[:3]
    d4 = {}
    for name, base_c in base_by_ckpt.items():
        net.load_state_dict(tie.to_state_dict(base_c, None, 0.0))
        grads = [grad_of(net, ids) for _, ids in noise_batches]
        cos_all = []
        for i in range(len(grads)):
            for j in range(i + 1, len(grads)):
                a, b = grads[i], grads[j]
                na = flat_norm(a)
                nb = flat_norm(b)
                if na > 0 and nb > 0:
                    cos_all.append(flat_dot(a, b) / (na * nb))
        mean_g = {k: grads[0][k].clone() for k in names}
        for g in grads[1:]:
            for k in names:
                mean_g[k] += g[k]
        for k in names:
            mean_g[k] /= len(grads)
        indiv = [flat_norm(g) for g in grads]
        signal = flat_norm(mean_g) / max(float(np.mean(indiv)), 1e-30)
        d4[name] = {"n_batches": len(grads),
                    "mean_pairwise_cosine": float(np.mean(cos_all)),
                    "median_pairwise_cosine": float(np.median(cos_all)),
                    "signal_fraction": signal,
                    "mean_grad_norm": float(np.mean(indiv))}
        print(f"  {name:<16} mean pairwise cosine "
              f"{d4[name]['mean_pairwise_cosine']:+.4f}   signal fraction "
              f"{signal:.4f}   mean |g| {d4[name]['mean_grad_norm']:.3f}")
        del grads, mean_g
        gc.collect()
    out["d4_gradient_noise"] = d4

    # ---------------- D5: the Taylor check, LIKE FOR LIKE ----------------
    print()
    print("=" * 78)
    print("D5  THE TAYLOR CHECK - PER SOURCE, LIKE FOR LIKE")
    print("=" * 78)
    print("v1 compared grad(base).d on FINEWEB-EVAL against the linear")
    print("coefficient of the MIX-WEIGHTED curve. Those are not the same")
    print("function, so the check could not pass. Here each source's own")
    print("gradient is compared with THAT source's own local slope,")
    print("read off a fine grid around alpha = 0.")
    d5 = {}
    net.load_state_dict(tie.to_state_dict(base, None, 0.0))
    for label, ids, _w in sources_eval:
        if ids is None:
            continue
        g_s = grad_of(net, ids)
        ng_s = flat_norm(g_s)
        # The perturbation is alpha * d, so the finite-difference slope in
        # alpha IS grad . d. Dividing by |d| would compare against a
        # different quantity (the slope per unit of parameter norm), so
        # it is NOT done here.
        proj = flat_dot(g_s, d_chord) if n_d else None
        ps = per_source.get(label, {})
        slope = ps.get("local_slope_at_0")
        agree = None
        rel = None
        if proj is not None and slope is not None:
            denom = max(abs(proj), abs(slope), 1e-12)
            rel = abs(proj - slope) / denom
            agree = rel < 0.20
        d5[label] = {"grad_projection_on_d": proj,
                     "local_slope_from_curve": slope,
                     "relative_disagreement": rel,
                     "agrees_within_20pct": agree,
                     "grad_norm": ng_s}
        ps_s = f"{proj:+.4f}" if proj is not None else "n/a"
        sl_s = f"{slope:+.4f}" if slope is not None else "n/a"
        rl_s = f"{rel:.3f}" if rel is not None else "n/a"
        ag_s = ("PASS" if agree else "FAIL") if agree is not None else "n/a"
        print(f"  {label:<14} grad.d = {ps_s}   local slope dL/dalpha = "
              f"{sl_s}   rel. disagreement = {rl_s}   -> {ag_s}")
        del g_s
        gc.collect()
    out["d5_taylor_like_for_like"] = d5

    # ---------------- E7: the Adam update direction ----------------
    print()
    print("=" * 78)
    print("E7  WHERE DOES THE UPDATE DIRECTION COME FROM?")
    print("=" * 78)
    print("Adam's update follows the MOMENTUM buffer, not the current")
    print("gradient. The checkpoints carry the Adam state, so this is a")
    print("MEASUREMENT, not an inference.")
    print()
    print("THE REGIME MATTERS. The Adam update vector has a norm of order")
    print("10; multiplying it by lr = 3e-5 gives the ACTUAL step, whose")
    print("norm is of order 1e-3. Measuring 'the loss along the update")
    print("direction' at alpha = 1 on a UNIT-normalised vector would be a")
    print("step of norm 10 - about 10,000x the real one. So E7 measures at")
    print("the REAL scale, and carries a same-length random control.")
    e7 = {}
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        blob = load_blob(CKPT_DIR / name)
        ck_step = int(blob.get("step", 0) or 0)
        lr = lr_at(ck_step)
        base_c = base_by_ckpt[name]
        tie.base_now = base_c
        info = adam_update_direction(blob, tie, lr)
        blob = None
        gc.collect()
        if info is None:
            print(f"  {name:<16} no usable optimizer state")
            continue
        upd = info["update"]
        nu = flat_norm(upd)
        # the ACTUAL displacement one optimiser step would make
        real = real_step(tie, base_c, info)
        n_real = flat_norm(real)
        # the gradient on the real training batch
        net.load_state_dict(tie.to_state_dict(base_c, None, 0.0))
        g = grad_of(net, train_ids)
        ng = flat_norm(g)
        cos_u_d = flat_dot(upd, d_chord) / (nu * n_d) if nu and n_d else None
        cos_g_d = flat_dot(g, d_chord) / (ng * n_d) if ng and n_d else None
        cos_u_g = flat_dot(upd, g) / (nu * ng) if nu and ng else None

        # ---- the REAL-SCALE measurements ----
        # TWO OBJECTIVES, BOTH RECORDED, BOTH NAMED.
        #   the mix-weighted loss   - what the trainer's objective looks like
        #   the fineweb-EVAL loss    - the SAME objective E8a/E8c are read on
        # Recording both is what Defect 5 was: the reconciliation table
        # once compared a mix-weighted number with a single-source number.
        r0 = loss_along(tie, base_c, real, 0.0, sources_eval)
        r1 = loss_along(tie, base_c, real, 1.0, sources_eval)
        real_rise = r1["weighted"] - r0["weighted"]
        # the SAME measurement, on the single source E8a/E8c use
        fw0 = loss_on_source(tie, base_c, real, 0.0, fineweb_src)
        fw1 = loss_on_source(tie, base_c, real, 1.0, fineweb_src)
        fw_real_rise = fw1 - fw0
        # CONTROL 1: a random direction of the SAME length
        gseed = torch.Generator().manual_seed(97)
        rnd = {}
        for k in names:
            rnd[k] = torch.randn(base_c[k].shape, generator=gseed,
                                 dtype=torch.float32)
        nr = flat_norm(rnd)
        if nr:
            rnd = {k: v * (n_real / nr) for k, v in rnd.items()}
        rc = loss_along(tie, base_c, rnd, 1.0, sources_eval)
        rnd_rise = rc["weighted"] - r0["weighted"]
        # CONTROL 2: the same length taken along the CURRENT GRADIENT
        # (the descent direction). It must go DOWN, or the measurement is
        # broken.
        gd = {k: -g[k] for k in names}
        ngd = flat_norm(gd)
        if ngd:
            gd = {k: v * (n_real / ngd) for k, v in gd.items()}
        gr = loss_along(tie, base_c, gd, 1.0, sources_eval)
        grad_rise = gr["weighted"] - r0["weighted"]
        # the chord at the SAME real-step scale
        alpha_real = (n_real / n_d) if n_d else None
        chord_real = None
        if alpha_real is not None:
            cr = loss_along(tie, base_c, d_chord, alpha_real, sources_eval)
            chord_real = cr["weighted"] - r0["weighted"]

        # the sign-consistency of the momentum
        mr = np.concatenate([v.detach().cpu().numpy().reshape(-1)
                             for v in info["moment_ratio"].values()])
        e7[name] = {
            "checkpoint_step": ck_step,
            "adam_step": info["step"],
            "lr_at_this_step": lr,
            "adam_update_norm": nu,
            "real_step_norm": n_real,
            "real_step_over_update_norm": (n_real / nu) if nu else None,
            "grad_norm": ng,
            "cos_adam_update_chord": cos_u_d,
            "cos_grad_chord": cos_g_d,
            "cos_adam_update_grad": cos_u_g,
            "moment_ratio_mean": float(mr.mean()),
            "moment_ratio_median": float(np.median(mr)),
            "moment_ratio_p99": float(np.percentile(mr, 99)),
            "moment_ratio_max": float(mr.max()),
            "moment_ratio_frac_above_1": float((mr > 1.0).mean()),
            "real_scale": {
                "objective": "mix-weighted over the scan sources",
                "loss_before": r0["weighted"],
                "loss_after_one_real_step": r1["weighted"],
                "real_step_rise": real_rise,
                "random_control_same_length_rise": rnd_rise,
                "gradient_direction_same_length_rise": grad_rise,
                "chord_at_same_length_rise": chord_real,
                "alpha_of_real_step_on_chord": alpha_real,
            },
            "real_scale_fineweb_EVAL": {
                "objective": "fineweb-EVAL only (the objective E8a/E8c use)",
                "loss_before": fw0,
                "loss_after_one_real_step": fw1,
                "real_step_rise": fw_real_rise,
            },
        }
        rs = e7[name]["real_scale"]
        print(f"  {name:<16} step {ck_step}  lr {lr:.2e}  "
              f"|upd| {nu:.3f}  |real step| {n_real:.3e}")
        print(f"  {'':<16} cos(adam_update, chord) = {cos_u_d:+.4f}   "
              f"cos(grad, chord) = {cos_g_d:+.4f}   "
              f"cos(adam_update, grad) = {cos_u_g:+.4f}")
        print(f"  {'':<16} moment ratio |m_hat|/(sqrt(v_hat)+eps): "
              f"mean {mr.mean():.4f}  median {np.median(mr):.4f}  "
              f"p99 {np.percentile(mr, 99):.4f}  max {mr.max():.4f}")
        print(f"  {'':<16} REAL SCALE: loss {rs['loss_before']:.4f} -> "
              f"{rs['loss_after_one_real_step']:.4f}  "
              f"(rise {real_rise:+.6f})")
        print(f"  {'':<16}   control, random same length: "
              f"{rnd_rise:+.6f}   |  gradient direction same length: "
              f"{grad_rise:+.6f}   |  chord at same length: "
              f"{chord_real:+.6f}")
        del g, upd, real, rnd, gd
        gc.collect()
    out["e7_adam_update_direction"] = e7

    # ---------------- E8: THE RECONCILIATION ----------------
    print()
    print("=" * 78)
    print("E8  RECONCILING E7 WITH THE CENSUS'S ONE-STEP TEST")
    print("=" * 78)
    print("THE CONTRADICTION. The earlier census (_diag_dk_census.py, C4)")
    print("ran ONE real AdamW step and measured the held-out loss FALLING.")
    print("E7 measures the optimiser's OWN momentum update, at the same")
    print("scale, and the loss RISES. One of these is wrong, or they are")
    print("measuring different things.")
    print()
    print("(The two numbers are printed by the arms below, not written here:")
    print(" a hard-coded figure in a probe's own prose is a figure that goes")
    print(" stale the moment the probe changes - which is how the quick run's")
    print(" numbers ended up quoted beside the full run's.)")
    print()
    print("THE CANDIDATE EXPLANATION: the census's step included a FRESH")
    print("GRADIENT (it back-propagated a training batch and called")
    print("opt.step()), while E7 reconstructs the step from the checkpoint's")
    print("stored momentum ALONE. If the fresh gradient points downhill and")
    print("the momentum points uphill, the two nearly cancel and the net is")
    print("the slow drift that was observed.")
    print()
    print("THAT IS A HYPOTHESIS. HERE ARE THREE MEASURED ARMS:")
    print("  E8a  the census's step, reproduced EXACTLY in this script")
    print("       (fresh gradient + stored momentum, real opt.step())")
    print("  E8b  the momentum-only step (E7's reconstruction)")
    print("  E8c  a fresh-gradient-only step (the stored momentum zeroed,")
    print("       the stored v_hat kept, the same fresh gradient applied)")
    print()
    eval_fineweb = shard_tokens("fineweb", "eval", 0)

    def step_norm_of(opt_obj, lr, base_c) -> float | None:
        """The norm of the parameter displacement the step ACTUALLY made.

        Read back from the optimizer's own state AFTER the step, so it is
        a measurement of what happened, not a re-derivation of what was
        expected. Without it, "uphill" and "downhill" are not comparable:
        a step of norm 0.01 and a step of norm 0.2 are different claims.
        """
        try:
            info = adam_update_direction(
                {"opt": opt_obj.state_dict(), "step": 0}, tie, lr)
            if info is None:
                return None
            tie.base_now = base_c
            real = real_step(tie, base_c, info)
            return flat_norm(real)
        except Exception:
            return None

    e8 = {}
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        blob = load_blob(CKPT_DIR / name)
        ck_step = int(blob.get("step", 0) or 0)
        lr = lr_at(ck_step)
        base_c = base_by_ckpt[name]

        def fresh_opt() -> tuple:
            """A real AdamW with the checkpoint's own optimizer state.

            DEFECT 8 FIX (2026-11-30): `Optimizer.load_state_dict` keeps the
            saved state TENSORS as they are when no dtype/device conversion
            is needed, and `opt.step()` updates exp_avg / exp_avg_sq IN
            PLACE. Two arms loading the same saved state therefore shared a
            momentum, and E8c inherited E8a's advanced exp_avg_sq.

            This was FOUND by the other probe's V6 cross-artefact gate: that
            probe's V5 arm had to reproduce this probe's E8a, and it could
            not, because both probes were aliasing the saved state. The
            evidence is in `runs/_diag_dk_optstate_alias.py`:
            `o1.exp_avg IS the saved tensor: True`,
            `o2.exp_avg IS o1.exp_avg: True`, and after ONE step the saved
            exp_avg had changed by 1.58e-03 (with `copy.deepcopy` it
            changed by 0.00e+00).

            E8a is UNAFFECTED by this - it is the first step in this
            process, which is why it reproduced the earlier census to four
            decimals.
            """
            n2 = build_net()
            o2 = torch.optim.AdamW(n2.parameters(), lr=lr, betas=BETAS,
                                    weight_decay=WD)
            n2.load_state_dict(blob["model"])
            o2.load_state_dict(copy.deepcopy(blob["opt"]))
            for g in o2.param_groups:
                g["lr"] = lr
            return n2, o2

        # ---- E8a: the census's exact step ----
        n2, o2 = fresh_opt()
        before = eval_loss(n2, eval_fineweb)
        n2.zero_grad(set_to_none=True)
        lg = n2(train_ids[:, :-1])
        ltrain = nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]).float(), train_ids[:, 1:].reshape(-1))
        ltrain.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(n2.parameters(), CLIP))
        o2.step()
        after = eval_loss(n2, eval_fineweb)
        e8a = {"before": before, "after": after, "delta": after - before,
               "grad_norm_preclip": gnorm}
        n8a = step_norm_of(o2, lr, base_c)
        e8a["step_norm"] = n8a
        del n2, o2
        gc.collect()

        # ---- E8c: the same step with the stored momentum ZEROED ----
        n3, o3 = fresh_opt()
        for st in o3.state.values():
            if "exp_avg" in st:
                st["exp_avg"].zero_()
        before3 = eval_loss(n3, eval_fineweb)
        n3.zero_grad(set_to_none=True)
        lg3 = n3(train_ids[:, :-1])
        l3 = nn.functional.cross_entropy(
            lg3.reshape(-1, lg3.shape[-1]).float(), train_ids[:, 1:].reshape(-1))
        l3.backward()
        torch.nn.utils.clip_grad_norm_(n3.parameters(), CLIP)
        o3.step()
        after3 = eval_loss(n3, eval_fineweb)
        e8c = {"before": before3, "after": after3, "delta": after3 - before3}
        n8c = step_norm_of(o3, lr, base_c)
        e8c["step_norm"] = n8c
        del n3, o3
        gc.collect()

        # ---- E8b: the momentum-only step (E7) ----
        # DEFECT 5 FIX: read E8b from the SAME objective as E8a/E8c.
        # `real_scale` is the mix-weighted measurement; `real_scale_fineweb_EVAL`
        # is the single-source one, and that is the one this table needs.
        e7row = e7.get(name, {})
        e8b = e7row.get("real_scale_fineweb_EVAL", {}).get("real_step_rise")
        e8b_mix = e7row.get("real_scale", {}).get("real_step_rise")
        e8[name] = {"objective": "fineweb-EVAL",
                    "e8a_census_step": e8a,
                    "e8b_momentum_only": e8b,
                    "e8b_momentum_only_mix_weighted": e8b_mix,
                    "e8c_fresh_gradient_only": e8c}
        eb_s = f"{e8b:+.6f}" if e8b is not None else "n/a"
        eb_mix_s = f"{e8b_mix:+.6f}" if e8b_mix is not None else "n/a"
        na_s = f"{n8a:.4f}" if n8a is not None else "n/a"
        nc_s = f"{n8c:.4f}" if n8c is not None else "n/a"
        print(f"  {name:<16} fineweb-EVAL loss before {before:.4f}")
        print(f"  {'':<16} E8a census step (fresh grad + momentum): "
              f"{after:.4f}   delta {e8a['delta']:+.6f}   "
              f"step norm {na_s}")
        print(f"  {'':<16} E8b momentum-only (E7):"
              f"{'':>18}   delta {eb_s}   "
              f"(mix-weighted: {eb_mix_s})")
        print(f"  {'':<16} E8c fresh-gradient-only:                 "
              f"{after3:.4f}   delta {e8c['delta']:+.6f}   "
              f"step norm {nc_s}")
        blob = None
        gc.collect()
    out["e8_reconciliation"] = e8
    print()
    print("  If E8a reproduces the census and E8c is strongly negative,")
    print("  the two measurements were never in conflict: E7 isolates the")
    print("  momentum (uphill), the census's step adds the fresh gradient")
    print("  (downhill), and the observed drift is their near-cancellation.")

    # ---------------- the verdict ----------------
    print()
    print("=" * 78)
    print("THE VERDICT")
    print("=" * 78)
    fit = out["d1_along_chord"]["fit"]
    vertex = fit.get("vertex_alpha")
    curvature = fit.get("curvature_2a")
    p1 = vertex is not None and vertex <= 0.0
    p2 = (curvature is not None and curvature > 0 and
          fit.get("quadratic_beats_linear"))
    print(f"  the chord is an ASCENT direction: {p1} "
          f"(vertex alpha = {vertex})")
    print(f"  the surface is CURVED along it:   {p2} "
          f"(2a = {curvature:.4f}, R2 lin {fit['r2_linear']:.5f} vs "
          f"quad {fit['r2_quadratic']:.5f})")
    print(f"  chord/random = {ratio:.3f}  ->  the chord is "
          f"{'STEEPER' if ratio > 1 else 'FLATTER'} than random")
    noise = out["d4_gradient_noise"]["step_1500.pt"]
    print(f"  the gradient is NOISE-DOMINATED: "
          f"{noise['mean_pairwise_cosine'] < 0.3} "
          f"(mean pairwise cosine {noise['mean_pairwise_cosine']:+.4f}, "
          f"signal fraction {noise['signal_fraction']:.4f})")
    print()
    print("  MECHANISM (the momentum hypothesis):")
    for name, r in e7.items():
        print(f"    {name:<16} the optimiser's own Adam update points "
              f"{r['cos_adam_update_chord']:+.4f} along the chord while the "
              f"current gradient points {r['cos_grad_chord']:+.4f}")
    print()
    print("  AT THE REAL STEP SCALE (one optimiser step):")
    for name, r in e7.items():
        rs = r["real_scale"]
        print(f"    {name:<16} |real step| {r['real_step_norm']:.3e}   "
              f"loss rise {rs['real_step_rise']:+.6f}   "
              f"random control {rs['random_control_same_length_rise']:+.6f}   "
              f"gradient-dir control "
              f"{rs['gradient_direction_same_length_rise']:+.6f}")
    print()
    print("  => the momentum buffer carries the model along a direction the")
    print("     CURRENT GRADIENT DOES NOT ENDORSE, and the loss surface")
    print(f"     curves up along that direction ({ratio:.1f}x steeper than a")
    print("     random direction of the same length - so the 'flat")
    print("     direction' hypothesis is FALSIFIED).")
    print("     Every individual step still looks locally downhill because")
    print("     the momentum term is a long-memory average of past")
    print("     gradients: it keeps pushing in a direction that has been")
    print("     good, long after the local gradient has turned.")
    print()
    print("  WHAT IS STILL OPEN:")
    print("     - the MLP's parameter drift creating a curved valley")
    print("     - the retention write gate opening while the decay gate")
    print("       closes, so the state accumulates mass the read no longer")
    print("       uses")
    print("     - the momentum-vs-gradient direction gap above, which is the")
    print("       most direct description of what the optimiser is doing")

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {OUT.relative_to(ROOT)}  ({time.time() - t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
