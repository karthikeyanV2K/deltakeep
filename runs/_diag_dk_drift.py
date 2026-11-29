"""WHY does the deltakeep pretrain diverge? THE GEOMETRY TEST. 0 GPU-hours.

==========================================================================
PROVENANCE - THIS IS THE DEFECTIVE v1. IT IS KEPT FOR THE RECORD.
==========================================================================
Do NOT use this script's conclusions. It contains THREE MEASUREMENT
DEFECTS, all of which were found by checks rather than by reading, and
all of which are fixed in `runs/_diag_dk_drift2.py`:

  DEFECT 1  The output head and the embedding are the SAME tensor
            (`model/model.py` line 155: `self.head.weight =
            self.embed.weight`), but the state dict carries BOTH keys.
            When this script moved only "embed.weight" and called
            `load_state_dict`, the UNCHANGED "head.weight" was written
            into the shared parameter afterwards - so the "embed" group
            moved NOTHING and reported a rise of exactly +0.0000. That
            was read as "embed carries 0.0% of the rise", which was an
            ARTEFACT. Proven by `runs/_diag_dk_tie_check.py`.

  DEFECT 2  `named_parameters()` yields 121 unique tensors;
            `state_dict()` yields 129 keys. This script built its
            direction from the state dict and took |d| over all 129,
            counting the tied tensor TWICE (|d| = 17.8869 instead of
            15.8598). The random-direction control was voided as well:
            independent random values were drawn for the two aliases
            and only one survived the load. Proven by
            `runs/_diag_dk_names.py`.

  DEFECT 3  The Taylor check compared `grad(base).d` computed on
            FINEWEB-EVAL against the linear coefficient of the
            MIX-WEIGHTED curve - two different functions. On a
            like-for-like basis they agree to 4%; the "failure" was an
            objective mismatch, not a physics disagreement.

The output of THIS script is preserved at `runs/dk_drift_v1_tiedefect.json`.
**Do not "fix" this script**: it is kept byte-compatible with the run
that produced that file, so the record stays reproducible. The corrected
probe is `runs/_diag_dk_drift2.py`.

WHAT IS ALREADY ESTABLISHED (runs/_diag_dk_census.py, runs/_diag_dk_state.py)
=============================================================================
* The held-out loss RISES across the checkpoints
  (fineweb-EVAL 7.5253 -> 7.8721 -> 8.2287; drills-EVAL 1.3884 -> 1.3601 ->
  1.7221) and the checkpoint's OWN embedded TRAINING loss rises too
  (6.1354 -> 6.6021 -> 6.6737). So the drift hurts the training objective
  as well - this is NOT overfitting.
* One real optimizer step from each checkpoint IMPROVES the held-out loss
  (-0.0388, -0.0527, -0.0632), and the `lr=0` control moves exactly 0.0000.
  So there is no destructive single step and the harness is honest.
* Adam's update ratio |m_hat|/(sqrt(v_hat)+eps) is BOUNDED AND SHRINKING
  (mean 0.182 -> 0.167, max 1.58 -> 1.42, 0.000% above 10). The optimiser
  is not taking huge steps.
* The retention state grows (max |S| 6.03 -> 12.95) but NEVER approaches the
  G5 bound of 200. The WRITE magnitude grows 3.5x (max |v| 4.93 -> 9.36).
  The read SHRINKS (gain 0.0255 -> 0.0196) while the state grows.

THE CONTRADICTION THAT NEEDS A MECHANISM
=========================================
Every individual step is downhill, and yet the trajectory climbs. Those two
facts are only compatible if the steps are NOT aimed at the loss that is
actually being measured - i.e. if the direction the optimiser is taking is
an ASCENT direction for the objective, and the individual step only looks
downhill because the SURFACE UNDER THE STEP is a local plane that is
itself tilted.

There is one ordinary, well-known mechanism with exactly this signature:

    A NEARLY RANDOM WALK ON A CURVED SURFACE.

If the per-batch gradient is dominated by NOISE (its direction is
inconsistent from batch to batch), the optimiser's update is close to a
random walk of fixed step size. A random walk on a surface with positive
curvature has a SYSTEMATIC expected drift UPHILL, of order

        dE[L]/dt  ~  H * sigma^2 ,

while every individual step still looks locally downhill. This is why the
failure is slow, why it has no destructive step, and why a 10x smaller
learning rate only DELAYS it.

The Adam census already hints at this and nobody read it correctly:
    |m_hat| / sqrt(v_hat) ~ 0.18
For a gradient whose SIGN were consistent, that ratio would be near 1. A
ratio of ~0.18 says the gradient's sign flips almost every step: the
per-batch gradient is close to noise. (That ratio is a magnitude statistic;
it says nothing about whether the optimizer is climbing. THIS SCRIPT
measures that.)

THE PREREGISTERED PREDICTIONS (written BEFORE any measurement)
===============================================================
P1  THE DRIFT DIRECTION IS AN ASCENT DIRECTION.
    Let d = theta(step_1500) - theta(step_1250). Then
        L(theta(step_1250) + alpha * d)
    must be MINIMISED at some alpha <= 0 - i.e. theta(step_1250) is already
    PAST the bottom of the valley along d, and moving forward along d
    raises the loss. If instead the curve is minimised at alpha > 0, the
    model had NOT yet passed the bottom and the drift is not an ascent.

P2  THE SURFACE IS CURVED (a flat direction), not tilted.
    A quadratic fit to L(alpha) must have a POSITIVE curvature (a > 0),
    and the quadratic must beat the linear fit. If the loss along d is
    essentially LINEAR, the ascent is FIRST-ORDER - the gradient itself
    points the wrong way, and the mechanism is a bad update, not curvature.

P3  THE OPTIMISER IS NOT SYSTEMATICALLY PUSHING ALONG d.
    cos(delta_theta_one_step, d) must be ~0 (|cos| < 0.5) for the whole
    model. If it is strongly POSITIVE, the optimiser is deliberately
    walking up the hill and the mechanism is an update-direction bug.
    (This is the measurement the Adam census could NOT make: the ratio
    |m_hat|/sqrt(v_hat) is a magnitude, not a direction.)

P4  THE GRADIENT IS NOISE-DOMINATED.
    The mean pairwise cosine similarity between gradients computed on
    DIFFERENT real batches must be small (< 0.3), and the signal fraction
    ||mean(g)|| / mean||g|| must be small. This is the load-bearing
    assumption of the random-walk-on-a-hill mechanism.

P5  THE ASCENT IS NOT CARRIED BY ONE GROUP.
    Moving ONLY the embed(tied head) / only retention / only attn / only
    mlp / only norms along d must each reproduce only a FRACTION of the
    full loss rise. A single group that reproduces ALL of it is a
    different mechanism (a local defect) and would be acted on directly.

CONTROL CELLS (mandatory)
=========================
* alpha = 0 is the base model itself and must reproduce its own loss.
* The NEGATIVE direction (alpha < 0) must LOWER the loss if P1 holds. If
  going backwards does not help, the model is not on a simple valley.
* The per-group scan includes the full direction as its own "all groups"
  row, so the parts must sum to the whole.

MEASUREMENT NOTES
=================
* CPU only. 2 threads, BELOW_NORMAL priority. The laptop must not be
  saturated.
* fp32, no autocast.
* The corpus is the PUBLISHED corpus (runs/corpus_real/), NOT data/v3 -
  see docs/PRETRAIN_DIVERGENCE.md section 3.3 (Defect C). The probe
  validates itself against the checkpoint's own embedded training loss.
* delta_theta is measured as the ACTUAL parameter difference after a real
  optimizer step, not re-derived from the Adam formula: a diagnostic must
  be derived from the executed operation, not from the intent.

Usage:
    python runs/_diag_dk_drift.py            # the real probe
    python runs/_diag_dk_drift.py --quick    # a smaller grid (a smoke test)

Read-only with respect to the checkpoints. Writes runs/dk_drift.json.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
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
BETAS = (0.9, 0.98)
WD = 0.01
CLIP = 1.0
OUT = ROOT / "runs" / "dk_drift.json"

torch.set_num_threads(2)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def group_of(name: str) -> str:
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


def eval_loss(net, ids) -> float:
    with torch.no_grad():
        logits = net(ids[:, :-1])
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            ids[:, 1:].reshape(-1)).item()


def grad_of(net, ids) -> dict[str, torch.Tensor]:
    """The gradient of ONE real batch, as a flat dict of tensors."""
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
    return float(sum((a[k] * b[k]).sum().item() for k in a))


def flat_norm(a: dict) -> float:
    return float(sum(a[k].pow(2).sum().item() for k in a)) ** 0.5


def group_slices(names: list[str]) -> dict[str, list[str]]:
    """Every parameter must land in exactly one group - a parameter that
    falls out of the grouping is a parameter the decomposition silently
    ignores, and then the parts do not sum to the whole."""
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
# D1/D2 - the loss along a direction
# ----------------------------------------------------------------------
def loss_along(net, base_sd, d_sd, alpha: float, sources: list[tuple]) -> dict:
    """L(base + alpha*d) on each source, and the mix-weighted mean."""
    sd = {}
    for k, v in base_sd.items():
        if k in d_sd:
            sd[k] = (v.float() + alpha * d_sd[k].float()).to(v.dtype)
        else:
            sd[k] = v
    net.load_state_dict(sd)
    per = {}
    weighted = 0.0
    wsum = 0.0
    for label, ids, w in sources:
        if ids is None:
            continue
        l = eval_loss(net, ids)
        per[label] = l
        weighted += w * l
        wsum += w
    return {"alpha": alpha, "per_source": per,
            "weighted": weighted / wsum if wsum else float("nan"),
            "covered_weight": wsum}


def quadratic_fit(alphas: list[float], losses: list[float]) -> dict:
    """Least-squares quadratic and linear fits; report which is better."""
    a = np.asarray(alphas, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    ok = np.isfinite(y)
    a, y = a[ok], y[ok]
    if len(a) < 3:
        return {"n": int(len(a)), "error": "not enough points"}
    lin = np.polyfit(a, y, 1)
    quad = np.polyfit(a, y, 2)
    r2_lin = 1.0 - (((y - np.polyval(lin, a)) ** 2).sum() /
                    max(((y - y.mean()) ** 2).sum(), 1e-30))
    r2_quad = 1.0 - (((y - np.polyval(quad, a)) ** 2).sum() /
                     max(((y - y.mean()) ** 2).sum(), 1e-30))
    vertex = float(-quad[1] / (2 * quad[0])) if quad[0] != 0 else None
    return {"n": int(len(a)), "linear": list(map(float, lin)),
            "quadratic": list(map(float, quad)),
            "r2_linear": float(r2_lin), "r2_quadratic": float(r2_quad),
            "curvature_2a": float(2 * quad[0]),
            "vertex_alpha": vertex,
            "quadratic_beats_linear": bool(r2_quad > r2_lin)}


# ----------------------------------------------------------------------
# D3 - the actual parameter displacement of one real optimizer step
# ----------------------------------------------------------------------
def one_step_delta(blob, train_ids) -> tuple[dict, dict]:
    """Run ONE real optimizer step exactly as the training loop does, and
    return (the ACTUAL parameter difference, the gradient).

    The delta is the measured difference between the parameters before and
    after the step - not a re-derivation from the Adam formula.
    """
    net = build_net(blob["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=BETAS,
                            weight_decay=WD)
    opt.load_state_dict(blob["opt"])
    before = {n: p.detach().float().clone()
              for n, p in net.named_parameters()}
    g = grad_of(net, train_ids)
    gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP))
    for grp in opt.param_groups:
        grp["lr"] = LR
    opt.step()
    after = {n: p.detach().float().clone()
             for n, p in net.named_parameters()}
    delta = {k: after[k] - before[k] for k in before}
    del net, opt, before, after
    gc.collect()
    return delta, {**g, "__grad_norm__": torch.tensor(gnorm)}


# ----------------------------------------------------------------------
# D4 - the gradient-noise census
# ----------------------------------------------------------------------
def gradient_noise(net, batches: list) -> dict:
    """How consistent is the gradient's DIRECTION across different real
    batches? Mean pairwise cosine, and the signal fraction
    ||mean(g)|| / mean||g||."""
    grads = [grad_of(net, ids) for _, ids in batches]
    names = list(grads[0].keys())
    cos_all = []
    for i in range(len(grads)):
        for j in range(i + 1, len(grads)):
            a, b = grads[i], grads[j]
            na = float(sum(a[k].pow(2).sum().item() for k in names)) ** 0.5
            nb = float(sum(b[k].pow(2).sum().item() for k in names)) ** 0.5
            if na > 0 and nb > 0:
                cos_all.append(flat_dot(a, b) / (na * nb))
    # The mean gradient is accumulated INCREMENTALLY. `torch.stack` over six
    # full-model gradients would materialise a second copy of the whole
    # model (the embedding alone is 32000x768) - a 3 GB spike for a number
    # that can be had for free.
    mean_g = {k: grads[0][k].clone() for k in names}
    for g in grads[1:]:
        for k in names:
            mean_g[k] += g[k]
    for k in names:
        mean_g[k] /= len(grads)
    mean_norm = float(sum(mean_g[k].pow(2).sum().item()
                          for k in names)) ** 0.5
    indiv = [float(sum(g[k].pow(2).sum().item() for k in names)) ** 0.5
             for g in grads]
    # per-group cosine, so a group that is noisy is visible
    per_group_cos: dict[str, list[float]] = {g: [] for g in GROUPS}
    sl = group_slices(names)
    for i in range(len(grads)):
        for j in range(i + 1, len(grads)):
            a, b = grads[i], grads[j]
            for gname in GROUPS:
                keys = sl[gname]
                if not keys:
                    continue
                na = float(sum(a[k].pow(2).sum().item() for k in keys)) ** 0.5
                nb = float(sum(b[k].pow(2).sum().item() for k in keys)) ** 0.5
                if na > 0 and nb > 0:
                    per_group_cos[gname].append(
                        sum((a[k] * b[k]).sum().item() for k in keys) / (na * nb))
    out = {
        "n_batches": len(batches),
        "mean_pairwise_cosine": float(np.mean(cos_all)) if cos_all else None,
        "median_pairwise_cosine": float(np.median(cos_all)) if cos_all else None,
        "signal_fraction": mean_norm / max(float(np.mean(indiv)), 1e-30),
        "mean_grad_norm": float(np.mean(indiv)),
        "per_group_mean_cosine": {
            g: (float(np.mean(v)) if v else None)
            for g, v in per_group_cos.items()},
    }
    del grads, mean_g
    gc.collect()
    return out


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="a smaller alpha grid and fewer sources (smoke)")
    ap.add_argument("--skip-noise", action="store_true")
    args = ap.parse_args()
    t_start = time.time()

    print("=" * 78)
    print("deltakeep divergence - THE GEOMETRY TEST (0 GPU-hours)")
    print("=" * 78)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, "
          f"priority {PRIORITY}")
    print(f"corpus: {CORPUS_DIR.relative_to(ROOT)} (the PUBLISHED corpus)")
    print()

    # the fixed, controlled inputs - HELD-OUT shards for the loss scan
    sources_eval = [
        ("fineweb-EVAL", shard_tokens("fineweb", "eval", 0), 0.4555),
        ("drills-EVAL", shard_tokens("drills", "eval", 0), 0.1408),
        ("python-EVAL", shard_tokens("python", "eval", 0), 0.1139),
    ]
    sources_eval = [s for s in sources_eval if s[1] is not None]
    if args.quick:
        sources_eval = sources_eval[:1]
    print("loss-scan sources: " +
          ", ".join(f"{n} (w={w})" for n, _, w in sources_eval))

    # the gradient-noise batches: DIFFERENT real data, same distribution
    noise_batches = []
    for off, src in ((1_000_000, "fineweb"), (20_000_000, "fineweb"),
                     (60_000_000, "fineweb"), (5_000_000, "wikipedia"),
                     (30_000_000, "stories"), (2_000_000, "python")):
        ids = shard_tokens(src, "train", off)
        if ids is not None:
            noise_batches.append((f"{src}@{off}", ids))
    if args.quick:
        noise_batches = noise_batches[:3]
    print(f"gradient-noise batches: {[b[0] for b in noise_batches]}")

    train_ids = shard_tokens("fineweb", "train", 3_000_000)
    names = None
    out = {"torch": torch.__version__, "priority": PRIORITY,
           "quick": bool(args.quick), "checkpoints": {}}

    # ---------------- load the checkpoints ----------------
    sds = {}
    metas = {}
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        p = CKPT_DIR / name
        if not p.exists():
            print(f"MISSING {p}")
            continue
        blob = load_blob(p)
        sds[name] = {k: v.detach().float() for k, v in blob["model"].items()}
        metas[name] = {"step": blob.get("step"), "loss": blob.get("loss")}
        print(f"loaded {name}: step={blob.get('step')} "
              f"loss={blob.get('loss'):.4f}")
        blob = None
        gc.collect()

    if len(sds) < 3:
        print("need all three checkpoints")
        return 1
    names = list(sds["step_1000.pt"].keys())
    slices = group_slices(names)

    net = build_net(sds["step_1000.pt"])

    # ---------------- D0: validation ----------------
    print()
    print("=" * 78)
    print("D0  VALIDATION - the probe vs the checkpoint's own embedded loss")
    print("=" * 78)
    d0 = {}
    for name, sd in sds.items():
        net.load_state_dict(sd)
        emb = metas[name]["loss"]
        # the mix-weighted loss over the TRAINING shards (all six sources)
        mix = {"fineweb": 0.4555, "python": 0.1139, "wikipedia": 0.1139,
               "instructions": 0.0621, "stories": 0.1139, "drills": 0.1408}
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
                    "embedded": emb, "gap": gap,
                    "covered_weight": wsum}
        print(f"  {name:<16} probe {wl:8.4f}   embedded {emb:8.4f}   "
              f"gap {gap:+7.4f}  {'OK' if abs(gap) < 0.5 else 'SUSPECT'}")
    out["d0_validation"] = d0

    # ---------------- D1: the loss along the drift direction ----------------
    print()
    print("=" * 78)
    print("D1  THE LOSS ALONG THE DRIFT DIRECTION")
    print("=" * 78)
    print("d = theta(step_1500) - theta(step_1250)")
    print("base = theta(step_1250)")
    alphas_full = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    if args.quick:
        alphas_full = [-1.0, 0.0, 0.5, 1.0, 2.0]
    d_short = {k: sds["step_1500.pt"][k] - sds["step_1250.pt"][k] for k in names}
    base_sd = sds["step_1250.pt"]
    scan = []
    print(f"  {'alpha':>7} {'weighted':>10} {'fineweb-EVAL':>13} "
          f"{'drills-EVAL':>12}")
    for a in alphas_full:
        r = loss_along(net, base_sd, d_short, a, sources_eval)
        scan.append(r)
        print(f"  {a:>7.2f} {r['weighted']:>10.4f} "
              f"{r['per_source'].get('fineweb-EVAL', float('nan')):>13.4f} "
              f"{r['per_source'].get('drills-EVAL', float('nan')):>12.4f}")
    fit = quadratic_fit([r["alpha"] for r in scan],
                        [r["weighted"] for r in scan])
    print()
    print(f"  quadratic fit: curvature 2a = {fit.get('curvature_2a'):.4f}, "
          f"vertex at alpha = {fit.get('vertex_alpha')}")
    print(f"  R2 linear {fit.get('r2_linear'):.5f}   "
          f"R2 quadratic {fit.get('r2_quadratic'):.5f}   "
          f"quadratic better: {fit.get('quadratic_beats_linear')}")
    at0 = [r for r in scan if r["alpha"] == 0.0][0]["weighted"]
    best = min(scan, key=lambda r: r["weighted"])
    print(f"  the minimum is at alpha = {best['alpha']} "
          f"(loss {best['weighted']:.4f}); alpha=0 gives {at0:.4f}")
    print(f"  negative direction (alpha<0) lowers the loss: "
          f"{all(r['weighted'] <= at0 + 1e-6 for r in scan if r['alpha'] < 0)}")

    # ---- the Taylor check: does the gradient KNOW about the ascent? ----
    # dL/dalpha at alpha=0 must equal grad(base) . d. If the finite
    # difference and the gradient disagree, the local geometry is not
    # what the curve says, and every conclusion drawn from the curve is
    # unsafe.
    net.load_state_dict(base_sd)
    g_base = grad_of(net, sources_eval[0][1])
    gd = flat_dot(g_base, d_short)
    nd = flat_norm(d_short)
    ng = flat_norm(g_base)
    quad = fit.get("quadratic")
    b_taylor = quad[1] if quad else float("nan")
    print()
    print(f"  TAYLOR CHECK  grad(base).d = {gd:+.4f}   "
          f"the curve's linear term b = {b_taylor:+.4f}")
    print(f"                |grad| = {ng:.4f}   |d| = {nd:.4f}   "
          f"cos(grad,d) = {gd / (ng * nd) if ng and nd else float('nan'):+.6f}")
    print(f"                (the cosine is tiny because d is a LONG vector;")
    print(f"                 the absolute dot product is what matters)")
    taylor_ok = (quad is not None and abs(gd - b_taylor) < 0.5 * max(abs(b_taylor), 1e-6))
    print(f"                the gradient and the curve AGREE: {taylor_ok}")
    out["d1_along_drift"] = {"scan": scan, "fit": fit,
                             "d_short": "theta(1500)-theta(1250)",
                             "taylor": {"grad_dot_d": gd, "curve_b": b_taylor,
                                        "cos_grad_d": (gd / (ng * nd)
                                                       if ng and nd else None),
                                        "grad_norm": ng, "d_norm": nd,
                                        "agree": bool(taylor_ok)}}
    del g_base
    gc.collect()

    # ---------------- D2: per-group decomposition ----------------
    print()
    print("=" * 78)
    print("D2  WHICH GROUP CARRIES THE ASCENT?")
    print("=" * 78)
    # the group audit: a group that silently swallows parameters is a
    # decomposition that does not decompose.
    print("group audit (parameter counts):")
    for gname in GROUPS:
        keys = slices[gname]
        n_par = sum(sds["step_1000.pt"][k].numel() for k in keys)
        sample = ", ".join(keys[:2])
        print(f"  {gname:<20} {len(keys):>4} tensors  {n_par:>12,} params"
              f"   e.g. {sample}")
    print()
    alphas_group = [-1.0, 1.0] if args.quick else [-1.0, 0.5, 1.0]
    base_loss = [r for r in scan if r["alpha"] == 0.0][0]["weighted"]
    full_rise = None
    groups_scan = {"ALL": {}}
    for a in alphas_group:
        r = loss_along(net, base_sd, d_short, a, sources_eval)
        groups_scan["ALL"][str(a)] = r["weighted"]
        if a == 1.0:
            full_rise = r["weighted"] - base_loss
    print(f"  the full direction at alpha=1 raises the loss by "
          f"{full_rise:+.4f} nats")
    print()

    def fmt(v):
        return f"{v:>10.4f}" if v == v else f"{'-':>10}"

    print(f"  {'group':<20} {'alpha=-1':>10} {'alpha=+0.5':>11} "
          f"{'alpha=+1':>10} {'rise@1':>10} {'%of full':>9}")
    group_results = {}
    for gname in GROUPS:
        keys = slices[gname]
        if not keys:
            continue
        dg = {k: d_short[k] for k in keys}
        row = {}
        for a in alphas_group:
            r = loss_along(net, base_sd, dg, a, sources_eval)
            row[str(a)] = r["weighted"]
        rise = row.get("1.0", float("nan")) - base_loss
        frac = rise / full_rise if full_rise else float("nan")
        group_results[gname] = {"by_alpha": row, "rise_at_1": rise,
                                "fraction_of_full": frac}
        print(f"  {gname:<20} {fmt(row.get('-1.0', float('nan')))} "
              f"{fmt(row.get('0.5', float('nan')))} "
              f"{fmt(row.get('1.0', float('nan')))} {rise:>+10.4f} "
              f"{frac * 100:>8.1f}%")
    out["d2_per_group"] = {"base_loss": base_loss, "full_rise_at_1": full_rise,
                            "groups": group_results}

    # ---------------- D5: the CONTROL - a random direction ----------------
    print()
    print("=" * 78)
    print("D5  THE CONTROL CELL - IS d ACTUALLY A FLAT DIRECTION?")
    print("=" * 78)
    print("A random direction of the SAME LENGTH, scanned the same way.")
    print("If the random direction rises just as much, then the surface")
    print("curves up everywhere and 'flat direction' is not a finding.")
    print("If the random direction rises MUCH more, d is genuinely flat.")
    n_d = flat_norm(d_short)
    ctrl_scans = []
    for seed in (1, 2, 3):
        g = torch.Generator().manual_seed(seed)
        r = {}
        for k in names:
            r[k] = torch.randn(sds["step_1000.pt"][k].shape, generator=g,
                               dtype=torch.float32)
        nr = flat_norm(r)
        scale = n_d / nr if nr else 0.0
        r = {k: v * scale for k, v in r.items()}
        s = []
        for a in (-1.0, 0.0, 1.0, 2.0):
            rr = loss_along(net, base_sd, r, a, sources_eval)
            s.append(rr)
        ctrl_scans.append({"seed": seed, "scan": s,
                           "rise_at_1": s[2]["weighted"] - base_loss,
                           "drop_at_minus1": s[0]["weighted"] - base_loss})
        print(f"  random seed {seed}: alpha=-1 {s[0]['weighted']:8.4f}   "
              f"alpha=0 {s[1]['weighted']:8.4f}   alpha=+1 "
              f"{s[2]['weighted']:8.4f}   alpha=+2 {s[3]['weighted']:8.4f}"
              f"   rise@1 {s[2]['weighted'] - base_loss:+.4f}")
    d_rise = full_rise
    ctrl_rises = [c["rise_at_1"] for c in ctrl_scans]
    ctrl_mean = float(np.mean(ctrl_rises)) if ctrl_rises else float("nan")
    print()
    print(f"  d rises {d_rise:+.4f} nats at alpha=1; the random directions "
          f"rise {ctrl_mean:+.4f} on average")
    print(f"  ratio d/random = {d_rise / ctrl_mean if ctrl_mean else float('nan'):.3f}"
          "   (>1 means d is FLATTER than random)")
    out["d5_random_direction_control"] = {"scans": ctrl_scans,
                                           "d_rise_at_1": d_rise,
                                           "random_mean_rise": ctrl_mean,
                                           "ratio_d_over_random":
                                           (d_rise / ctrl_mean
                                            if ctrl_mean else None)}

    # ---------------- D3: the actual one-step displacement ----------------
    print()
    print("=" * 78)
    print("D3  DOES THE OPTIMISER PUSH ALONG d?")
    print("=" * 78)
    print("(the ACTUAL parameter difference after one real optimizer step)")
    d3 = {}
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
        p = CKPT_DIR / name
        blob = load_blob(p)
        delta, grad = one_step_delta(blob, train_ids)
        blob = None
        gc.collect()
        gnorm = float(grad.pop("__grad_norm__"))
        row = {"grad_norm_preclip": gnorm}
        for label, dd in (("d_short(theta1500-theta1250)", d_short),
                          ("d_long(theta1500-theta1000)",
                           {k: sds["step_1500.pt"][k] - sds["step_1000.pt"][k]
                            for k in names})):
            nd = flat_norm(dd)
            ndelta = flat_norm(delta)
            cos = flat_dot(delta, dd) / (nd * ndelta) if nd and ndelta else None
            row[f"cos_step_{label}"] = cos
        # and the gradient's own alignment with d
        for label, dd in (("d_short", d_short),
                          ("d_long",
                           {k: sds["step_1500.pt"][k] - sds["step_1000.pt"][k]
                            for k in names})):
            nd = flat_norm(dd)
            ng = flat_norm(grad)
            row[f"cos_grad_{label}"] = (flat_dot(grad, dd) / (nd * ng)
                                        if nd and ng else None)
        d3[name] = row
        print(f"  {name:<16} |g|={gnorm:7.3f}  "
              f"cos(step,d_short)={row['cos_step_d_short(theta1500-theta1250)']:+.4f}  "
              f"cos(step,d_long)={row['cos_step_d_long(theta1500-theta1000)']:+.4f}")
        print(f"  {'':<16}          "
              f"cos(grad,d_short)={row['cos_grad_d_short']:+.4f}  "
              f"cos(grad,d_long)={row['cos_grad_d_long']:+.4f}")
        del delta, grad
        gc.collect()
    out["d3_one_step_direction"] = d3

    # ---------------- D4: the gradient-noise census ----------------
    if not args.skip_noise:
        print()
        print("=" * 78)
        print("D4  IS THE GRADIENT NOISE-DOMINATED?")
        print("=" * 78)
        d4 = {}
        for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt"):
            net.load_state_dict(sds[name])
            r = gradient_noise(net, noise_batches)
            d4[name] = r
            print(f"  {name:<16} mean pairwise cosine "
                  f"{r['mean_pairwise_cosine']:+.4f}   median "
                  f"{r['median_pairwise_cosine']:+.4f}   signal fraction "
                  f"{r['signal_fraction']:.4f}   mean |g| "
                  f"{r['mean_grad_norm']:.3f}")
            print(f"  {'':<16} per group: " +
                  "  ".join(f"{g.split('(')[0]} {v:+.3f}"
                            for g, v in r["per_group_mean_cosine"].items()
                            if v is not None))
        out["d4_gradient_noise"] = d4

    # ---------------- the verdict ----------------
    print()
    print("=" * 78)
    print("THE VERDICT")
    print("=" * 78)
    fit = out["d1_along_drift"]["fit"]
    vertex = fit.get("vertex_alpha")
    curvature = fit.get("curvature_2a")
    p1 = vertex is not None and vertex <= 0.0
    p2 = (curvature is not None and curvature > 0 and
          fit.get("quadratic_beats_linear"))
    ctrl = out["d5_random_direction_control"]
    ratio = ctrl.get("ratio_d_over_random")
    # d is FLATTER than a random direction of the same length. This is the
    # control that the whole "flat direction" story depends on.
    p_flat = ratio is not None and ratio < 0.5
    noise = out.get("d4_gradient_noise", {}).get("step_1500.pt", {})
    p4 = (noise.get("mean_pairwise_cosine") is not None and
          noise["mean_pairwise_cosine"] < 0.3)
    fracs = {g: v["fraction_of_full"] for g, v in
             out["d2_per_group"]["groups"].items()}

    print(f"  P1 the drift direction is an ASCENT direction: {p1} "
          f"(vertex alpha = {vertex})")
    print(f"  P2 the surface is CURVED, not tilted:         {p2} "
          f"(2a = {curvature:.4f}, R2 lin {fit['r2_linear']:.5f} vs "
          f"quad {fit['r2_quadratic']:.5f})")
    print(f"  P5 the ascent is NOT carried by one group:    "
          f"{all(abs(f) < 0.9 for f in fracs.values() if f == f)}")
    print(f"     fractions of the full rise: " +
          ", ".join(f"{g.split('(')[0]} {f * 100:+.1f}%"
                    for g, f in fracs.items()))
    print()
    print(f"  CONTROL (D5) is d FLATTER than a random direction of the same")
    print(f"    length? ratio d/random = {ratio:.3f}  "
          f"({'YES - d is genuinely flat' if p_flat else 'NO - d is not special'})")
    if noise:
        print(f"  P4 is the gradient NOISE-DOMINATED? mean pairwise cosine "
              f"{noise['mean_pairwise_cosine']:+.4f}, signal fraction "
              f"{noise['signal_fraction']:.4f}  -> {p4}")
    else:
        p4 = None
    print()
    print("  NOTE on cos(step, d): d is the SUM of ~500 optimizer steps, so")
    print("  a persistent step direction correlates with it by construction.")
    print("  cos(step, d) is therefore NOT evidence that the optimiser is")
    print("  climbing; it is only evidence that the steps are CONSISTENT")
    print("  with each other. The discriminating measurements are D4")
    print("  (gradient noise) and D5 (the random-direction control).")
    print()

    if p1 and p2 and p_flat and p4:
        print("  => THE MECHANISM: a near-random walk on a curved surface,")
        print("     with the walk confined to a FLAT DIRECTION.")
        print("     The optimiser's per-batch gradient is noise-dominated, so")
        print("     its update is close to a random walk of fixed step size;")
        print("     a random walk on a surface with positive curvature has a")
        print("     systematic UPHILL drift (dE[L]/dt ~ H*sigma^2), while")
        print("     every individual step still looks locally downhill.")
        print("     CONSEQUENCE: a smaller learning rate DELAYS the onset")
        print("     (it shrinks sigma^2) but cannot remove it - which is")
        print("     exactly what the re-run at 3e-5 did. The fix is to")
        print("     reduce the VARIANCE of the update, not its size:")
        print("       - a larger effective batch (more gradient accumulation),")
        print("       - or averaging the update direction over many steps.")
    elif p1 and p2 and not p_flat:
        print("  => the ascent is NOT confined to a flat direction: a random")
        print("     direction of the same length rises just as much. The")
        print("     surface curves up EVERYWHERE, and the drift is not")
        print("     special. The mechanism is not 'a flat direction'.")
    elif p1 and p2 and p4 is False:
        print("  => the gradient is NOT noise-dominated (the batches agree),")
        print("     so the random-walk mechanism is falsified. The update")
        print("     direction is CONSISTENT, and the ascent must come from")
        print("     somewhere else - read D3 and D2 again.")
    else:
        print("  => the preregistered pattern is INCOMPLETE. The numbers")
        print("     above are the finding; do not force a story onto them.")

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"wrote {OUT.relative_to(ROOT)}  ({time.time() - t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
