"""WHY does the deltakeep pretrain diverge? The census and the ONE-STEP CAUSAL TEST.

WHAT E1 ALREADY ESTABLISHED (runs/_diag_dk_state.py, 0 GPU-hours)
==================================================================
* The held-out loss rises MONOTONICALLY across the checkpoints
  (fineweb-EVAL 10.73 -> 11.70 -> 12.62; drills-EVAL 3.57 -> 3.71 -> 4.24)
  while the RANDOM-INIT control does not move. The model is getting worse on
  data it has never seen, and on fineweb it goes PAST the random baseline.
* The retention state grows monotonically (max |S| 8.62 -> 9.09 -> 13.02)
  but NEVER approaches the G5 bound of 200. The "the state explodes" form of
  the unbounded-state hypothesis is DEAD.
* The WRITE magnitude grows monotonically (max |v| 4.90 -> 7.13 -> 9.36).
* The READ magnitude FALLS (the scale-invariant RMSNorm divides out a
  shrinking factor: 0.0235 -> 0.0199 -> 0.0179). The state accumulates mass
  that the queries do not read.

WHAT THIS SCRIPT ADDS
======================
C0  VALIDATION. A probe that cannot reproduce the training loss is a
    look-alike. The mix-weighted loss over the local sources must land on
    the checkpoint's OWN embedded training loss.
C1  THE ADAM-STATE CENSUS. The checkpoints carry the optimiser state. The
    effective per-step displacement is lr * m_hat / (sqrt(v_hat) + eps);
    with betas=(0.9, 0.98) the second moment has a ~50-step window, so a
    sudden gradient change can make the update OVERSHOOT. Measure the
    distribution of that ratio, per parameter group, per checkpoint.
C2  THE LOGIT CENSUS. The head is TIED to the embedding. If the embedding
    grows, the logits saturate, the softmax flattens, and cross-entropy
    rises - a completely different mechanism from the retention state.
C4  THE ONE-STEP CAUSAL TEST. Take each checkpoint, run ONE real optimizer
    step exactly as the training loop does (AdamW, betas (0.9,0.98),
    wd 0.01, grad clip 1.0, lr 3e-5), and measure the held-out loss before
    and after. If one step makes held-out loss WORSE, the optimiser is not
    merely failing to help - it is actively destroying the model.
    Controls: lr/10 (is it the step SIZE?) and lr=0 (is it the
    DIRECTION?). If lr=0 does nothing and lr/10 does less damage than lr,
    the damage is caused by step SIZE. If lr/10 does the SAME damage, the
    direction itself is bad.

PREREGISTERED PREDICTIONS
==========================
P1  The probe reproduces the training loss (C0). If not, everything else
    here is void.
P2  The Adam update ratio |m_hat|/(sqrt(v_hat)+eps) GROWS across the
    checkpoints for some parameter group (C1). If it does, the optimiser's
    effective step size is growing - a self-amplifying channel, because
    with beta2=0.98 v_hat lags a gradient change.
P3  The tied embedding/head grows and the softmax entropy FALLS (C2). If so
    the logits are saturating and the loss floor is being raised by the
    head, not by the retention state.
P4  One optimizer step from step_1500 makes the held-out loss WORSE (C4).
    If yes, the divergence has a reproducible one-step cause and the next
    run must change the OPTIMISER or the ARCHITECTURE, not the corpus.
    If one step is harmless, then the damage needs the accumulated
    trajectory and the next run must change something else.

Read-only with respect to the checkpoints: they are never written.
Usage:
    python runs/_diag_dk_census.py
"""
from __future__ import annotations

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
# THE REAL CORPUS - the published shards the kernels actually trained on.
# `data/v3` was rebuilt with a DIFFERENT tokenizer after publication (local
# sha 80dcf7e3... vs published 73472b5c...), so the local ids are a
# different function's inputs. See runs/_fetch_real_corpus.py.
CORPUS_DIR = ROOT / "runs" / "corpus_real"
SEQ = 1024
LR = 3e-5
BETAS = (0.9, 0.98)
WD = 0.01
CLIP = 1.0
OUT = ROOT / "runs" / "dk_census.json"

# the exact corpus mix the kernel logged
MIX = {"fineweb": 0.4555, "python": 0.1139, "wikipedia": 0.1139,
       "instructions": 0.0621, "stories": 0.1139, "drills": 0.1408}

torch.set_num_threads(2)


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


def shard_tokens(shard: str, split: str, offset: int, n: int = SEQ):
    p = CORPUS_DIR / f"shard_{shard}_{split}_u16.bin"
    if not p.exists():
        return None
    arr = np.memmap(str(p), dtype=np.uint16, mode="r")
    chunk = np.asarray(arr[offset:offset + n + 1], dtype=np.int64)
    return torch.from_numpy(chunk).unsqueeze(0)


def build_net(state_dict=None):
    net = DeltaKeepHybrid(seat=False)
    if state_dict is not None:
        net.load_state_dict(state_dict)
    net.eval()
    return net


def load_blob(path: pathlib.Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def eval_loss(net, ids) -> float:
    with torch.no_grad():
        logits = net(ids[:, :-1])
        return nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1)).item()


# ----------------------------------------------------------------------
# C0 - validation: reproduce the training loss from the corpus mix
# ----------------------------------------------------------------------
def c0_validation(net, embedded_loss: float) -> dict:
    """The mix-weighted loss over the local sources must land on the
    checkpoint's OWN embedded training loss.

    The `python` source has no local shard, so 11.39% of the mix is
    missing; the comparison is therefore expected to be close but not
    exact, and the gap is reported.
    """
    per = {}
    weighted = 0.0
    covered = 0.0
    for src, w in MIX.items():
        ids = shard_tokens(src, "train", 1_000_000)
        if ids is None:
            per[src] = None
            continue
        l = eval_loss(net, ids)
        per[src] = l
        weighted += w * l
        covered += w
    # renormalise to the covered weight so the comparison is like-for-like
    weighted_covered = weighted / covered if covered else float("nan")
    return {"per_source": per, "covered_weight": covered,
            "weighted_covered_loss": weighted_covered,
            "embedded_train_loss": embedded_loss,
            "gap": (weighted_covered - embedded_loss) if covered else None,
            "note": "the published corpus has all six sources; `covered` "
                    "should be 1.0 and the comparison exact"}


# ----------------------------------------------------------------------
# C1 - the Adam-state census
# ----------------------------------------------------------------------
def c1_adam_census(net, opt_state) -> dict:
    """The effective per-step displacement is lr * m_hat/(sqrt(v_hat)+eps).
    Measure the distribution of that ratio per parameter group."""
    names = [n for n, _ in net.named_parameters()]
    st = opt_state["state"] if "state" in opt_state else opt_state
    groups: dict[str, dict] = {}
    global_ratio = []
    for i, name in enumerate(names):
        s = st.get(i)
        if not s or "exp_avg" not in s:
            continue
        m = s["exp_avg"].detach().float()
        v = s["exp_avg_sq"].detach().float()
        b1, b2 = BETAS
        step = float(s["step"]) if "step" in s else 1.0
        # bias correction, exactly as Adam does it
        c1_ = 1.0 - b1 ** step
        c2_ = 1.0 - b2 ** step
        m_hat = m / c1_
        v_hat = v / c2_
        ratio = (m_hat.abs() / (v_hat.sqrt() + 1e-8)).flatten()
        g = groups.setdefault(group_of(name), {"n_params": 0, "ratio": []})
        g["n_params"] += ratio.numel()
        g["ratio"].append(ratio)
        global_ratio.append(ratio)
        g.setdefault("_names", []).append(name)

    out = {}
    for gname, g in groups.items():
        r = torch.cat(g["ratio"])
        out[gname] = {
            "n_params": int(r.numel()),
            "mean_ratio": r.mean().item(),
            "median_ratio": r.median().item(),
            "p99_ratio": torch.quantile(r[: min(r.numel(), 2_000_000)].float(),
                                        0.99).item(),
            "max_ratio": r.max().item(),
            "frac_ratio_gt_1": (r > 1).float().mean().item(),
            "frac_ratio_gt_10": (r > 10).float().mean().item(),
        }
    gr = torch.cat(global_ratio)
    out["ALL"] = {
        "n_params": int(gr.numel()),
        "mean_ratio": gr.mean().item(),
        "median_ratio": gr.median().item(),
        "p99_ratio": torch.quantile(gr[: min(gr.numel(), 2_000_000)].float(),
                                    0.99).item(),
        "max_ratio": gr.max().item(),
        "frac_ratio_gt_1": (gr > 1).float().mean().item(),
        "frac_ratio_gt_10": (gr > 10).float().mean().item(),
    }
    # the parameter norms, especially the TIED embed/head
    pn = {}
    for gname in ("embed(tied head)", "retention", "attn", "mlp", "norms"):
        tot = 0.0
        cnt = 0
        for n, p in net.named_parameters():
            if group_of(n) == gname:
                tot += float(p.detach().float().pow(2).sum())
                cnt += p.numel()
        pn[gname] = {"l2": tot ** 0.5, "rms": (tot / max(cnt, 1)) ** 0.5}
    out["param_norms"] = pn
    return out


# ----------------------------------------------------------------------
# C2 - the logit census
# ----------------------------------------------------------------------
def c2_logits(net, ids) -> dict:
    with torch.no_grad():
        logits = net(ids[:, :-1]).float()
    lp = torch.log_softmax(logits, dim=-1)
    p = lp.exp()
    ent = -(p * lp).sum(-1)
    return {
        "logit_max_abs": logits.abs().max().item(),
        "logit_std": logits.std().item(),
        "logit_max_minus_min": (logits.max(-1).values -
                                logits.min(-1).values).mean().item(),
        "entropy_mean": ent.mean().item(),
        "uniform_entropy": float(np.log(logits.shape[-1])),
        "max_prob_mean": p.max(-1).values.mean().item(),
    }


# ----------------------------------------------------------------------
# C4 - the one-step causal test
# ----------------------------------------------------------------------
def c4_one_step(net, opt, lr: float, train_ids, eval_ids,
                weight_decay: float = WD) -> dict:
    """ONE optimizer step, exactly as the training loop does it, then
    re-measure the held-out loss."""
    before = eval_loss(net, eval_ids)
    net.zero_grad(set_to_none=True)
    logits = net(train_ids[:, :-1])
    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        train_ids[:, 1:].reshape(-1))
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP))
    for g in opt.param_groups:
        g["lr"] = lr
    opt.step()
    net.zero_grad(set_to_none=True)
    after = eval_loss(net, eval_ids)
    return {"lr": lr, "held_out_before": before, "held_out_after": after,
            "delta": after - before, "grad_norm_preclip": gnorm,
            "clip_scale": min(1.0, CLIP / max(gnorm, 1e-12))}


# ----------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    print("=" * 78)
    print("deltakeep divergence - the census and the one-step causal test")
    print("=" * 78)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    print(f"optimiser: AdamW lr={LR} betas={BETAS} wd={WD} clip={CLIP}")
    print()

    train_ids = shard_tokens("fineweb", "train", 3_000_000)
    eval_ids = shard_tokens("fineweb", "eval", 0)
    drills_eval = shard_tokens("drills", "eval", 0)
    print(f"train batch fineweb@{3_000_000}, eval batch fineweb-EVAL, "
          f"drills-EVAL")

    results = {}
    ckpts = [("step_1000.pt", 1000), ("step_1250.pt", 1250),
             ("step_1500.pt", 1500)]
    for fname, step in ckpts:
        p = CKPT_DIR / fname
        if not p.exists():
            print(f"MISSING {p}")
            continue
        print("=" * 78)
        print(f"CHECKPOINT {fname}  (embedded step {step})")
        print("=" * 78)
        blob = load_blob(p)
        net = build_net(blob["model"])
        opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=BETAS,
                                weight_decay=WD)
        opt.load_state_dict(blob["opt"])
        embedded = blob.get("loss")
        r = {"step": step, "embedded_train_loss": embedded}

        # ---- C0 validation ----
        c0 = c0_validation(net, embedded)
        r["c0_validation"] = c0
        print("C0  VALIDATION - the probe vs the checkpoint's own loss")
        for s, l in c0["per_source"].items():
            if l is not None:
                print(f"      {s:<14} loss {l:>8.4f}   (mix weight "
                      f"{MIX[s]:.4f})")
        print(f"      mix-weighted over the covered {c0['covered_weight']:.4f}:"
              f" {c0['weighted_covered_loss']:.4f}")
        print(f"      the checkpoint's OWN embedded training loss: "
              f"{embedded:.4f}")
        print(f"      gap: {c0['gap']:+.4f} nats")
        print()

        # ---- C1 Adam census ----
        c1 = c1_adam_census(net, opt.state_dict()["state"])
        r["c1_adam"] = c1
        print("C1  THE ADAM-STATE CENSUS - |m_hat|/(sqrt(v_hat)+eps)")
        print(f"      {'group':<20} {'n':>12} {'mean':>9} {'median':>9} "
              f"{'p99':>10} {'max':>12} {'%>1':>7} {'%>10':>7}")
        for gname in ("ALL", "embed(tied head)", "retention", "attn", "mlp",
                      "norms"):
            if gname not in c1:
                continue
            g = c1[gname]
            print(f"      {gname:<20} {g['n_params']:>12} "
                  f"{g['mean_ratio']:>9.4f} {g['median_ratio']:>9.4f} "
                  f"{g['p99_ratio']:>10.3f} {g['max_ratio']:>12.3f} "
                  f"{g['frac_ratio_gt_1']*100:>6.2f}% "
                  f"{g['frac_ratio_gt_10']*100:>6.2f}%")
        print("      parameter norms (L2):")
        for gname, v in c1["param_norms"].items():
            print(f"        {gname:<20} L2 {v['l2']:>10.2f}  "
                  f"rms {v['rms']:>8.5f}")
        print()

        # ---- C2 logits ----
        c2 = c2_logits(net, eval_ids)
        r["c2_logits"] = c2
        print("C2  THE LOGIT CENSUS (held-out fineweb)")
        print(f"      max|logit| {c2['logit_max_abs']:.3f}   std "
              f"{c2['logit_std']:.3f}   mean(max-min) "
              f"{c2['logit_max_minus_min']:.3f}")
        print(f"      softmax entropy {c2['entropy_mean']:.4f} nats "
              f"(uniform = {c2['uniform_entropy']:.4f})   mean max-prob "
              f"{c2['max_prob_mean']:.4f}")
        print()

        # ---- C4 the one-step causal test ----
        # snapshot so every variant starts from the SAME state
        snap_model = copy.deepcopy(net.state_dict())
        snap_opt = copy.deepcopy(opt.state_dict())
        variants = [("lr as trained (3e-5)", LR),
                    ("lr/10", LR / 10.0),
                    ("lr=0 (control: gradient only, no step)", 0.0)]
        c4 = []
        print("C4  THE ONE-STEP CAUSAL TEST")
        print("      one REAL optimizer step, then the held-out loss")
        print(f"      {'variant':<42} {'before':>8} {'after':>8} {'delta':>9} "
              f"{'|g|':>9} {'clip':>7}")
        for label, lr in variants:
            net.load_state_dict(snap_model)
            opt.load_state_dict(snap_opt)
            t = c4_one_step(net, opt, lr, train_ids, eval_ids)
            t["variant"] = label
            t["drills_eval_after"] = eval_loss(net, drills_eval)
            c4.append(t)
            print(f"      {label:<42} {t['held_out_before']:>8.4f} "
                  f"{t['held_out_after']:>8.4f} {t['delta']:>+9.4f} "
                  f"{t['grad_norm_preclip']:>9.3f} {t['clip_scale']:>7.3f}")
        # the held-out drills loss after each variant
        base_drills = eval_loss(net, drills_eval)
        print(f"      (held-out drills loss before the steps: {base_drills:.4f})")
        r["c4_one_step"] = c4
        del snap_model, snap_opt
        gc.collect()

        results[fname] = r
        del blob, net, opt
        gc.collect()
        print()

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ---------------- the verdict ----------------
    print("=" * 78)
    print("THE VERDICT")
    print("=" * 78)
    for fname, r in results.items():
        c0 = r["c0_validation"]
        c1 = r["c1_adam"]
        c2 = r["c2_logits"]
        c4 = {c["variant"]: c for c in r["c4_one_step"]}
        full = c4["lr as trained (3e-5)"]
        tenth = c4["lr/10"]
        zero = c4["lr=0 (control: gradient only, no step)"]
        print(f"  {fname}")
        print(f"    P1 validation: gap {c0['gap']:+.4f} nats vs the "
              f"checkpoint's own loss "
              f"({'OK' if abs(c0['gap']) < 0.5 else 'SUSPECT'})")
        print(f"    P2 Adam ratio (ALL): mean {c1['ALL']['mean_ratio']:.4f}, "
              f"p99 {c1['ALL']['p99_ratio']:.3f}, max "
              f"{c1['ALL']['max_ratio']:.3f}, "
              f"{(c1['ALL']['frac_ratio_gt_10']*100):.3f}% above 10")
        print(f"    P3 logits: entropy {c2['entropy_mean']:.4f} of "
              f"{c2['uniform_entropy']:.4f} uniform; max|logit| "
              f"{c2['logit_max_abs']:.2f}; tied embed L2 "
              f"{c1['param_norms']['embed(tied head)']['l2']:.2f}")
        print(f"    P4 one step at lr 3e-5: held-out "
              f"{full['held_out_before']:.4f} -> {full['held_out_after']:.4f} "
              f"({full['delta']:+.4f})")
        print(f"       lr/10: {tenth['delta']:+.4f}    lr=0 control: "
              f"{zero['delta']:+.4f}")
        if full["delta"] > 0.001 and tenth["delta"] < full["delta"]:
            print("       => the damage scales with the STEP SIZE: the "
                  "direction is")
            print("          survivable at a smaller step. The optimiser's "
                  "step")
            print("          SIZE is the problem.")
        elif full["delta"] > 0.001 and abs(tenth["delta"] - full["delta"]) < 0.001:
            print("       => the damage does NOT scale with the step size: "
                  "the")
            print("          DIRECTION itself is bad.")
        elif full["delta"] <= 0.001:
            print("       => one step is harmless. The damage needs the "
                  "accumulated")
            print("          trajectory.")
        print()

    print(f"wrote {OUT.relative_to(ROOT)}  ({time.time()-t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
