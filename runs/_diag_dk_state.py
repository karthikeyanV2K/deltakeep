"""WHY does the deltakeep pretrain diverge? A ZERO-GPU mechanism probe.

THE QUESTION
============
Three pretrain arms at LR 3e-4 diverged (loss -> 25-50 nats). The 5,444-step
re-run at LR 3e-5 ALSO diverged (G0l fired at step 1530). So lowering the
learning rate moved the ONSET later; it did not remove it.

The divergence MECHANISM is still not established. The leading hypothesis is
an unbounded retention state, and the code supports it:

  model/retention.py:129   S = tot * S + matmul((kh * wi).T, vh)
      - a decay term (`tot`) but NO subtraction term. This is a gated linear
        attention state, NOT a delta rule - despite the docstring.
      - `q` and `k` are l2-normalised (line 39 `_l2`), but `v` is RAW
        (line 72: `v = qkv[:, :, 2].float()`). So the write magnitude is
        unbounded.
  model/retention.py:132   y = self.norm(self.out(out * g))
      - the read goes through an RMSNorm, which is SCALE-INVARIANT. The
        output cannot blow up; only the state behind it can.

THE PRIZE
=========
This probe costs 0 GPU-hours. It decides which expensive run comes next:
  - if the state is unbounded, the fix is ARCHITECTURAL and no learning rate
    will ever fix it (another 12 GPU-hours at a lower LR would be wasted);
  - if the state is bounded, the state hypothesis is dead and the next run
    should hunt elsewhere (and this hypothesis gets closed, in public).

PREREGISTERED PREDICTIONS (written BEFORE any measurement)
===========================================================
H1  BOUNDED-STATE HYPOTHESIS SUPPORTED.
    The Frobenius norm of the retention state, measured on REAL corpus
    tokens, GROWS MONOTONICALLY across the checkpoints
    step_1000 -> step_1250 -> step_1500, and the largest layer/head exceeds
    the bound of 200 that `model/check_real.py` G5 asserts.

H2  BOUNDED-STATE HYPOTHESIS KILLED.
    The state norm does NOT grow monotonically, OR it stays under 200. Then
    the unbounded-state hypothesis is false and is closed as a negative
    result.

H3  THE EXISTING G5 GATE IS SCOPE-BLIND.
    `model/check_real.py` G5 ("state norm max over 10k steps, bound 200")
    passes, because it measures a RANDOMLY INITIALISED model on RANDOM NOISE.
    The 2x2 separates the two causes:
        random-init + noise      -> passes (this is what the gate sees)
        random-init + real acts  -> ?
        trained    + noise       -> ?
        trained    + real acts   -> ?
    If only the trained+real cell fails, the gate was measuring the wrong
    thing: TRAINING and INPUT DISTRIBUTION, not the architecture.

CONTROL CELL (mandatory)
========================
A random-init model, same code, same input, must NOT show the growth. If it
does, the growth is a property of the architecture at initialisation and the
"training made it worse" reading is wrong.

MEASUREMENT NOTES
=================
* CPU only. `torch.set_num_threads(2)` and `os.nice(5)` - the laptop must not
  be saturated.
* fp32, no autocast: the probe measures the model, not the optimiser's
  numerics.
* The checkpoint blob is {"model": ..., "opt": ..., "step": ...}. Only the
  model weights are used; the optimiser state is discarded.
* Every model sees the IDENTICAL token batch (fixed byte offset), so the
  comparison is controlled.

Usage:
    python runs/_diag_dk_state.py            # everything
    python runs/_diag_dk_state.py --quick    # fewer recurrent steps

Read-only. Writes one JSON summary to runs/dk_state_probe.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

def _lower_priority() -> str:
    """Drop this process's priority so the laptop is not saturated.

    `os.nice` is POSIX-only; on Windows the equivalent is the process
    priority class. The user's rule: background CPU work runs at low
    priority with 2 threads.
    """
    try:
        os.nice(5)
        return "os.nice(5)"
    except (AttributeError, OSError):
        pass
    try:
        import ctypes
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        return "Win32 BELOW_NORMAL_PRIORITY_CLASS"
    except Exception as e:                       # pragma: no cover
        return f"could not lower the priority ({type(e).__name__}: {e})"


PRIORITY = _lower_priority()

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

import torch.nn as nn  # noqa: E402

# ---- import the REAL model classes by file path (no look-alikes) ---------
_spec = importlib.util.spec_from_file_location(
    "dk_model", ROOT / "model" / "model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dk_model"] = _mod
_spec.loader.exec_module(_mod)
DeltaKeepHybrid = _mod.DeltaKeepHybrid
ATTN_LAYERS = set(_mod.ATTN_LAYERS)
N_LAYERS = _mod.N_LAYERS
RET_LAYERS = [i for i in range(N_LAYERS) if i not in ATTN_LAYERS]

CKPT_DIR = ROOT / "runs" / "s13_output" / "ckpts"
# THE REAL CORPUS - the published shards the kernels actually trained on.
#
# `data/v3` on this machine was REBUILT with a different tokenizer after the
# corpus was published (local tokenizer sha 80dcf7e3... vs the published
# 73472b5c...). Feeding the local ids to the model measures a DIFFERENT
# function: it produced a uniform ~10.07-nat loss on four of five sources
# (which cannot be reconciled with the checkpoint's own 6.1354-nat training
# loss) and NaN on three slices. Those were ARTEFACTS OF THE WRONG IDS.
# `runs/_fetch_real_corpus.py` downloads the published shards and records
# every sha256 in runs/corpus_real/manifest.json.
CORPUS_DIR = ROOT / "runs" / "corpus_real"
SEQ = 1024
G5_BOUND = 200.0          # the bound model/check_real.py G5 asserts
OUT = ROOT / "runs" / "dk_state_probe.json"

torch.set_num_threads(2)
torch.manual_seed(13)


# ----------------------------------------------------------------------
# the corpus
# ----------------------------------------------------------------------
def real_tokens(shard: str, offset: int, n: int = SEQ) -> torch.Tensor:
    """A FIXED slice of a REAL corpus shard, as token ids.

    `train/dataset.py` memmaps the shard as uint16 and takes [p:p+seq+1];
    the input is arr[p:p+seq] and the target is arr[p+1:p+seq+1].

    Returns shape (1, n+1): the last token is the target of the last input.
    """
    path = CORPUS_DIR / f"shard_{shard}_train_u16.bin"
    arr = np.memmap(str(path), dtype=np.uint16, mode="r")
    chunk = np.asarray(arr[offset:offset + n + 1], dtype=np.int64)
    return torch.from_numpy(chunk).unsqueeze(0)


def real_tokens_eval(shard: str, offset: int = 0, n: int = SEQ) -> torch.Tensor:
    """A FIXED slice of a HELD-OUT (eval) corpus shard.

    The training loop never reads the eval shards, so a loss measured here
    is a generalisation measure, not a restatement of the training loss.
    """
    path = CORPUS_DIR / f"shard_{shard}_eval_u16.bin"
    arr = np.memmap(str(path), dtype=np.uint16, mode="r")
    chunk = np.asarray(arr[offset:offset + n + 1], dtype=np.int64)
    return torch.from_numpy(chunk).unsqueeze(0)


# ----------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------
def load_model(state_dict=None, seat: bool = False):
    net = DeltaKeepHybrid(seat=seat)
    if state_dict is not None:
        net.load_state_dict(state_dict)
    net.eval()
    return net


def load_checkpoint(path: pathlib.Path):
    """Load only the MODEL weights out of the training blob.

    The blob also carries the Adam state (2x the parameter count) which is
    not needed here; it is dropped as soon as it is in memory.
    """
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = blob["model"]
    meta = {"step": blob.get("step"), "train_loss": blob.get("loss"),
            "seed": blob.get("seed"), "seat": blob.get("seat"),
            "stage": blob.get("stage")}
    del blob
    return sd, meta


# ----------------------------------------------------------------------
# E1 - the chunked forward (the TRAINING path) on real tokens
# ----------------------------------------------------------------------
def probe_forward_per_layer(net, ids: torch.Tensor) -> dict:
    """E1, but keeping one record PER retention layer.

    (The first version of this function used a single dict for all layers and
    therefore kept only the last one. That is exactly the project's
    "a diagnostic must be derived from the executed operation" failure mode
    caught in the act, so the per-layer version is the one that ships.)
    """
    B, T = ids.shape
    x_in = ids[:, :-1]
    y_in = ids[:, 1:]

    per: dict[int, dict] = {i: {} for i in RET_LAYERS}
    handles = []

    def make(i):
        def hook_ret(mod, inp, out):
            y, S = out
            Sf = S.detach().float()
            per[i]["S_fro_per_head"] = \
                Sf.pow(2).sum(dim=(-1, -2)).sqrt().reshape(-1).tolist()
            per[i]["S_max"] = Sf.abs().max().item()
            per[i]["rms_post"] = y.detach().float().pow(2).mean().sqrt().item()

        def hook_out(mod, inp, out):
            per[i]["rms_pre"] = inp[0].detach().float().pow(2).mean().sqrt().item()

        def hook_qkv(mod, inp, out):
            o = out.detach().float()          # (B,T,3D)
            D = o.shape[-1] // 3
            v = o[:, :, 2 * D:3 * D]
            per[i]["max_v"] = v.abs().max().item()
            per[i]["rms_v"] = v.pow(2).mean().sqrt().item()
            per[i]["rms_q"] = o[:, :, 0:D].pow(2).mean().sqrt().item()

        # the three gates, read from the Linear that produces their logits
        def hook_gate_a(mod, inp, out):
            gamma = net.blocks[i].mix.gamma.detach().float()
            a = gamma.view(1, 1, -1) * torch.sigmoid(out.detach().float())
            per[i]["mean_a"] = a.mean().item()
            per[i]["max_a"] = a.max().item()

        def hook_gate_b(mod, inp, out):
            b = torch.sigmoid(out.detach().float())
            per[i]["mean_b"] = b.mean().item()

        def hook_gate_o(mod, inp, out):
            g = torch.sigmoid(out.detach().float())
            per[i]["mean_g"] = g.mean().item()

        return hook_ret, hook_out, hook_qkv, hook_gate_a, hook_gate_b, hook_gate_o

    for i in RET_LAYERS:
        mix = net.blocks[i].mix
        hr, ho, hq, ha, hb, hg = make(i)
        handles.append(mix.register_forward_hook(hr))
        handles.append(mix.out.register_forward_hook(ho))
        handles.append(mix.qkv.register_forward_hook(hq))
        handles.append(mix.gate_a.register_forward_hook(ha))
        handles.append(mix.gate_b.register_forward_hook(hb))
        handles.append(mix.gate_o.register_forward_hook(hg))

    with torch.no_grad():
        logits = net(x_in)

    for h in handles:
        h.remove()

    loss = nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), y_in.reshape(-1)).item()

    for i in RET_LAYERS:
        r = per[i]
        r["S_fro_max"] = max(r["S_fro_per_head"]) if r["S_fro_per_head"] else 0.0
        r["S_fro_mean"] = (sum(r["S_fro_per_head"]) / len(r["S_fro_per_head"])
                           if r["S_fro_per_head"] else 0.0)
        # the scale factor the scale-invariant RMSNorm divides out
        r["gain"] = r["rms_pre"] / r["rms_post"] if r.get("rms_post") else None
        r["over_G5"] = r["S_fro_max"] > G5_BOUND
    return {"loss": loss, "layers": per}


# ----------------------------------------------------------------------
# E2 - the G5 gate, with its SCOPE varied (the 2x2)
# ----------------------------------------------------------------------
def capture_layer_inputs(net, ids: torch.Tensor, layer: int) -> torch.Tensor:
    """The REAL activations that enter retention layer `layer`:
    `b.n1(x)`, the normalised block input, on real corpus tokens."""
    got: list = []
    h = net.blocks[layer].n1.register_forward_hook(
        lambda m, inp, out: got.append(out.detach().float()))
    with torch.no_grad():
        net(ids[:, :-1])
    h.remove()
    return got[0][0]      # (T, D)


def g5_state_bound(net, layer: int, stream: torch.Tensor,
                   steps: int = 10000) -> tuple[float, list]:
    """`model/check_real.py` G5's measurement, verbatim in method:
    replay a stream of block inputs through the layer's OWN recurrence and
    record the max Frobenius norm of the state.

    Returns (max_norm, trace) where trace is [(step, norm), ...].
    """
    mix = net.blocks[layer].mix
    st = None
    mx = 0.0
    trace = []
    n = stream.shape[0]
    with torch.no_grad():
        for i in range(steps):
            _, st = mix.step(stream[i % n].unsqueeze(0), st)
            if i % 250 == 0:
                nrm = st.norm().item()
                mx = max(mx, nrm)
                trace.append((i, nrm))
    nrm = st.norm().item()
    mx = max(mx, nrm)
    trace.append((steps, nrm))
    return mx, trace


# ----------------------------------------------------------------------
# E3 - the full model's OWN streaming path over real tokens
# ----------------------------------------------------------------------
def probe_stream(net, ids: torch.Tensor, every: int = 64) -> dict:
    """Feed real tokens through `DeltaKeepHybrid.step_token` - the O(1)
    streaming path with state carry - and watch the retention state grow.

    This is the path a long-running inference actually takes, and it is the
    path in which an unbounded state would show its growth most plainly.
    """
    states = [None] * N_LAYERS
    acache = [None] * N_LAYERS
    trace = []
    t0 = time.time()
    with torch.no_grad():
        for pos, tok in enumerate(ids[0].tolist()):
            logits, states, acache = net.step_token(tok, states, acache, pos)
            if pos % every == 0 or pos == ids.shape[1] - 1:
                norms = []
                for i in RET_LAYERS:
                    s = states[i]
                    norms.append(float(s.norm()) if s is not None else 0.0)
                trace.append({"pos": pos, "state_norms": norms,
                              "max": max(norms)})
    return {"trace": trace, "seconds": time.time() - t0,
            "final_max": trace[-1]["max"], "first_max": trace[0]["max"]}


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="fewer recurrent steps (smoke, not the real probe)")
    ap.add_argument("--skip-stream", action="store_true")
    args = ap.parse_args()
    rec_steps = 2000 if args.quick else 10000

    print("=" * 78)
    print("deltakeep divergence - the zero-GPU mechanism probe")
    print("=" * 78)
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, "
          f"priority {PRIORITY}, retention layers {RET_LAYERS}, "
          f"G5 bound |S| < {G5_BOUND}")
    print()

    # the fixed, controlled inputs
    fw = real_tokens("fineweb", 1_000_000)
    dr = real_tokens("drills", 1_000_000)
    fw_e = real_tokens_eval("fineweb")
    dr_e = real_tokens_eval("drills")
    print(f"fixed real batch: fineweb {tuple(fw.shape)} drills {tuple(dr.shape)} "
          f"| held-out: fineweb {tuple(fw_e.shape)} drills {tuple(dr_e.shape)}")

    models = []
    # the control cell: a freshly initialised model, same code
    torch.manual_seed(13)
    models.append(("random-init (control)", load_model(None), None))

    ckpts = []
    for name in ("step_1000.pt", "step_1250.pt", "step_1500.pt", "latest.pt"):
        p = CKPT_DIR / name
        if p.exists():
            ckpts.append((name, p))
    for name, p in ckpts:
        print(f"loading {name} ...", flush=True)
        sd, meta = load_checkpoint(p)
        net = load_model(sd)
        print(f"  {name}: step={meta['step']} train_loss={meta['train_loss']} "
              f"seed={meta['seed']} seat={meta['seat']}")
        models.append((name, net, meta))
        del sd

    out = {"torch": torch.__version__, "g5_bound": G5_BOUND,
           "recurrent_steps": rec_steps,
           "models": {}}

    # ---------------- E1: the chunked training path ----------------
    print()
    print("=" * 78)
    print("E1  THE CHUNKED TRAINING PATH, REAL TOKENS (fp32, CPU)")
    print("=" * 78)
    print("TRAIN shards (what the model was trained on) and EVAL shards")
    print("(held out - the training loop never reads them).")
    print()
    print(f"{'model':<24} {'shard':<12} {'loss':>9} {'max|S|':>10} "
          f"{'mean|S|':>9} {'gain':>8} {'max|v|':>9} {'mean_a':>8} {'mean_b':>8} "
          f"{'mean_g':>8} {'G5?':>6}")
    e1 = {}
    for name, net, meta in models:
        for cname, ids in (("fineweb", fw), ("drills", dr),
                           ("fineweb-EVAL", fw_e), ("drills-EVAL", dr_e)):
            r = probe_forward_per_layer(net, ids)
            e1[f"{name}|{cname}"] = r
            smax = max(v["S_fro_max"] for v in r["layers"].values())
            smean = sum(v["S_fro_mean"] for v in r["layers"].values()) / len(r["layers"])
            gain = sum(v["gain"] for v in r["layers"].values() if v["gain"]) / len(r["layers"])
            mv = max(v["max_v"] for v in r["layers"].values())
            ma = sum(v.get("mean_a", 0) for v in r["layers"].values()) / len(r["layers"])
            mb = sum(v.get("mean_b", 0) for v in r["layers"].values()) / len(r["layers"])
            mg = sum(v.get("mean_g", 0) for v in r["layers"].values()) / len(r["layers"])
            over = any(v["over_G5"] for v in r["layers"].values())
            print(f"{name:<24} {cname:<12} {r['loss']:>9.4f} {smax:>10.3f} "
                  f"{smean:>9.3f} {gain:>8.4f} {mv:>9.2f} {ma:>8.4f} {mb:>8.4f} "
                  f"{mg:>8.4f} {'OVER' if over else 'under':>6}")
    out["e1"] = e1

    # ---------------- E2: the G5 gate, scope varied ----------------
    print()
    print("=" * 78)
    print("E2  THE G5 GATE'S OWN MEASUREMENT, WITH ITS SCOPE VARIED")
    print("=" * 78)
    print("(model/check_real.py G5: max |S| over 10k recurrent steps, bound 200)")
    print()
    e2 = {}
    layer = RET_LAYERS[0]
    noise = torch.randn(SEQ, 768) * 0.5
    conditions = [("random-init + random noise (the gate's scope)", models[0][1], noise)]
    if len(models) > 1:
        real_acts = capture_layer_inputs(models[1][1], fw, layer)
        trained = models[-1][1]
        conditions.append(("trained + random noise", trained, noise))
        # `real_acts` is (T, D); `real_acts[0]` is (D,) and indexing it
        # again yields a SCALAR, which is what crashed `_proj` with
        # "expected 3, got 1". Pass the whole (T, D) stream.
        conditions.append(("trained + real activations", trained, real_acts))
        conditions.append(("random-init + real activations", models[0][1], real_acts))
    print(f"{'condition':<46} {'layer':>5} {'max|S|':>10} {'G5':>7}")
    for cname, net, stream in conditions:
        mx, trace = g5_state_bound(net, layer, stream, rec_steps)
        e2[cname] = {"layer": layer, "max_norm": mx, "trace": trace,
                     "over_G5": mx > G5_BOUND}
        print(f"{cname:<46} {layer:>5} {mx:>10.3f} "
              f"{'FAIL' if mx > G5_BOUND else 'PASS':>7}")
    out["e2"] = e2

    # ---------------- E3: the full streaming path ----------------
    if not args.skip_stream:
        print()
        print("=" * 78)
        print("E3  THE FULL STREAMING PATH OVER REAL TOKENS (state carry)")
        print("=" * 78)
        e3 = {}
        for name, net, meta in models:
            r = probe_stream(net, fw, every=128)
            e3[name] = r
            t = r["trace"]
            print(f"{name:<24} |S|max at pos {t[0]['pos']:>5} = {t[0]['max']:>9.3f}"
                  f"   at pos {t[-1]['pos']:>5} = {t[-1]['max']:>9.3f}"
                  f"   ratio {t[-1]['max'] / max(t[0]['max'], 1e-9):>8.3f}"
                  f"   ({r['seconds']:.0f}s)")
        out["e3"] = e3

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---------------- the verdict ----------------
    print()
    print("=" * 78)
    print("THE VERDICT")
    print("=" * 78)
    tr = [m for m in models if m[0] != "random-init (control)"]
    # de-duplicate latest.pt == step_1500.pt if they carry the same step
    seen = {}
    for name, net, meta in tr:
        seen[meta["step"]] = (name, net)
    ordered = [seen[k] for k in sorted(seen)]

    for cname in ("fineweb", "drills", "fineweb-EVAL", "drills-EVAL"):
        series = []
        for name, net in ordered:
            r = e1[f"{name}|{cname}"]
            series.append((meta if False else name,
                           max(v["S_fro_max"] for v in r["layers"].values()),
                           r["loss"]))
        print(f"  {cname}:")
        for name, smax, loss in series:
            print(f"    {name:<16} max|S| = {smax:>10.3f}   loss = {loss:>8.4f}")
        vals = [s[1] for s in series]
        mono = all(b >= a for a, b in zip(vals, vals[1:]))
        losses = [s[2] for s in series]
        loss_rises = all(b >= a for a, b in zip(losses, losses[1:]))
        print(f"    state norm monotonically non-decreasing: {mono}")
        print(f"    loss monotonically non-decreasing:      {loss_rises}")
        if mono and any(v > G5_BOUND for v in vals):
            print("    => H1 SUPPORTED: the state grows and it breaks the G5 bound.")
            print("       The fix must be ARCHITECTURAL. No learning rate fixes")
            print("       an unbounded state; another LR sweep would be wasted.")
        elif mono:
            print("    => the state grows but stays under the G5 bound of 200.")
            print("       Growth is real; the bound is not the mechanism.")
        else:
            print("    => H2: the state does NOT grow monotonically. The")
            print("       unbounded-state hypothesis is KILLED and is closed.")
        print()

    ctrl = e1.get("random-init (control)|fineweb")
    if ctrl:
        cmax = max(v["S_fro_max"] for v in ctrl["layers"].values())
        print(f"  CONTROL: the random-init model's max|S| on the same real")
        print(f"  tokens = {cmax:.3f}. "
              f"{'The growth is caused by TRAINING, not by the architecture at init.' if cmax < G5_BOUND else 'The architecture is already at the bound at init.'}")
        print()

    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
