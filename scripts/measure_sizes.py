"""MEASURE the 96M model's real step time - do not assume 3x.

WHY THIS EXISTS
---------------
`scripts/budget_steps.py` recommended "96M at ~3x the 305M's throughput",
but that 3x was an ASSUMPTION, not a measurement. The whole pretrain plan
depends on it, so it must be measured.

We measure it the same way the real run measures it: the SAME hard
effective-batch contract (32,768 tokens/step), the SAME accumulation, the
SAME autocast, on the SAME GPU. A timing test that uses a different batch
shape would not transfer.

WHAT WE MEASURE
---------------
  1. params of each config (96M vs 305M)
  2. micro-step time for each config (batch 8, seq 1024)
  3. derived optimizer-step time (micro x accum)
  4. derived effective tok/s
  5. tokens affordable in 24h and in 30h

Run:
    py -3.13 scripts/measure_sizes.py
    py -3.13 scripts/measure_sizes.py --micro 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = os.environ.get("XAI_ROOT", "X:/Ai/Temp/deltakeep")
SEQ = 1024
TOK_PER_STEP = 32_768


def build(model_name: str):
    """Build a model with a given config. XAI_MODEL must be set first."""
    os.environ["XAI_MODEL"] = model_name
    # force a fresh import of the config-dependent modules
    for m in ("model", "retention"):
        sys.modules.pop(m, None)
    sys.path.insert(0, ROOT + "/model")
    from model import DeltaKeepHybrid
    return DeltaKeepHybrid()


def bench(model, batch: int, micro: int, device: str,
          amp_dtype, steps: int = 3, ckpt: bool = False) -> dict:
    """Benchmark with automatic batch fallback on OOM.

    The 305M needs ~16GB (2xT4); the local 3050 has 6GB. So we try the
    requested batch and halve it until it fits, and if it still does not
    fit we switch on GRADIENT CHECKPOINTING (the `--ckpt-on` flag the real
    trainer uses for the 305M).

    The ACCUMULATION is recomputed so the effective batch stays at
    32,768 tokens/step - the hard contract in train/loop.py. That keeps
    the measurement TRANSFERABLE: what we measure is the per-token cost,
    not the micro-batch shape.
    """
    while True:
        try:
            return _bench_once(model, batch, micro, device, amp_dtype,
                               steps, ckpt)
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
            torch.cuda.empty_cache()
            if not ckpt and batch <= 1:
                ckpt = True
                print("    OOM at batch 1 -> gradient checkpointing ON")
                continue
            if batch <= 1:
                raise
            batch = max(1, batch // 2)
            print(f"    OOM -> batch {batch}")


def _bench_once(model, batch: int, micro: int, device: str,
                amp_dtype, steps: int, ckpt: bool = False) -> dict:
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, 32000, (batch, SEQ), device=device)
    y = torch.randint(0, 32000, (batch, SEQ), device=device)

    def fwd():
        logits = model(x, use_ckpt=ckpt) if ckpt else model(x)
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))

    # warmup (CUDA graph/allocator/cudnn autotune)
    for _ in range(2):
        opt.zero_grad()
        with torch.autocast(device, amp_dtype):
            loss = fwd()
        loss.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad()
        with torch.autocast(device, amp_dtype):
            loss = fwd()
        loss.backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    vram = (torch.cuda.max_memory_allocated() / 1e9
            if device == "cuda" else 0.0)
    accum = max(1, TOK_PER_STEP // (batch * SEQ))
    step_s = dt * accum
    return {
        "batch": batch,
        "grad_ckpt": ckpt,
        "micro_s": round(dt, 4),
        "accum": accum,
        "step_s": round(step_s, 2),
        "eff_tok_s": round(TOK_PER_STEP / step_s, 1),
        "vram_gb": round(vram, 2),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--micro", type=int, default=3, help="timed iterations")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--only", default="",
                    help="measure ONE config (96M|305m) - use this so each "
                         "runs in a fresh process and the memory is clean")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = torch.bfloat16 if a.amp == "bf16" else torch.float16
    print(f"device {device}  amp {a.amp}  batch {a.batch}  seq {SEQ}")
    print(f"effective batch contract {TOK_PER_STEP:,} tokens/step")
    print()

    results = {}
    configs = (("", "96M (default)"), ("305m", "305M"))
    if a.only:
        configs = tuple(c for c in configs if a.only.lower() in c[1].lower()
                        or a.only.lower() in c[0].lower())
    for name, label in configs:
        m = build(name)
        r = bench(m, a.batch, a.micro, device, amp_dtype)
        results[label] = r
        print(f"{label:16s} params {r['params_m']:>7.1f}M  "
              f"batch {r['batch']}  ckpt {r['grad_ckpt']}  "
              f"micro {r['micro_s']:>6.3f}s  accum {r['accum']}  "
              f"step {r['step_s']:>6.1f}s  "
              f"eff {r['eff_tok_s']:>8.1f} tok/s  "
              f"vram {r['vram_gb']:.2f} GB")
        del m
        if device == "cuda":
            torch.cuda.empty_cache()

    print()
    print("=" * 72)
    print("WHAT FITS, PER CONFIG")
    print("=" * 72)
    for label, r in results.items():
        for hours in (24.0, 30.0):
            steps = int(hours * 3600 / r["step_s"])
            tok = steps * TOK_PER_STEP
            print(f"  {label:16s} {hours:>4.0f}h -> {steps:>6,} steps = "
                  f"{tok/1e6:>5.0f}M tokens")
        print()

    if "96M (default)" in results and "305M" in results:
        a96 = results["96M (default)"]["eff_tok_s"]
        a305 = results["305M"]["eff_tok_s"]
        print(f"  THROUGHPUT RATIO 96M/305M = {a96/a305:.2f}x")
        print(f"  (the earlier 3x assumption is now MEASURED, not guessed)")
        print()
        for label, r in results.items():
            steps = int(24 * 3600 / r["step_s"])
            print(f"  {label:16s} 24h -> {steps*TOK_PER_STEP/1e6:.0f}M tokens "
                  f"-> {steps:,} steps")
        print()
        print("  4 accounts x 24h, parallel arms:")
        for label, r in results.items():
            steps = int(24 * 3600 / r["step_s"])
            print(f"    {label:16s} {steps*TOK_PER_STEP/1e6:.0f}M per arm, "
                  f"x4 = {steps*TOK_PER_STEP*4/1e9:.2f}B total")

    out = Path(ROOT) / "runs" / "size_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # merge with any previous run so per-config processes accumulate
    all_res = {}
    if out.exists():
        try:
            all_res = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            all_res = {}
    all_res.update(results)
    out.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
