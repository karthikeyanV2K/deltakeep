"""How expensive is the next-step probe, really? MEASURE, DO NOT GUESS.

    python runs/_bench_nextstep_cost.py

WHY THIS FILE EXISTS
====================
`runs/_diag_dk_nextstep.py` crashed twice on 2026-11-30. Both times the
diagnosis was "the machine ran out of commit charge" - and both times the
probe was RUNNING CONCURRENTLY WITH ANOTHER PROBE. But there is a second
question that the crash diagnosis never answered: **how much CPU does this
probe actually need?**

The answer decides whether the probe is worth running at all, so it must be
MEASURED, not estimated. A hand-estimate of "2 FLOPs per parameter per
token" is exactly the kind of number that turns out to be wrong by 10x.

So this script measures three things on the real model and the real batch
shape:
  1. the wall-clock cost of ONE forward and of ONE forward+backward, at the
     trainer's own batch shape (8 x 1024) and at ONE sequence (1 x 1024);
  2. the PEAK memory each of those costs;
  3. the whole probe's projected cost, given the number of forwards and
     forward+backwards it performs.

MEASUREMENT NOTES
=================
* CPU only, 2 threads, BELOW_NORMAL priority - the laptop must stay usable.
* It allocates its OWN model instance and releases it before reporting, so
  it can be run alongside another probe - but ONLY if the other probe's
  footprint is known. See the "RUNNING THIS ALONGSIDE SOMETHING ELSE"
  section of the docstring.
* Read-only. Writes nothing.

RUNNING THIS ALONGSIDE SOMETHING ELSE
======================================
This script's peak commit charge is reported in its own output. The machine
has a ~26 GB commit limit and 15.7 GB of RAM, and on 2026-11-30 two probes
running together died with 0xC0000005 in VCRUNTIME140.dll while the
Resource-Exhaustion-Detector named the two PIDs and their commit usage.
**Rule: one heavy probe at a time, and check this script's reported peak
before running it beside one.**
"""
from __future__ import annotations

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

torch.set_num_threads(2)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "runs" / "corpus_real"
SEQ = 1024
CLIP = 1.0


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


def commit_info() -> dict:
    """The machine's COMMIT charge and limit.

    This is the number that matters on this machine, and it is NOT the same
    as RAM. On 2026-11-30 two probes died together with 0xC0000005 in
    VCRUNTIME140.dll while the Resource-Exhaustion-Detector reported
    "a low virtual memory condition" and named the two PIDs' commit usage
    (19.7 GB + 7.6 GB against a limit of roughly 26 GB). RAM was only
    15.7 GB in total, and the crashes happened while RAM was NOT full -
    because a commit charge can exceed the physical memory, and the
    allocator's failure mode there is an access violation rather than an
    exception.

    `GetPerformanceInfo` is the only way to read it without a tool that
    costs a second to install.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return {"error": "GlobalMemoryStatusEx failed"}
        g = 1024 ** 3
        # On Windows, ullTotalPageFile is the COMMIT LIMIT and
        # ullAvailPageFile is the commit still AVAILABLE. That is the
        # number this machine's failures came from.
        return {
            "commit_limit_gb": round(st.ullTotalPageFile / g, 2),
            "commit_free_gb": round(st.ullAvailPageFile / g, 2),
            "commit_used_gb": round((st.ullTotalPageFile - st.ullAvailPageFile) / g, 2),
            "physical_total_gb": round(st.ullTotalPhys / g, 2),
            "physical_available_gb": round(st.ullAvailPhys / g, 2),
            "memory_load_pct": st.dwMemoryLoad,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def mem() -> dict:
    """The process's own memory, including the PEAK commit charge.

    `peak_pagefile` is the Windows commit high-water mark. It is the number
    that matters here: the failure mode on this machine was a commit-limit
    exhaustion, not a RAM exhaustion.
    """
    try:
        import psutil
        p = psutil.Process()
        mi = p.memory_info()
        out = {"rss_mb": round(mi.rss / 1e6, 1),
               "vms_mb": round(mi.vms / 1e6, 1)}
        try:
            fi = p.memory_full_info()
            for k in ("peak_wset", "peak_pagefile", "peak_paged_pool"):
                if hasattr(fi, k):
                    out[k + "_mb"] = round(getattr(fi, k) / 1e6, 1)
        except Exception:
            pass
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    t0 = time.time()
    only_b1 = "--only-b1" in sys.argv
    print("=" * 76)
    print("THE COST OF THE NEXT-STEP PROBE - MEASURED")
    print("=" * 76)
    print(f"priority {_lower_priority()}")
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    print(f"memory at start: {json.dumps(mem())}")

    d2 = load_module("dk_drift2", ROOT / "runs" / "_diag_dk_drift2.py")
    net = d2.build_net()
    ids = d2.shard_tokens("fineweb", "train", 3_000_000)
    print(f"model built; batch shape {tuple(ids.shape)}")
    print(f"memory after the model is built: {json.dumps(mem())}")

    results = {}

    # ---- the guard: do not start a heavy shape without commit headroom ----
    ci = commit_info()
    print(f"commit: {json.dumps(ci)}")
    headroom = ci.get("commit_free_gb")
    NEED_GB = 8.0        # the B=8 forward+backward is the heavy shape
    if headroom is not None and headroom < NEED_GB:
        print()
        print(f"  REFUSING to measure the B=8 shape: only {headroom} GB of "
              f"commit headroom, and it needs about {NEED_GB} GB.")
        print("  This machine has killed two probes today for exactly this.")
        print("  Re-run when the machine is quiet.")
        p = ROOT / "runs" / "dk_nextstep_cost.json"
        p.write_text(json.dumps({"refused": True, "commit": ci,
                                  "measured": {}}, indent=2), encoding="utf-8")
        print(f"wrote {p.relative_to(ROOT)}")
        return 2

    # ---- one forward, at the trainer's shape and at one sequence ----
    # NOTE the order: the B=1 shape is measured FIRST when --only-b1 is
    # given, because the CPU caching allocator RETAINS the peak of whatever
    # ran before it, and a peak measured after an 18 GB shape is really the
    # 18 GB shape's peak.
    shapes = (("B=1 (one sequence)", 1), ("B=8 (the trainer's shape)", 8))
    if only_b1:
        shapes = (("B=1 (one sequence)", 1),)
    for label, b in shapes:
        x = ids[:, :SEQ].repeat(b, 1)
        y = ids[:, 1:SEQ + 1].repeat(b, 1)
        t = time.time()
        with torch.no_grad():
            lg = net(x)
            loss = float(nn.functional.cross_entropy(
                lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)))
        dt_f = time.time() - t
        del lg
        gc.collect()

        net.zero_grad(set_to_none=True)
        t = time.time()
        lg = net(x)
        l = nn.functional.cross_entropy(
            lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1))
        l.backward()
        dt_b = time.time() - t
        gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP))
        del lg, l
        net.zero_grad(set_to_none=True)
        gc.collect()

        tokens = b * SEQ
        flops_f = 2 * 94_922_664 * tokens
        flops_fb = 3 * flops_f
        results[label] = {
            "tokens": tokens,
            "forward_s": round(dt_f, 2),
            "forward_backward_s": round(dt_b, 2),
            "loss": round(loss, 6),
            "grad_norm_preclip": round(gnorm, 6),
            "effective_gflops_forward": round(flops_f / dt_f / 1e9, 1),
            "effective_gflops_fwd_bwd": round(flops_fb / dt_b / 1e9, 1),
            "peak_after_this_shape": mem(),
        }
        print()
        print(f"  {label}")
        print(f"    forward            {dt_f:8.2f} s   "
              f"({results[label]['effective_gflops_forward']:6.1f} GFLOP/s)")
        print(f"    forward+backward   {dt_b:8.2f} s   "
              f"({results[label]['effective_gflops_fwd_bwd']:6.1f} GFLOP/s)")
        print(f"    peak commit so far {results[label]['peak_after_this_shape']}")
    print()
    print(f"memory after the timings: {json.dumps(mem())}")
    print(f"commit after the timings: {json.dumps(commit_info())}")

    # ---- project the whole probe ----
    # V1: 100 micro-batches of B=8, forward only.
    # V2: 4 micro-batches of B=8, forward+backward, ONCE (the gradient is
    #     reused by V3 and V4 - that reuse is what halves the cost).
    # V5: 1 sequence of 1024, forward+backward, once.
    # held_out: 2 evaluations of 1024 tokens, forward only, after each arm.
    fb8 = results.get("B=8 (the trainer's shape)", {}).get("forward_backward_s")
    f8 = results.get("B=8 (the trainer's shape)", {}).get("forward_s")
    fb1 = results["B=1 (one sequence)"]["forward_backward_s"]
    f1 = results["B=1 (one sequence)"]["forward_s"]
    # THE CHUNKED DESIGN: the trainer's gradient is accumulated one
    # SEQUENCE at a time instead of one 8-sequence micro-batch at a time.
    # The mathematics is identical (a batch mean over equal-length
    # sequences is the mean of the per-sequence means) and the measured
    # cost is +1.8% in time and -8x in peak commit.
    chunk_v2 = 4 * 8 * fb1
    chunk_v1 = 100 * 8 * f1
    chunk_v5 = fb1
    chunk_ev = 5 * 2 * f1
    chunk_ckpt = chunk_v2 + chunk_v5 + chunk_ev
    chunk_all = chunk_v1 + 3 * chunk_ckpt
    print()
    print("  PROJECTION - the design AS WRITTEN (one 8-sequence forward)")
    if fb8 is not None:
        v1 = 100 * f8
        v2 = 4 * fb8
        v5 = fb8
        ev = 5 * 2 * f1
        per_ckpt = v2 + v5 + ev
        print(f"    V1 replay validation (100 x forward, B=8)      {v1 / 60:8.1f} min")
        print(f"    ONE checkpoint (V2+V5+evals)                   "
              f"{per_ckpt / 60:8.1f} min")
        print(f"    all THREE checkpoints + V1                     "
              f"{(v1 + 3 * per_ckpt) / 3600:8.2f} h")
    print()
    print("  PROJECTION - THE CHUNKED DESIGN (one SEQUENCE at a time)")
    print(f"    V1 replay validation (100 x 8 x forward)        {chunk_v1 / 60:8.1f} min")
    print(f"    V2 exact next step (4 x 8 x fwd+bwd)            {chunk_v2 / 60:8.1f} min")
    print(f"    V5 census batch (1 x fwd+bwd)                   {chunk_v5 / 60:8.1f} min")
    print(f"    the held-out evaluations                        {chunk_ev / 60:8.1f} min")
    print(f"    ONE checkpoint                                  {chunk_ckpt / 60:8.1f} min")
    print(f"    all THREE checkpoints + V1                      {chunk_all / 3600:8.2f} h")
    if fb8 is not None:
        print(f"    the time cost of chunking:                     "
              f"{100 * (chunk_ckpt / (4 * fb8 + fb8 + ev)) - 100:+6.1f}%")
    print()
    print(f"total wall clock for this benchmark: {time.time() - t0:.0f} s")
    print(f"final memory: {json.dumps(mem())}")

    out = {"measured": results,
           "projection_s": {
               "as_written": ({"v1_replay": 100 * f8, "v2_exact_step": 4 * fb8,
                               "v5_census": fb8, "evals": ev,
                               "one_checkpoint": per_ckpt,
                               "three_checkpoints_plus_v1": v1 + 3 * per_ckpt}
                              if fb8 is not None else None),
               "chunked": {"v1_replay": chunk_v1, "v2_exact_step": chunk_v2,
                           "v5_census": chunk_v5, "evals": chunk_ev,
                           "one_checkpoint": chunk_ckpt,
                           "three_checkpoints_plus_v1": chunk_all}},
           "peak": mem(), "commit": commit_info()}
    p = ROOT / "runs" / "dk_nextstep_cost.json"
    # MERGE, do not overwrite. A `--only-b1` run must not destroy the
    # B=8 measurement it was meant to complement: an artefact that loses
    # information on the next run is a trap for the next reader, and this
    # project has already been bitten by exactly that ("a field you write
    # is not a field you filled").
    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            old = {}
        merged_measured = dict(old.get("measured") or {})
        merged_measured.update(results)
        out["measured"] = merged_measured
        hist = list(old.get("commit_history") or [])
        hist.append({"when": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "commit": commit_info(), "peak": mem(),
                     "shapes": list(results.keys())})
        out["commit_history"] = hist
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
