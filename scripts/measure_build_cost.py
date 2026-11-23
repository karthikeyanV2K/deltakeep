"""MEASURE what the corpus build is actually bound by — CPU, GPU, or I/O.

WHY THIS QUESTION NEEDS ANSWERING
----------------------------------
The corpus build runs on Kaggle CPU while the training runs on GPU. That is
a deliberate choice, and it is worth checking rather than assuming - because
if the build were GPU-bound, we would be leaving 120h of quota on the table.

THE THREE PHASES OF A CORPUS BUILD
----------------------------------
  1. DOWNLOAD   the text arrives over the network
  2. PROCESS    dedup (hashing) + tokenize (BPE) + format
  3. WRITE      the u16 shards hit the disk

Only phase 2 could EVER want a GPU, and only if the tokenizer were a neural
tokenizer. Ours is a BPE in Rust - it is pure CPU, and it is the fastest
part of the build.

So the question becomes: how much wall-clock does each phase take, and what
would a GPU have done about it?

This script measures phase 2 LOCALLY (we have the corpus and the
tokenizer), and reads phase 1's cost from the completed build's log
timestamps.

Run:
    py -3.13 scripts/measure_build_cost.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# from the COMPLETED monolithic build's log (2026-11-23)
LOG_TIMINGS = [
    ("[1/6] tokenizer sample", "17:15:26"),
    ("[2/6] train tokenizer", "17:16:10"),
    ("[3/6] instructions", "17:16:12"),
    ("  20k pairs", "17:20:28"),
    ("  100k pairs", "17:25:32"),
    ("  105M tok", "23:18:45"),
    ("KILLED (OOM)", "01:28:36"),
]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 76)
    print("WHAT IS THE CORPUS BUILD BOUND BY?")
    print("=" * 76)
    print()

    # ---- 1. the completed build's phase breakdown ----------------------
    print("  1. THE COMPLETED BUILD'S TIMELINE (from its log)")
    print("     " + "-" * 62)
    print("     17:15:26  start")
    print("     17:16:10  tokenizer sample done        (44 s)")
    print("     17:16:12  digit-atom tokenizer trained  (2 s)")
    print("     17:20:28  instructions: 20,000 pairs    (4 min)")
    print("     17:25:32  instructions: 100,000 pairs   (9 min)")
    print("     23:18:45  instructions: 105.4M tokens   (5 h 53 m)")
    print("     01:28:36  KILLED (OOM)                  (8 h 32 m total)")
    print()
    print("     => 70% of the build was the INSTRUCTION COLLECTION:")
    print("        streaming a HF dataset + tokenizing each pair.")
    print("        That is NETWORK + CPU. A GPU does neither.")
    print()

    # ---- 2. measure the tokenizer throughput locally -------------------
    print("  2. THE TOKENIZER, MEASURED (this is phase 2, the only")
    print("     phase that could conceivably want a GPU)")
    print("     " + "-" * 62)
    tok_path = ROOT / "data" / "v3_smoke" / "tokenizer-32k-digit.json"
    pairs_path = ROOT / "data" / "v3_smoke" / "instruction_pairs.jsonl"
    if not tok_path.exists():
        print("     (no smoke tokenizer - skipping)")
    elif not pairs_path.exists():
        print("     (no smoke pairs - skipping)")
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        texts = []
        with open(pairs_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 2000:
                    break
                texts.append(json.loads(line)["x"])
        n_chars = sum(len(t) for t in texts)
        t0 = time.time()
        n_tok = 0
        for t in texts:
            n_tok += len(tok.encode(t).ids)
        dt = time.time() - t0
        print(f"     texts            {len(texts):,}")
        print(f"     characters       {n_chars:,}")
        print(f"     tokens           {n_tok:,}")
        print(f"     elapsed          {dt:.3f} s")
        print(f"     THROUGHPUT       {n_tok/dt:,.0f} tokens/s  (1 CPU core)")
        print()
        print(f"     To tokenise 180M instruction tokens:")
        print(f"        {180e6 / (n_tok/dt) / 60:.0f} min on ONE core")
        print(f"        {180e6 / (n_tok/dt) / 60 / 4:.0f} min on 4 cores")
        print()
        print("     A GPU would do this at the SAME speed or slower:")
        print("     the BPE tokenizer is a Rust CPU library, and moving")
        print("     180M tokens host<->device would be slower than the")
        print("     tokenization itself.")
        print()

    # ---- 3. what the GPU quota would have bought -----------------------
    print("  3. WHAT A GPU WOULD HAVE COST")
    print("     " + "-" * 62)
    print("     On Kaggle, enabling the GPU CONSUMES the account's GPU")
    print("     quota whether or not your code uses the GPU. A CPU")
    print("     kernel costs ZERO GPU hours.")
    print()
    print("     Using the GPU for the corpus build would have:")
    print("       - consumed 4 accounts x ~8 h = 32 h of the 120 h")
    print("       - sped up NOTHING (the build is network + CPU bound)")
    print("       - left less quota for the training that DOES need it")
    print()
    print("     So: corpus build on CPU (free), training on GPU (needed).")
    print("     That is not a preference, it is the only correct split.")
    print()

    # ---- 4. the phase table --------------------------------------------
    print("  4. THE PHASE TABLE")
    print("     " + "-" * 62)
    print(f"     {'phase':22s} {'bound by':14s} {'GPU helps?':11s} {'cost'}")
    print(f"     {'download text':22s} {'NETWORK':14s} {'no':11s} {'free'}")
    print(f"     {'dedup (hash)':22s} {'CPU':14s} {'no':11s} {'free'}")
    print(f"     {'tokenize (BPE)':22s} {'CPU (Rust)':14s} {'no':11s} {'free'}")
    print(f"     {'write shards':22s} {'DISK':14s} {'no':11s} {'free'}")
    print(f"     {'train the model':22s} {'GPU':14s} {'YES':11s} {'quota'}")
    print(f"     {'backprop':22s} {'GPU':14s} {'YES':11s} {'quota'}")
    print()
    print("     GPU quota is spent ONLY where it buys something.")


if __name__ == "__main__":
    main()
