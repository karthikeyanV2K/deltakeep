"""Find WHICH shard leaked, and what the leaked content is.

The corpus gate C3 reports a leak but not its source. This script localises
it: for each (eval shard, train shard) pair it checks whether any eval
window appears verbatim in train, and prints the offending text.

Run:
    py -3.13 scripts/find_leak.py data/v3_smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

SEQ = 256


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3")
    ap.add_argument("--window", type=int, default=256)
    a = ap.parse_args()
    d = Path(a.dir)

    from tokenizers import Tokenizer
    tok_path = d / "tokenizer-32k-digit.json"
    tok = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None

    evals = sorted(d.glob("shard_*_eval_u16.bin"))
    trains = sorted(d.glob("shard_*_train_u16.bin"))
    print(f"{len(evals)} eval shards, {len(trains)} train shards\n")

    rng = random.Random(5)
    total_leaks = 0
    for ep in evals:
        earr = np.memmap(ep, dtype=np.uint16, mode="r")
        if len(earr) < SEQ * 2:
            continue
        # collect a set of eval windows (hash -> bytes)
        probes = []
        n = min(300, max(1, len(earr) // SEQ))
        for _ in range(n):
            s = rng.randrange(0, len(earr) - SEQ)
            probes.append(earr[s:s + SEQ].astype(np.uint16).tobytes())
        probe_set = set(probes)

        for tp in trains:
            tarr = np.memmap(tp, dtype=np.uint16, mode="r")
            if len(tarr) < SEQ * 2:
                continue
            blob = tp.read_bytes()
            hits = [w for w in probe_set if w in blob]
            if hits:
                total_leaks += len(hits)
                print(f"LEAK  {ep.name} -> {tp.name}: "
                      f"{len(hits)}/{len(probe_set)} windows")
                if tok:
                    ids = np.frombuffer(hits[0], dtype=np.uint16)
                    print(f"  text: {tok.decode(ids.tolist())[:200]!r}")

    print(f"\ntotal leaked windows: {total_leaks}")
    if not total_leaks:
        print("no leak found by direct probe (the gate may use a longer tail)")


if __name__ == "__main__":
    main()
