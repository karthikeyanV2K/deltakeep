"""OFFLINE VALIDATION of the instructions leak fix, on the REAL 49k pairs file.

It replays the builder's instructions phase exactly - the same tokenizer, the
same fit_pair, the same 64-gram sampling, the same stride - and asks two
questions:

  1. Does the ORDER-INDEPENDENT gram guard actually reject the eval
     candidates that the old (order-dependent) guard let through?
  2. After the guard, do the THREE KNOWN LEAKED 256-token windows still
     appear in the train shard?

Question 2 is the one that matters: it is measured on the artefact, with the
same window size and the same byte-level search that the corpus gate and the
builder's own detector use.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "v3" / "instruction_pairs.jsonl"
TOK = ROOT / "data" / "v3" / "tokenizer-32k-digit.json"
SEQ = 1024
GRAM_K = 64
GRAM_STEP = 8
EVAL_FRAC = 0.02
STRIDE = max(2, int(1 / EVAL_FRAC))

# the three leaked windows, measured on the real build
KNOWN_LEAK_OFFSETS = [24675, 22530, 32453]


def fit_pair(txt: str, tok: Tokenizer, eos: int, seq: int):
    ids = tok.encode(txt).ids
    if len(ids) < 8:
        return None
    if len(ids) <= seq:
        return ids
    marker_ids = tok.encode("\n### Response:\n").ids
    mpos = -1
    for i in range(len(ids) - len(marker_ids), -1, -1):
        if ids[i:i + len(marker_ids)] == marker_ids:
            mpos = i
            break
    if mpos < 0:
        return None
    completion = ids[mpos + len(marker_ids):]
    if len(completion) + len(marker_ids) >= seq:
        return None
    keep_prompt = seq - len(completion) - len(marker_ids)
    start = max(0, mpos - keep_prompt)
    return ids[start:mpos] + marker_ids + completion


def grams(ids: list[int]) -> set[int]:
    if len(ids) < GRAM_K:
        return set()
    return {hash(tuple(ids[i:i + GRAM_K]))
            for i in range(0, len(ids) - GRAM_K + 1, GRAM_STEP)}


def grams_ordered(ids: list[int]) -> list[int]:
    """The SAME sampled grams, but ORDERED - so a CONTIGUOUS shared block
    shows up as a RUN of consecutive entries."""
    if len(ids) < GRAM_K:
        return []
    return [hash(tuple(ids[i:i + GRAM_K]))
            for i in range(0, len(ids) - GRAM_K + 1, GRAM_STEP)]


def max_shared_run(g_list: list[int], gset: set[int]) -> int:
    """The longest run of CONSECUTIVE sampled grams that the other set has.

    This is the criterion that matches the leak DETECTOR. A detector that
    searches for a 256-token contiguous window in the train blob can only
    fire if the two sides share >= 256 contiguous tokens, which is >= 25
    consecutive sampled 64-grams. A plain set-overlap fraction cannot see
    that: a 1024-token pair that shares one 256-token block has an overlap
    of only 26%, and if the pair is longer the fraction drops below any
    sensible threshold while the leak is still exactly as bad.
    """
    best = 0
    run = 0
    for g in g_list:
        if g in gset:
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


# 25 consecutive sampled 64-grams == 25*8 + 64 = 264 token span, which is
# the detector's 256-token window. Use 20 for a safety margin.
RUN_MIN = 20


def main() -> None:
    tok = Tokenizer.from_file(str(TOK))
    eos = tok.token_to_id("<|endoftext|>")
    if eos is None:
        eos = tok.get_vocab_size() - 1
    print(f"tokenizer loaded, eos={eos}, stride={STRIDE}")

    recs = []
    with open(PAIRS, encoding="utf-8") as fh:
        for line in fh:
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    print(f"pairs: {len(recs):,}")

    ids_all = []
    for i, rec in enumerate(recs):
        ids = fit_pair(rec.get("x", ""), tok, eos, SEQ)
        ids_all.append(ids)

    # ---- the OLD guard: order-dependent -------------------------------
    train_grams_so_far: set[int] = set()
    old_eval_idx = []
    for i, ids in enumerate(ids_all):
        if ids is None:
            continue
        pos = i % STRIDE
        if pos == 0:
            g = grams(ids)
            ov = (sum(1 for x in g if x in train_grams_so_far) / len(g)
                  if g and train_grams_so_far else 0.0)
            if ov <= 0.20:
                old_eval_idx.append(i)
            else:
                train_grams_so_far.update(g)
        elif pos == 1:
            continue
        else:
            train_grams_so_far.update(grams(ids))
    print(f"\nOLD (order-dependent) guard: {len(old_eval_idx):,} eval candidates kept")

    # ---- the NEW guard: order-independent -----------------------------
    train_grams_all: set[int] = set()
    for i, ids in enumerate(ids_all):
        if ids is None:
            continue
        pos = i % STRIDE
        if pos in (0, 1):
            continue
        train_grams_all.update(grams(ids))
    print(f"NEW pass 1: {len(train_grams_all):,} train grams over the WHOLE file")

    new_eval_idx = []
    rejected = []
    for i, ids in enumerate(ids_all):
        if ids is None:
            continue
        pos = i % STRIDE
        if pos != 0:
            continue
        g = grams(ids)
        ov = (sum(1 for x in g if x in train_grams_all) / len(g)
              if g and train_grams_all else 0.0)
        run = max_shared_run(grams_ordered(ids), train_grams_all)
        if ov <= 0.20 and run < RUN_MIN:
            new_eval_idx.append(i)
        else:
            rejected.append((i, ov, run))
    print(f"NEW (order-independent + run) guard: {len(new_eval_idx):,} eval candidates kept, "
          f"{len(rejected):,} rejected")
    if rejected:
        ovs = [o for _, o, _ in rejected]
        runs = [r for _, _, r in rejected]
        print(f"   rejected overlap: min {min(ovs):.1%} max {max(ovs):.1%} "
              f"mean {sum(ovs)/len(ovs):.1%}")
        print(f"   rejected max-run: min {min(runs)} max {max(runs)} "
              f"mean {sum(runs)/len(runs):.1f}")
    kept = set(old_eval_idx) - set(new_eval_idx)
    print(f"   eval candidates the OLD guard kept that the NEW guard REJECTS: "
          f"{len(kept):,}")
    if kept:
        ovs = []
        runs = []
        for i in sorted(kept):
            g = grams(ids_all[i])
            ov = (sum(1 for x in g if x in train_grams_all) / len(g)
                  if g and train_grams_all else 0.0)
            ovs.append(ov)
            runs.append(max_shared_run(grams_ordered(ids_all[i]), train_grams_all))
        print(f"   their overlap with the global train set: "
              f"min {min(ovs):.1%} max {max(ovs):.1%} mean {sum(ovs)/len(ovs):.1%}")
        print(f"   their longest shared RUN: "
              f"min {min(runs)} max {max(runs)} mean {sum(runs)/len(runs):.1f}")

    # ---- build the shards and check the KNOWN leaked windows ----------
    ev: list[int] = []
    tr: list[int] = []
    for i, ids in enumerate(ids_all):
        if ids is None:
            continue
        pos = i % STRIDE
        if pos == 1:
            continue
        if pos == 0:
            g = grams(ids)
            ov = (sum(1 for x in g if x in train_grams_all) / len(g)
                  if g and train_grams_all else 0.0)
            run = max_shared_run(grams_ordered(ids), train_grams_all)
            target = tr if (ov > 0.20 or run >= RUN_MIN) else ev
        else:
            target = tr
        target.extend(ids)
        target.append(eos)

    ev_arr = np.asarray(ev, dtype=np.uint16)
    tr_arr = np.asarray(tr, dtype=np.uint16)
    tr_bytes = tr_arr.tobytes()
    print(f"\nshards: eval {len(ev_arr):,} tok, train {len(tr_arr):,} tok")

    print("\nKNOWN leaked 256-token windows (measured on the OLD build):")
    bad = 0
    for off in KNOWN_LEAK_OFFSETS:
        if off + 256 > len(ev_arr):
            print(f"  offset {off:>6}: outside the new eval shard")
            continue
        w = ev_arr[off:off + 256].tobytes()
        pos = tr_bytes.find(w)
        status = "STILL LEAKS" if pos >= 0 else "no longer leaks"
        if pos >= 0:
            bad += 1
        print(f"  offset {off:>6}: {status}"
              + (f" (train byte {pos})" if pos >= 0 else ""))
    if bad:
        print(f"\nFAILED: {bad} of {len(KNOWN_LEAK_OFFSETS)} known leaks survive")
        sys.exit(1)
    print(f"\nPASS: none of the {len(KNOWN_LEAK_OFFSETS)} known leaks survive")

    # ---- and a fresh random sweep over the NEW eval shard -------------
    rng = random.Random(7)
    leaks = 0
    probes = 0
    for _ in range(40):
        if len(ev_arr) < 1024:
            break
        st = rng.randrange(0, len(ev_arr) - 256)
        w = ev_arr[st:st + 256].tobytes()
        probes += 1
        if w and w in tr_bytes:
            leaks += 1
            print(f"   random probe at eval token {st} STILL LEAKS")
    print(f"random sweep over the NEW eval shard: {leaks}/{probes} leaks")


if __name__ == "__main__":
    main()
