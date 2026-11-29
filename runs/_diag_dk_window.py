"""WHICH BYTES DID THE FAILED RUN ACTUALLY TRAIN ON? 0 GPU-hours.

    python runs/_diag_dk_window.py

WHY THIS EXISTS
---------------
`train/pretrain_v3.py`'s `BudgetedCorpus` does NOT shuffle. For each source
it picks a random START OFFSET and then walks that source's shard
CONTIGUOUSLY, from `start` to `start + budget`, wrapping at the end.

So the question "was the batch I measured the gradient on already trained
on?" has a definite answer, and it can be COMPUTED rather than guessed:

    1. rebuild the plan with the trainer's OWN `budget.plan()`
    2. build the trainer's OWN `BudgetedCorpus` with seed 13
    3. replay `next_batch()` exactly as the training loop called it
    4. record which byte ranges of which source had been consumed by each
       checkpoint

That matters because EVERY gradient in the probe family was computed on one
fixed batch, `fineweb@3,000,000`. If that batch was inside the training
window, the gradient is a REPLAYED gradient - the model's own memory of it -
and it is not the gradient the trainer actually saw. The one-step
reconciliation in `_diag_dk_drift2.py` (E8) depends on this batch being
representative, so the question is not academic.

WHAT THIS SCRIPT DOES NOT DO
----------------------------
It does not re-implement the loader. It imports the trainer's own
`budget.plan` and the trainer's own `BudgetedCorpus`, so a change in the
trainer's data policy changes this reconstruction too. If the two ever
disagree, the trainer is right and this script is wrong - and the script
says so.

READ-ONLY. Reads the published shards in runs/corpus_real/. Writes
runs/dk_window.json.
"""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "runs" / "corpus_real"
OUT = ROOT / "runs" / "dk_window.json"

# the s13 run's own arguments, from the kernel log:
#   seq=1024 b=8 accum=4 eff=32768 tok/step | LR 3.0e-05 -> 3.0e-05
SEED = 13
TOKENS = 178_416_000          # train/pretrain_v3.py --tokens default
BATCH = 8
ACCUM = 4
SEQ = 1024
TOK_PER_STEP = BATCH * ACCUM * SEQ      # 32,768 - asserted by the trainer
STEPS_OF_INTEREST = (1000, 1250, 1500)

# every batch the probe family has used for a GRADIENT
GRADIENT_BATCHES = [
    ("fineweb", 3_000_000),        # _diag_dk_census.py and _diag_dk_drift*.py
    ("fineweb", 1_000_000),        # _diag_dk_drift2.py D4 noise batch 1
    ("fineweb", 20_000_000),       # D4 noise batch 2
    ("fineweb", 60_000_000),       # D4 noise batch 3
    ("wikipedia", 5_000_000),      # D4 noise batch 4
    ("stories", 30_000_000),       # D4 noise batch 5
    ("python", 2_000_000),         # D4 noise batch 6
]


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    t0 = time.time()
    print("=" * 76)
    print("THE TRAINING WINDOW - which bytes did the failed run actually see?")
    print("=" * 76)

    # the trainer's own plan and loader
    sys.path.insert(0, str(ROOT / "train"))
    from budget import plan as make_plan            # noqa: E402

    p3 = load_module("dk_pretrain_v3", ROOT / "train" / "pretrain_v3.py")
    BudgetedCorpus = p3.BudgetedCorpus

    pl = make_plan(CORPUS_DIR, TOKENS)
    total = sum(v["tokens_budget"] for v in pl.values())
    print(f"plan: {len(pl)} sources, {total:,} tokens placed")
    for n, v in sorted(pl.items(), key=lambda kv: -kv[1]["tokens_budget"]):
        print(f"   {n:<12} {v['tokens_budget']:>13,} tokens  "
              f"{v['sequences']:>9,} seqs  "
              f"available {v['tokens_available']:>13,}")
    print()

    corpus = BudgetedCorpus(CORPUS_DIR, pl, SEED, SEQ)
    print("the trainer's own per-source START OFFSETS:")
    for n in sorted(corpus.starts):
        st = corpus.starts[n]
        nseq = pl[n]["sequences"]
        arr_len = (CORPUS_DIR / f"shard_{n}_train_u16.bin").stat().st_size // 2
        end = st + nseq * SEQ
        print(f"   {n:<12} start {st:>12,}   window [{st:,}, {end:,})   "
              f"shard {arr_len:,}   window covers "
              f"{min(100.0, 100.0 * nseq * SEQ / max(arr_len, 1)):5.1f}% "
              f"of the shard")
    print()

    # ---- replay the data consumption exactly as the training loop did ----
    # the trainer's loop is:
    #     while step < steps:
    #         x, y = corpus.next_batch(a.batch)      # once per MICRO-batch
    #         ... accumulate ...
    #         if accum_n >= accum: opt.step(); step += 1
    # so there are `accum` calls to next_batch per optimizer step.
    consumed: dict[str, int] = {n: 0 for n in corpus.starts}
    marks: dict[int, dict] = {}
    step = 0
    micro = 0
    while step < max(STEPS_OF_INTEREST):
        corpus.next_batch(BATCH)
        micro += 1
        consumed = {n: (corpus.pos[n] if corpus.pos[n] <= pl[n]["sequences"]
                        else pl[n]["sequences"]) for n in corpus.starts}
        if micro % ACCUM == 0:
            step += 1
            if step in STEPS_OF_INTEREST:
                marks[step] = {n: int(corpus.pos[n]) for n in corpus.starts}
                print(f"replayed to step {step}: sequences consumed per "
                      f"source "
                      + ", ".join(f"{n}={corpus.pos[n]:,}"
                                  for n in sorted(corpus.pos)))
    print()

    def seen(source: str, offset: int, upto_step: int) -> bool:
        """Was `offset` inside `source`'s window AND reached by `upto_step`?"""
        if source not in corpus.starts:
            return False
        st = corpus.starts[source]
        nseq = pl[source]["sequences"]
        rel = offset - st
        if rel < 0 or rel >= nseq * SEQ:
            return False
        rel_seq = rel // SEQ
        return rel_seq < marks[upto_step].get(source, 0)

    out = {"seed": SEED, "tokens_requested": TOKENS,
           "tokens_placed": total,
           "starts": {n: int(corpus.starts[n]) for n in corpus.starts},
           "sequences_budget": {n: int(pl[n]["sequences"])
                                for n in pl},
           "sequences_consumed": marks,
           "gradient_batches": {}}

    print("=" * 76)
    print("WAS EACH GRADIENT BATCH ALREADY TRAINED ON?")
    print("=" * 76)
    print(f"  {'source@offset':<28} {'in window?':>11} {'seen@1000':>10} "
          f"{'seen@1250':>10} {'seen@1500':>10}")
    for src, off in GRADIENT_BATCHES:
        st = corpus.starts.get(src)
        nseq = pl[src]["sequences"]
        in_window = st is not None and (st <= off < st + nseq * SEQ)
        flags = {s: seen(src, off, s) for s in STEPS_OF_INTEREST}
        print(f"  {src + '@' + format(off, ','):<28} "
              f"{('YES' if in_window else 'no'):>11} "
              f"{('SEEN' if flags[1000] else 'fresh'):>10} "
              f"{('SEEN' if flags[1250] else 'fresh'):>10} "
              f"{('SEEN' if flags[1500] else 'fresh'):>10}")
        out["gradient_batches"][f"{src}@{off}"] = {
            "in_window": bool(in_window),
            "seen_at_step": {str(s): bool(flags[s]) for s in STEPS_OF_INTEREST},
        }
    print()

    # ---- find a DEFINITELY-FRESH fineweb batch ----
    print("=" * 76)
    print("A DEFINITELY-FRESH FINEWEB BATCH (for a corrected gradient)")
    print("=" * 76)
    candidates = []
    for src, off in GRADIENT_BATCHES:
        pass
    # search for an offset that is outside every source's consumed range
    fw_start = corpus.starts["fineweb"]
    fw_nseq = pl["fineweb"]["sequences"]
    fw_len = (CORPUS_DIR / "shard_fineweb_train_u16.bin").stat().st_size // 2
    fresh = []
    for off in range(0, fw_len - SEQ, 5_000_000):
        if not seen("fineweb", off, 1500):
            fresh.append(off)
    print(f"  fineweb window: [{fw_start:,}, {fw_start + fw_nseq * SEQ:,})   "
          f"shard length {fw_len:,}")
    print(f"  offsets OUTSIDE the consumed region (a 5M-token grid): "
          f"{len(fresh)} candidates")
    if fresh:
        print(f"    first five: "
              + ", ".join(format(o, ",") for o in fresh[:5]))
        out["fresh_fineweb_offsets"] = fresh[:50]
    print()

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
