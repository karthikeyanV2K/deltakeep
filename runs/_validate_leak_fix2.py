"""OFFLINE VALIDATION of a PHASE-INDEPENDENT leak fix for the instructions
corpus, on the REAL 49k pairs file.

WHY THE GRAM GUARD IS NOT ENOUGH (measured, not theorised)
-----------------------------------------------------------
The 64-gram guard samples gram starts at offsets 0, 8, 16, ... in EACH
candidate. Two copies of the same content that start at DIFFERENT offsets
put their sampled grams on different phase grids, so they share almost no
grams at all - the shared content becomes INVISIBLE to the guard even
though it is a 256-token contiguous block, which is exactly what the leak
detector finds in the train blob.

THE FIX: group by CONTENT, not by phase.
The duplication in this dataset is the same PROMPT (and mostly the same
completion) appearing in several pairs. Grouping by the normalized prompt
text and by the normalized completion text is exact, phase-independent and
cheap. If a group contains ANY train member, the WHOLE group goes to
train - the eval side is the scarce resource, and a duplicated prompt must
never appear on both sides of the split.

    python runs/_validate_leak_fix2.py
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "v3" / "instruction_pairs.jsonl"
TOK = ROOT / "data" / "v3" / "tokenizer-32k-digit.json"
SEQ, GRAM_K, GRAM_STEP = 1024, 64, 8
STRIDE = 50
MARKER = "\n### Response:\n"
INSTR_MARK = "### Instruction:\n"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def split_text(txt: str) -> tuple[str, str]:
    body = txt
    if body.startswith(INSTR_MARK):
        body = body[len(INSTR_MARK):]
    if MARKER in body:
        prompt, completion = body.split(MARKER, 1)
    else:
        prompt, completion = body, ""
    return prompt, completion


def fit_pair(txt, tok, eos, seq):
    ids = tok.encode(txt).ids
    if len(ids) < 8:
        return None
    if len(ids) <= seq:
        return ids
    marker_ids = tok.encode(MARKER).ids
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


def grams(ids):
    if len(ids) < GRAM_K:
        return set()
    return {hash(tuple(ids[i:i + GRAM_K]))
            for i in range(0, len(ids) - GRAM_K + 1, GRAM_STEP)}


def main() -> None:
    tok = Tokenizer.from_file(str(TOK))
    eos = tok.token_to_id("<|endoftext|>") or tok.get_vocab_size() - 1
    recs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]
    print(f"pairs: {len(recs):,}")

    texts = [r.get("x", "") for r in recs]
    ids_all = [fit_pair(t, tok, eos, SEQ) for t in texts]
    pkeys, ckeys = [], []
    for t in texts:
        p, c = split_text(t)
        pkeys.append(hashlib.sha1(norm(p).encode("utf-8")).hexdigest())
        ckeys.append(hashlib.sha1(norm(c).encode("utf-8")).hexdigest())

    # ---- the PROPOSED split (as the builder assigns it today) ---------
    proposed: list[str | None] = []
    for i in range(len(texts)):
        pos = i % STRIDE
        if pos == 1:
            proposed.append(None)          # skipped neighbour
        elif pos == 0:
            proposed.append("eval")
        else:
            proposed.append("train")

    # ---- GROUP RESOLUTION --------------------------------------------
    # If a prompt (or a completion) group contains ANY train member, the
    # WHOLE group goes to train.
    pgroup: dict[str, set[str]] = defaultdict(set)
    cgroup: dict[str, set[str]] = defaultdict(set)
    for i, sp in enumerate(proposed):
        if sp is None:
            continue
        pgroup[pkeys[i]].add(sp)
        cgroup[ckeys[i]].add(sp)

    p_to_train = {k for k, v in pgroup.items() if "train" in v}
    c_to_train = {k for k, v in cgroup.items() if "train" in v}
    n_p = sum(1 for k in pgroup if len(pgroup[k]) > 1)
    n_c = sum(1 for k in cgroup if len(cgroup[k]) > 1)
    print(f"prompt groups: {len(pgroup):,}  with BOTH splits: {n_p:,}")
    print(f"completion groups: {len(cgroup):,}  with BOTH splits: {n_c:,}")

    final: list[str | None] = []
    moved = 0
    for i, sp in enumerate(proposed):
        if sp is None:
            final.append(None)
            continue
        if sp == "eval" and (pkeys[i] in p_to_train or ckeys[i] in c_to_train):
            final.append("train")
            moved += 1
        else:
            final.append(sp)
    print(f"eval candidates moved to train by the grouping: {moved:,}")
    print(f"eval pairs kept: {sum(1 for s in final if s == 'eval'):,}")

    # ---- build the shards --------------------------------------------
    ev, tr = [], []
    for i, ids in enumerate(ids_all):
        if ids is None or final[i] is None:
            continue
        (ev if final[i] == "eval" else tr).extend(ids)
        (ev if final[i] == "eval" else tr).append(eos)
    ev_arr = np.asarray(ev, dtype=np.uint16)
    tr_arr = np.asarray(tr, dtype=np.uint16)
    tr_bytes = tr_arr.tobytes()
    print(f"shards: eval {len(ev_arr):,} tok, train {len(tr_arr):,} tok")

    # ---- the MEASUREMENT: the corpus gate's own probe -----------------
    rng = random.Random(7)
    leaks = probes = 0
    for _ in range(40):
        if len(ev_arr) < 1024:
            break
        st = rng.randrange(0, len(ev_arr) - 256)
        w = ev_arr[st:st + 256].tobytes()
        probes += 1
        if w and w in tr_bytes:
            leaks += 1
            print(f"   LEAK at eval token {st}")
    print(f"\nrandom 256-token sweep over the NEW eval shard: {leaks}/{probes} leaks")

    # and the builder's own detector: 40 SCATTERED windows
    step = max(1, len(ev_arr) // 40)
    sl = 0
    for k in range(40):
        off = k * step
        if off + 256 > len(ev_arr):
            break
        w = ev_arr[off:off + 256].tobytes()
        if w and w in tr_bytes:
            sl += 1
            print(f"   SCATTERED LEAK at eval token {off}")
    print(f"scattered-window sweep: {sl} leaks")

    # ---- and a FULL sweep: every eval window, not just 40 -------------
    # (expensive but decisive: this is the strongest statement we can make)
    if "--full" in sys.argv:
        all_leaks = 0
        for st in range(0, len(ev_arr) - 256):
            if ev_arr[st:st + 256].tobytes() in tr_bytes:
                all_leaks += 1
        print(f"FULL sweep over every eval window: {all_leaks} leaks")

    sys.exit(1 if (leaks or sl) else 0)


if __name__ == "__main__":
    main()
