"""Locate the EXACT eval candidate and train candidate that share a 256-token
window in the NEW split, and say why the guard missed it."""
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
SEQ, GRAM_K, GRAM_STEP = 1024, 64, 8
STRIDE = 50
RUN_MIN = 20


def fit_pair(txt, tok, eos, seq):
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


def grams(ids):
    if len(ids) < GRAM_K:
        return set()
    return {hash(tuple(ids[i:i + GRAM_K]))
            for i in range(0, len(ids) - GRAM_K + 1, GRAM_STEP)}


def grams_ordered(ids):
    if len(ids) < GRAM_K:
        return []
    return [hash(tuple(ids[i:i + GRAM_K]))
            for i in range(0, len(ids) - GRAM_K + 1, GRAM_STEP)]


def max_shared_run(gl, gs):
    best = run = 0
    for g in gl:
        if g in gs:
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


tok = Tokenizer.from_file(str(TOK))
eos = tok.token_to_id("<|endoftext|>") or tok.get_vocab_size() - 1
recs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]
ids_all = [fit_pair(r.get("x", ""), tok, eos, SEQ) for r in recs]

train_grams_all: set[int] = set()
for i, ids in enumerate(ids_all):
    if ids is None or i % STRIDE in (0, 1):
        continue
    train_grams_all.update(grams(ids))

ev_ids, tr_ids = [], []
ev_src, tr_src = [], []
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
        if ov > 0.20 or run >= RUN_MIN:
            tr_ids.append(ids); tr_src.append((i, "rejected-from-eval"))
        else:
            ev_ids.append(ids); ev_src.append((i, "kept-eval"))
    else:
        tr_ids.append(ids); tr_src.append((i, "train"))

ev = []
for ids in ev_ids:
    ev.extend(ids); ev.append(eos)
tr = []
for ids in tr_ids:
    tr.extend(ids); tr.append(eos)
ev_arr = np.asarray(ev, dtype=np.uint16)
tr_arr = np.asarray(tr, dtype=np.uint16)
tr_bytes = tr_arr.tobytes()
print(f"eval {len(ev_arr):,} tok  train {len(tr_arr):,} tok")

# ---- map eval token offsets back to their candidate -------------------
ev_bounds = []
p = 0
for k, ids in enumerate(ev_ids):
    ev_bounds.append((p, p + len(ids), k))
    p += len(ids) + 1

rng = random.Random(7)
found = 0
for trial in range(40):
    st = rng.randrange(0, len(ev_arr) - 256)
    w = ev_arr[st:st + 256].tobytes()
    pos = tr_bytes.find(w)
    if pos < 0:
        continue
    found += 1
    tpos = pos // 2
    # which eval candidate owns st?
    owner = None
    for a, b, k in ev_bounds:
        if a <= st < b:
            owner = (a, b, k)
            break
    # which train candidate owns tpos?
    towner = None
    p2 = 0
    for k, ids in enumerate(tr_ids):
        if p2 <= tpos < p2 + len(ids) + 1:
            towner = (p2, p2 + len(ids), k)
            break
        p2 += len(ids) + 1
    print(f"\nLEAK #{found}: eval tok {st} -> train tok {tpos}")
    print(f"   eval candidate  : index {owner[2]} src={ev_src[owner[2]]} "
          f"span [{owner[0]},{owner[1]}) len {owner[1]-owner[0]}")
    print(f"   train candidate : index {towner[2]} src={tr_src[towner[2]]} "
          f"span [{towner[0]},{towner[1]}) len {towner[1]-towner[0]}")
    ei = ev_src[owner[2]][0]
    ti = tr_src[towner[2]][0]
    print(f"   pair index eval={ei} train={ti}  same_pair={ei == ti}")
    e_ids = ids_all[ei]
    t_ids = ids_all[ti]
    if e_ids and t_ids:
        g = grams(e_ids)
        ov = (sum(1 for x in g if x in train_grams_all) / len(g)
              if g and train_grams_all else 0.0)
        run = max_shared_run(grams_ordered(e_ids), train_grams_all)
        print(f"   eval candidate overlap with G_train = {ov:.1%}, "
              f"max shared run = {run} (RUN_MIN={RUN_MIN})")
        etxt = tok.decode(e_ids)
        ttxt = tok.decode(t_ids)
        print(f"   eval  text[:180]  = {etxt[:180]!r}")
        print(f"   train text[:180]  = {ttxt[:180]!r}")
        # where inside the eval candidate does the window start?
        rel = st - owner[0]
        print(f"   window starts {rel} tokens into the eval candidate "
              f"(candidate len {len(e_ids)})")
        print(f"   window text = {tok.decode(ev_arr[st:st+256].tolist())[:200]!r}")
    if found >= 3:
        break
print(f"\nleaks found in the random sweep: {found}/40")
