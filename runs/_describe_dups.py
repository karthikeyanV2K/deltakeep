"""How EXACTLY do the leaking pairs differ? Prompt? Completion? Length?"""
from __future__ import annotations

import difflib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "v3" / "instruction_pairs.jsonl"
TOK = ROOT / "data" / "v3" / "tokenizer-32k-digit.json"
SEQ, STRIDE = 1024, 50
MARKER = "\n### Response:\n"
INSTR_MARK = "### Instruction:\n"
W = 256


def split_text(txt):
    body = txt[len(INSTR_MARK):] if txt.startswith(INSTR_MARK) else txt
    return body.split(MARKER, 1) if MARKER in body else (body, "")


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


def rh_prefix(ids: np.ndarray, W: int) -> list[int]:
    """Hash of every W-token window, EXACTLY (no rolling-hash collisions):
    the window's bytes are sliced and hashed with Python's siphash."""
    b = ids.astype("<u2").tobytes()
    n = len(ids) - W + 1
    if n <= 0:
        return []
    wb = W * 2
    return [hash(b[i * 2:i * 2 + wb]) for i in range(n)]


tok = Tokenizer.from_file(str(TOK))
eos = tok.token_to_id("<|endoftext|>") or tok.get_vocab_size() - 1
recs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]
texts = [r.get("x", "") for r in recs]

ids_list = []
for t in texts:
    ids = fit_pair(t, tok, eos, SEQ)
    ids_list.append(np.asarray(ids, dtype=np.uint16) if ids else None)

# proposed split
split = []
for i in range(len(texts)):
    pos = i % STRIDE
    split.append(None if pos == 1 else ("eval" if pos == 0 else "train"))

# --- build the eval window index (phase-independent, W=256) ------------
eval_index: dict[int, int] = {}
for i, ids in enumerate(ids_list):
    if ids is None or split[i] != "eval":
        continue
    for h in rh_prefix(ids, W):
        eval_index[h] = i
print(f"eval window index: {len(eval_index):,} windows from "
      f"{sum(1 for s in split if s == 'eval')} eval candidates")

# --- scan the train candidates -----------------------------------------
hits: dict[int, list[tuple[int, int]]] = defaultdict(list)
for i, ids in enumerate(ids_list):
    if ids is None or split[i] != "train":
        continue
    for off, h in enumerate(rh_prefix(ids, W)):
        j = eval_index.get(h)
        if j is not None:
            hits[j].append((i, off))
print(f"eval candidates with a >= {W}-token match in train: {len(hits)}")

# --- describe the first three -------------------------------------------
for n, (ei, tl) in enumerate(list(hits.items())[:3]):
    ti = tl[0][0]
    ep, ec = split_text(texts[ei])
    tp, tc = split_text(texts[ti])
    print(f"\n=== LEAK {n+1}: eval pair {ei} <-> train pair {ti} "
          f"({len(tl)} matching windows) ===")
    print(f"   prompt chars   eval={len(ep)} train={len(tp)}  "
          f"IDENTICAL={ep == tp}")
    print(f"   complet. chars eval={len(ec)} train={len(tc)}  "
          f"IDENTICAL={ec == tc}")
    print(f"   token lens     eval={len(ids_list[ei])} train={len(ids_list[ti])}")
    if ep != tp:
        r = difflib.SequenceMatcher(None, ep, tp)
        print(f"   prompt similarity: {r.ratio():.3f}")
        # longest common prefix
        k = 0
        while k < min(len(ep), len(tp)) and ep[k] == tp[k]:
            k += 1
        print(f"   prompt common prefix: {k} chars")
        print(f"   eval  prompt tail: {ep[k:k+90]!r}")
        print(f"   train prompt tail: {tp[k:k+90]!r}")
    print(f"   eval  prompt head: {ep[:120]!r}")
    print(f"   train prompt head: {tp[:120]!r}")

# --- how large is the overlap, in characters? --------------------------
print("\n=== overlap statistics ===")
ratios = []
for ei, tl in hits.items():
    ti = tl[0][0]
    ep, ec = split_text(texts[ei])
    tp, tc = split_text(texts[ti])
    r = difflib.SequenceMatcher(None, ep + ec, tp + tc)
    ratios.append(r.ratio())
if ratios:
    print(f"   whole-pair similarity: min {min(ratios):.3f} "
          f"max {max(ratios):.3f} mean {sum(ratios)/len(ratios):.3f}")
    print(f"   pairs with similarity > 0.5: "
          f"{sum(1 for x in ratios if x > 0.5)}/{len(ratios)}")
    print(f"   pairs with similarity > 0.8: "
          f"{sum(1 for x in ratios if x > 0.8)}/{len(ratios)}")
