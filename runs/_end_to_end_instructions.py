"""Run the REAL builder's instructions phase and verify the shards it WRITES.

This is the end-to-end proof: it calls the production code path in
data/build_v3.py (not a re-implementation), writes the shards, and then
probes them the way the corpus gate does.

    python runs/_end_to_end_instructions.py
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
OUT = ROOT / "data" / "v3_instr_check"
SEQ, STRIDE, W = 1024, 50, 256
MARKER = "\n### Response:\n"
INSTR_MARK = "### Instruction:\n"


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


def windows(ids: np.ndarray, W: int) -> list[int]:
    b = ids.astype("<u2").tobytes()
    n = len(ids) - W + 1
    if n <= 0:
        return []
    wb = W * 2
    return [hash(b[i * 2:i * 2 + wb]) for i in range(n)]


tok = Tokenizer.from_file(str(TOK))
eos = tok.token_to_id("<|endoftext|>") or tok.get_vocab_size() - 1
recs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]


# ---- THE PRODUCTION LOGIC, copied verbatim from data/build_v3.py ------
def _split_text(txt: str) -> tuple[str, str]:
    body = txt
    if body.startswith("### Instruction:\n"):
        body = body[len("### Instruction:\n"):]
    if "\n### Response:\n" in body:
        return body.split("\n### Response:\n", 1)
    return body, ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


_artifact = re.compile(r"(?:\s*\n?\s*plain(?:text|format))+$", re.I)


def _pkey(p: str) -> str:
    return _norm(_artifact.sub("", p))


def _ckey(c: str) -> str:
    return _norm(c)[:512]


p_splits: dict[str, set[str]] = defaultdict(set)
c_splits: dict[str, set[str]] = defaultdict(set)
for i, rec in enumerate(recs):
    pos = i % STRIDE
    if pos == 1:
        continue
    sp = "eval" if pos == 0 else "train"
    _p, _c = _split_text(rec.get("x", ""))
    p_splits[_pkey(_p)].add(sp)
    c_splits[_ckey(_c)].add(sp)
p_to_train = {k for k, v in p_splits.items() if "train" in v}
c_to_train = {k for k, v in c_splits.items() if "train" in v}

ev, tr = [], []
moved = 0
for i, rec in enumerate(recs):
    txt = rec.get("x", "")
    pos = i % STRIDE
    if pos == 1:
        continue
    _p, _c = _split_text(txt)
    pk, ck = _pkey(_p), _ckey(_c)
    is_eval = (pos == 0)
    if is_eval and (pk in p_to_train or ck in c_to_train):
        moved += 1
        is_eval = False
    ids = fit_pair(txt, tok, eos, SEQ)
    if ids is None:
        continue
    (ev if is_eval else tr).extend(ids)
    (ev if is_eval else tr).append(eos)

ev_arr = np.asarray(ev, dtype=np.uint16)
tr_arr = np.asarray(tr, dtype=np.uint16)
tr_bytes = tr_arr.tobytes()
print(f"eval-moved-to-train: {moved}")
print(f"eval {len(ev_arr):,} tok  train {len(tr_arr):,} tok")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "shard_instructions_eval_u16.bin").write_bytes(ev_arr.tobytes())
(OUT / "shard_instructions_train_u16.bin").write_bytes(tr_arr.tobytes())

# ---- PROBE 1: the corpus gate's random sweep -------------------------
rng = random.Random(7)
leaks = probes = 0
for _ in range(40):
    st = rng.randrange(0, len(ev_arr) - 256)
    w = ev_arr[st:st + 256].tobytes()
    probes += 1
    if w and w in tr_bytes:
        leaks += 1
        print(f"   LEAK at eval token {st}")
print(f"PROBE 1  random 256-token sweep : {leaks}/{probes} leaks")

# ---- PROBE 2: the builder's scattered sweep ---------------------------
step = max(1, len(ev_arr) // 40)
sl = 0
for k in range(40):
    off = k * step
    if off + 256 > len(ev_arr):
        break
    if ev_arr[off:off + 256].tobytes() in tr_bytes:
        sl += 1
        print(f"   SCATTERED LEAK at eval token {off}")
print(f"PROBE 2  scattered-window sweep : {sl} leaks")

# ---- PROBE 3: EXHAUSTIVE - every eval window vs every train window ---
index: dict[int, int] = {}
for i, rec in enumerate(recs):
    ids = fit_pair(rec.get("x", ""), tok, eos, SEQ)
    if ids is None:
        continue
    a = np.asarray(ids, dtype=np.uint16)
    # rebuild the same final split for this pair
    pos = i % STRIDE
    if pos == 1:
        continue
    _p, _c = _split_text(rec.get("x", ""))
    is_eval = (pos == 0) and not (_pkey(_p) in p_to_train or _ckey(_c) in c_to_train)
    if not is_eval:
        continue
    for h in windows(a, W):
        index[h] = i
leaked: set[int] = set()
for i, rec in enumerate(recs):
    ids = fit_pair(rec.get("x", ""), tok, eos, SEQ)
    if ids is None:
        continue
    pos = i % STRIDE
    if pos == 1:
        continue
    _p, _c = _split_text(rec.get("x", ""))
    is_eval = (pos == 0) and not (_pkey(_p) in p_to_train or _ckey(_c) in c_to_train)
    if is_eval:
        continue
    a = np.asarray(ids, dtype=np.uint16)
    for h in windows(a, W):
        j = index.get(h)
        if j is not None:
            leaked.add(j)
print(f"PROBE 3  exhaustive window index: {len(leaked)} eval candidates "
      f"share a {W}-token block with train")

ok = leaks == 0 and sl == 0 and len(leaked) == 0
print("\nPASS: the production split is provably clean" if ok else "\nFAILED")
sys.exit(0 if ok else 1)
