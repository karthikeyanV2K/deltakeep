"""OFFLINE VALIDATION of the FINAL leak fix for the instructions corpus, on
the REAL 49k pairs file.

THE COMPLETE CAUSE (measured, three rounds of debugging)
---------------------------------------------------------
1. The builder's comment "no dedup needed, pairs are distinct" was FALSE.
   The same task appears in TWO source datasets: OpenHermes appends a
   `\\nPLAINFORMAT` suffix to its prompts and CodeAlpaca does not, so the
   two copies of the same task differ by that suffix. The completions are
   the same answer with different amounts of trailing material, so a long
   CONTIGUOUS block - up to 503 windows of 256 tokens - is shared.
2. The builder's 64-gram leak guard was PHASE-SENSITIVE. It samples gram
   starts at offsets 0, 8, 16, ... in each candidate, so two copies of the
   same content starting at different offsets share almost no grams. The
   shared content was INVISIBLE to the guard even though it is a
   256-token contiguous block - exactly what the leak detector finds.
   MEASURED: the order-independent gram guard caught 2 of the 3 known
   leaks and still left one behind.
3. Grouping by the EXACT prompt text also failed, because of the
   `\\nPLAINFORMAT` suffix. MEASURED: 3 of 40 eval windows still leaked.

THE FIX
-------
Group by a NORMALISED prompt key (the format artifact stripped, whitespace
collapsed, case folded) and by a normalised completion PREFIX key, and put
the WHOLE group on the train side if ANY member of it is a train member.
The eval side is the scarce resource; a duplicated task must never appear
on both sides of the split.

    python runs/_validate_leak_fix3.py [--full]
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
SEQ, STRIDE = 1024, 50
MARKER = "\n### Response:\n"
INSTR_MARK = "### Instruction:\n"
W = 256
# the format artifacts that two source datasets use for the SAME task
ARTIFACTS = re.compile(r"(?:\s*\n?\s*plain(?:text|format))+$", re.I)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def split_text(txt: str) -> tuple[str, str]:
    body = txt[len(INSTR_MARK):] if txt.startswith(INSTR_MARK) else txt
    if MARKER in body:
        return body.split(MARKER, 1)
    return body, ""


def prompt_key(p: str) -> str:
    return norm(ARTIFACTS.sub("", p))


def completion_key(c: str) -> str:
    return norm(c)[:512]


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


def main() -> None:
    tok = Tokenizer.from_file(str(TOK))
    eos = tok.token_to_id("<|endoftext|>") or tok.get_vocab_size() - 1
    recs = [json.loads(l) for l in open(PAIRS, encoding="utf-8") if l.strip()]
    texts = [r.get("x", "") for r in recs]
    print(f"pairs: {len(recs):,}")

    ids_list = []
    for t in texts:
        ids = fit_pair(t, tok, eos, SEQ)
        ids_list.append(np.asarray(ids, dtype=np.uint16) if ids else None)

    pkeys, ckeys = [], []
    for t in texts:
        p, c = split_text(t)
        pkeys.append(hashlib.sha1(prompt_key(p).encode("utf-8")).hexdigest())
        ckeys.append(hashlib.sha1(completion_key(c).encode("utf-8")).hexdigest())

    proposed = []
    for i in range(len(texts)):
        pos = i % STRIDE
        proposed.append(None if pos == 1 else ("eval" if pos == 0 else "train"))

    # ---- group resolution --------------------------------------------
    pgroup: dict[str, set[str]] = defaultdict(set)
    cgroup: dict[str, set[str]] = defaultdict(set)
    for i, sp in enumerate(proposed):
        if sp is None:
            continue
        pgroup[pkeys[i]].add(sp)
        cgroup[ckeys[i]].add(sp)
    p_to_train = {k for k, v in pgroup.items() if "train" in v}
    c_to_train = {k for k, v in cgroup.items() if "train" in v}
    print(f"prompt groups: {len(pgroup):,}  spanning both splits: "
          f"{sum(1 for v in pgroup.values() if len(v) > 1):,}")
    print(f"completion-prefix groups: {len(cgroup):,}  spanning both splits: "
          f"{sum(1 for v in cgroup.values() if len(v) > 1):,}")

    final = []
    moved = 0
    for i, sp in enumerate(proposed):
        if sp is None:
            final.append(None)
        elif sp == "eval" and (pkeys[i] in p_to_train or ckeys[i] in c_to_train):
            final.append("train")
            moved += 1
        else:
            final.append(sp)
    print(f"eval candidates moved to train: {moved:,}")
    print(f"eval pairs kept: {sum(1 for s in final if s == 'eval'):,}")

    # ---- build the shards --------------------------------------------
    ev, tr = [], []
    for i, ids in enumerate(ids_list):
        if ids is None or final[i] is None:
            continue
        (ev if final[i] == "eval" else tr).extend(ids)
        (ev if final[i] == "eval" else tr).append(eos)
    ev_arr = np.asarray(ev, dtype=np.uint16)
    tr_arr = np.asarray(tr, dtype=np.uint16)
    tr_bytes = tr_arr.tobytes()
    print(f"shards: eval {len(ev_arr):,} tok, train {len(tr_arr):,} tok")

    # ---- THE MEASUREMENT: the corpus gate's own probe -----------------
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
    print(f"random 256-token sweep over the NEW eval shard: {leaks}/{probes} leaks")

    step = max(1, len(ev_arr) // 40)
    sl = 0
    for k in range(40):
        off = k * step
        if off + 256 > len(ev_arr):
            break
        if ev_arr[off:off + 256].tobytes() in tr_bytes:
            sl += 1
            print(f"   SCATTERED LEAK at eval token {off}")
    print(f"scattered-window sweep: {sl} leaks")

    # ---- the DECISIVE sweep: EVERY eval window, using the EXACT
    #      window-index method (phase-independent, no sampling) ---------
    index: dict[int, int] = {}
    for i, ids in enumerate(ids_list):
        if ids is None or final[i] != "eval":
            continue
        for h in windows(ids, W):
            index[h] = i
    leaked: set[int] = set()
    for i, ids in enumerate(ids_list):
        if ids is None or final[i] != "train":
            continue
        for h in windows(ids, W):
            j = index.get(h)
            if j is not None:
                leaked.add(j)
    print(f"eval candidates still sharing a {W}-token block with train: "
          f"{len(leaked)}")

    if "--full" in sys.argv:
        all_leaks = 0
        for st in range(0, len(ev_arr) - 256):
            if ev_arr[st:st + 256].tobytes() in tr_bytes:
                all_leaks += 1
        print(f"FULL sweep over every eval window: {all_leaks} leaks")
        if all_leaks:
            sys.exit(1)

    ok = (leaks == 0 and sl == 0 and len(leaked) == 0)
    print("\nPASS: the split is clean" if ok else "\nFAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
