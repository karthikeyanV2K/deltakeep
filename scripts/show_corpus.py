"""SHOW WHAT THE CORPUS ACTUALLY IS - raw text -> tokens -> shards.

WHY THIS FILE EXISTS
--------------------
"Corpus" is a word that hides three different things. This script takes the
actual built corpus and shows all three stages, with real numbers, so the
pipeline is never a mystery:

    1. RAW TEXT        the source documents (FineWeb prose, Python code,
                       Wikipedia, instruction pairs, arithmetic drills)
    2. TOKEN IDS       the digit-atom tokenizer's output - integers, not
                       words. THIS is what the model reads.
    3. THE SHARDS      the u16 files the trainer memory-maps

And it answers the question that matters: the model never sees text. It
sees integers, and the tokenizer is the only thing that maps between the
two.

Run:
    py -3.13 scripts/show_corpus.py data/v3_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

SOURCES = ["fineweb", "python", "wikipedia", "instructions", "stories",
           "drills"]


def pieces_of(tok, ids: list[int]) -> list[str]:
    """The token pieces for a list of ids (tokenizers 0.22 API)."""
    try:
        return tok.convert_ids_to_tokens(ids)
    except AttributeError:
        return [tok.id_to_token(i) if i is not None else "<unk>"
                for i in ids]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3_smoke")
    a = ap.parse_args()
    d = Path(a.dir)

    from tokenizers import Tokenizer
    tok_path = d / "tokenizer-32k-digit.json"
    if not tok_path.exists():
        raise SystemExit(f"tokenizer not found: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))

    print("=" * 76)
    print("WHAT THE CORPUS IS")
    print("=" * 76)
    print()
    print("  1. RAW TEXT  - documents from 6 sources")
    print("  2. TOKEN IDS - integers. The model reads THESE, not words.")
    print("  3. SHARDS    - flat u16 files the trainer memory-maps")
    print()

    # ---- 1. the shards -------------------------------------------------
    print("  THE SHARDS ON DISK")
    print("  " + "-" * 72)
    total_tok = 0
    total_bytes = 0
    for name in SOURCES:
        p = d / f"shard_{name}_train_u16.bin"
        if not p.exists():
            continue
        size = p.stat().st_size
        n = size // 2
        total_tok += n
        total_bytes += size
        print(f"    {name:16s} {size/1e6:>10,.1f} MB  {n:>14,} tokens")
    print(f"    {'TOTAL':16s} {total_bytes/1e6:>10,.1f} MB  {total_tok:>14,} tokens")
    print()

    # ---- 2. the raw text ------------------------------------------------
    pairs_path = d / "instruction_pairs.jsonl"
    if pairs_path.exists():
        print("  1. RAW TEXT - the instruction pairs (before tokenization)")
        print("  " + "-" * 72)
        with open(pairs_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 1:
                    break
                rec = json.loads(line)
                print(f"    source: {rec['t']}")
                print("    " + "-" * 66)
                for ln in rec["x"].splitlines()[:12]:
                    print(f"    | {ln}")
                print("    " + "-" * 66)
        print()

    # ---- 3. text -> tokens ---------------------------------------------
    print("  2. TEXT -> TOKEN IDS  (the digit-atom tokenizer)")
    print("  " + "-" * 72)
    examples = [
        "The year 1962 was important.",
        "x = 556 + 565",
        "12 + 34 = 46",
        "print(f'{x:03d}')",
        "def reverse(s):\n    return s[::-1]",
    ]
    for s in examples:
        ids = tok.encode(s).ids
        pieces = pieces_of(tok, ids)
        print(f"    TEXT   {s!r}")
        print(f"    IDS    {ids}")
        print(f"    PIECES {pieces}")
        print()

    # ---- 4. the numbers -------------------------------------------------
    print("  3. WHY THE DIGIT-ATOM TOKENIZER MATTERS")
    print("  " + "-" * 72)
    for s in ["556", "565", "12345"]:
        ids = tok.encode(s).ids
        pieces = pieces_of(tok, ids)
        print(f"    {s:8s} -> {ids}  {pieces}")
    print()
    print("    Every digit is its OWN token, so '556' and '565' produce")
    print("    DIFFERENT sequences in the SAME order. A standard BPE would")
    print("    merge '56'+'5' vs '5'+'65' - the same two tokens in a")
    print("    different order - and the model could not tell them apart.")
    print("    (This is dfvm's measured '556'/'565' reverse-order wall.)")
    print()

    # ---- 5. what the trainer sees --------------------------------------
    print("  4. WHAT THE TRAINER ACTUALLY READS")
    print("  " + "-" * 72)
    p = d / "shard_instructions_train_u16.bin"
    if p.exists():
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        start = 0
        # find the first marker so we can show a clean example
        marker = tok.encode("\n### Response:\n").ids
        from sft_masking import find_marker
        seg = np.asarray(arr[:4096], dtype=np.int64)
        pos = find_marker(seg, marker)
        if len(pos):
            start = int(pos[0])
        window = np.asarray(arr[start:start + 256], dtype=np.int64)
        print(f"    a 256-token window from shard_instructions_train_u16.bin")
        print(f"    (starting at the first response marker, offset {start})")
        print()
        print(f"    RAW TOKEN IDS:")
        print(f"      {window[:48].tolist()}")
        print(f"      {window[48:96].tolist()}")
        print(f"      {window[96:144].tolist()}")
        print(f"      {window[144:192].tolist()}")
        print(f"      {window[192:256].tolist()}")
        print()
        txt = tok.decode(window.tolist())
        print("    DECODED BACK TO TEXT (what a human would see):")
        for ln in txt.splitlines()[:14]:
            print(f"      | {ln}")
        print()
        print("    THE MODEL ONLY EVER SEES THE IDS ABOVE.")
        print("    The text is for US, to check that the ids mean something.")

    # ---- 6. the chain summary ------------------------------------------
    print()
    print("=" * 76)
    print("  THE WHOLE CHAIN, IN ONE PLACE")
    print("=" * 76)
    print()
    print("    HF dataset / generated drills")
    print("           |  (network, CPU)")
    print("           v")
    print("    raw documents  --->  dedup (sha256 + shingle)")
    print("           |  (CPU)")
    print("           v")
    print("    digit-atom tokenizer  --->  token ids")
    print("           |  (CPU, Rust BPE, 634,905 tok/s)")
    print("           v")
    print("    shard_<source>_train_u16.bin   (flat u16, memory-mapped)")
    print("           |")
    print("           v")
    print("    train/dataset.py  --->  windows in the spec mix")
    print("           |")
    print("           v")
    print("    train/pretrain_v3.py  --->  next-token prediction")
    print("           |")
    print("           v")
    print("    train/sft.py  --->  the life stage (completion-only CE)")
    print("           |")
    print("           v")
    print("    a model that answers questions")
    print()
    print("    NOTHING in that chain needs a GPU except the last two steps.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "train"))
    main()
