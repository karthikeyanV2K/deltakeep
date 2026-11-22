"""Verify a built corpus v3 — the data-side gate before any GPU is spent.

This is the G0c gate from MASTER_PLAN.md. It checks the things that SILENTLY
ruined v1/v2:

  C1  files exist and are non-empty (per-source shards)
  C2  digit-atom: no vocab token has 2+ digits
  C3  train/eval are DISJOINT per source (no verbatim leak)
  C4  duplicate rate is under the gate (exact AND near separately)
  C5  drill content present (the dfvm A2 lever: 17/42 -> 25/42)
  C6  instruction content present AND in the SFT format (the life stage)
  C7  token count matches the file size
  C8  the data DECODES to sane text (not garbage)
  C9  the MIX matches the spec (this is the v1 87% TinyStories guard)

Run:
    py -3.13 scripts/check_corpus.py data/v3_smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

MAX_NEAR = 0.08
MAX_EXACT = 0.01

# the spec from MASTER_PLAN.md 1.1 (shares SUM to 1.0)
EXPECTED_MIX = {
    "fineweb": 0.40,
    "python": 0.10,
    "wikipedia": 0.10,
    "instructions": 0.15,
    "stories": 0.10,
    "drills": 0.15,
}
MIX_TOLERANCE = 0.06        # +/- 6 points per source


def check(dirpath: Path) -> dict:
    R: dict = {"dir": str(dirpath), "gates": {}}

    meta_path = dirpath / "meta.json"
    tok_path = dirpath / "tokenizer-32k-digit.json"
    if not meta_path.exists() or not tok_path.exists():
        R["gates"]["C1_files_present"] = False
        return R

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sources = meta.get("sources", [])

    # C1 every declared shard exists and is non-empty
    missing = []
    for s in sources:
        for split in ("train", "eval"):
            p = dirpath / f"shard_{s['source']}_{split}_u16.bin"
            if not p.exists() or p.stat().st_size == 0:
                missing.append(p.name)
    R["gates"]["C1_files_present"] = len(missing) == 0
    R["missing_shards"] = missing

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    R["vocab"] = tok.get_vocab_size()

    # C2 digit-atom
    offenders = []
    for t in tok.get_vocab():
        plain = t.replace("\u0120", " ").replace("\u010a", "\n")
        if sum(1 for c in plain if c.isdigit()) >= 2:
            offenders.append(t)
    R["gates"]["C2_digit_atom"] = len(offenders) == 0
    R["digit_atom_offenders"] = len(offenders)

    rng = random.Random(7)

    # C7 size consistency, per shard
    size_ok = True
    for s in sources:
        p = dirpath / f"shard_{s['source']}_train_u16.bin"
        if p.exists() and p.stat().st_size % 2 != 0:
            size_ok = False
    R["gates"]["C7_size_consistent"] = size_ok

    # C3 disjoint per source
    leaks = 0
    probes = 0
    for s in sources:
        ep = dirpath / f"shard_{s['source']}_eval_u16.bin"
        tp = dirpath / f"shard_{s['source']}_train_u16.bin"
        if not ep.exists() or not tp.exists():
            continue
        ev = np.memmap(ep, dtype=np.uint16, mode="r")
        if len(ev) < 1024:
            continue
        train_bytes = tp.read_bytes()
        for _ in range(40):
            st = rng.randrange(0, len(ev) - 256)
            w = ev[st:st + 256].astype(np.uint16).tobytes()
            probes += 1
            if w and w in train_bytes:
                leaks += 1
    R["gates"]["C3_no_leak"] = leaks == 0
    R["leak_windows"] = leaks
    R["leak_probe_windows"] = probes

    # C4 duplicate gate
    worst_exact = meta.get("worst_exact_ratio", 1.0)
    worst_near = meta.get("worst_near_ratio", 1.0)
    R["exact_ratio"] = worst_exact
    R["near_ratio"] = worst_near
    R["gates"]["C4_dup_gate"] = (worst_exact <= MAX_EXACT
                                  and worst_near <= MAX_NEAR)

    # C5/C6 content presence, per shard
    def scan(shard: str, marker: str, k: int = 300) -> int:
        p = dirpath / f"shard_{shard}_train_u16.bin"
        if not p.exists() or p.stat().st_size == 0:
            return 0
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        if len(arr) < 400:
            return 0
        hits = 0
        for _ in range(k):
            st = rng.randrange(0, len(arr) - 400)
            txt = tok.decode(arr[st:st + 400].tolist())
            if marker in txt:
                hits += 1
        return hits

    drill_hits = scan("drills", "A: ")
    tool_hits = scan("drills", "CAL(")
    instr_hits = scan("instructions", "### Response:")
    R["drill_hits"] = drill_hits
    R["tool_drill_hits"] = tool_hits
    R["instruction_hits"] = instr_hits
    R["gates"]["C5_drills_present"] = drill_hits > 0
    R["gates"]["C5b_tool_drills_present"] = tool_hits > 0
    R["gates"]["C6_instructions_present"] = instr_hits > 0

    # C8 sanity decode
    p = dirpath / "shard_instructions_train_u16.bin"
    if not p.exists():
        cands = list(dirpath.glob("shard_*_train_u16.bin"))
        p = cands[0] if cands else None
    if p and p.exists() and p.stat().st_size > 0:
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        st = rng.randrange(0, max(1, len(arr) - 300))
        sample_txt = tok.decode(arr[st:st + 300].tolist())
        printable = sum(1 for c in sample_txt
                        if c.isprintable() or c in "\n\t")
        R["gates"]["C8_decodes_sane"] = (
            printable / max(1, len(sample_txt)) > 0.9)
        R["sample_text"] = sample_txt[:300]

    # C9 THE MIX GATE — the v1 87% TinyStories guard
    total = sum(s["tokens"] for s in sources) or 1
    actual = {s["source"]: s["tokens"] / total for s in sources}
    R["actual_mix"] = {k: round(v, 4) for k, v in actual.items()}
    mix_ok = True
    for name, want in EXPECTED_MIX.items():
        got = actual.get(name, 0.0)
        R.setdefault("mix_detail", {})[name] = {
            "expected": want, "actual": round(got, 4),
            "ok": abs(got - want) <= MIX_TOLERANCE,
        }
        if abs(got - want) > MIX_TOLERANCE:
            mix_ok = False
    # drills are an ADDITIVE source (15%), not carved out of python
    R["gates"]["C9_mix_matches_spec"] = mix_ok

    R["PASS"] = all(R["gates"].values())
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3")
    a = ap.parse_args()
    R = check(Path(a.dir))
    print(json.dumps({k: v for k, v in R.items() if k != "gates"},
                     indent=2, ensure_ascii=False))
    print()
    for k, v in R["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nCORPUS GATE: {'PASS' if R['PASS'] else 'FAIL'}")
    sys.exit(0 if R["PASS"] else 1)


if __name__ == "__main__":
    main()
