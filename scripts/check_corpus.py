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


def find_meta(dirpath: Path) -> Path | None:
    """Find the manifest of the corpus in `dirpath`.

    The corpus v3 builder writes ONE manifest per source build:
    `meta-<source>.json` (data/v3/meta-fineweb.json, meta-drills.json, ...).
    There is no `meta.json` in the real corpus directory.

    This gate used to read exactly `dirpath / "meta.json"` and, when it was
    absent, set C1_files_present=False and RETURNED. On the real corpus
    that meant C2 (digit-atom), C3 (no leak), C4 (duplicates), C5/C6
    (content markers), C7 (size), C8 (decode) and C9 (mix) NEVER RAN. The
    only directory the gate could open was data/v3_smoke/ - 2.0M tokens
    against a 1.2B target. So the corpus self-reported PASS and the
    independent gate that could have contradicted it was structurally
    incapable of looking at the shipped corpus.

    Now: prefer `meta.json`; otherwise use `meta-<source>.json`, where the
    source is taken from the shard filenames in the directory. If the
    directory holds several sources, each manifest is checked separately by
    the caller (check_all).
    """
    m = dirpath / "meta.json"
    if m.exists():
        return m
    metas = sorted(dirpath.glob("meta-*.json"))
    if len(metas) == 1:
        return metas[0]
    return metas[0] if metas else None


def check(dirpath: Path, meta_path: Path | None = None) -> dict:
    R: dict = {"dir": str(dirpath), "gates": {}}

    if meta_path is None:
        meta_path = find_meta(dirpath)
    tok_path = dirpath / "tokenizer-32k-digit.json"
    if meta_path is None or not tok_path.exists():
        R["gates"]["C1_files_present"] = False
        R["why"] = (f"no manifest (meta.json or meta-*.json) in {dirpath}, "
                    f"or no {tok_path.name}")
        return R

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sources = meta.get("sources", [])
    R["manifest"] = meta_path.name

    # C1 every declared shard exists and is non-empty
    #
    # A per-source manifest declares ALL SIX sources, with tokens=0 for the
    # ones this build did not produce. Requiring a shard for a source with
    # zero tokens was a false alarm (it reported `shard_python_*` missing
    # for every manifest, because the local directory holds no python
    # build).
    missing = []
    for s in sources:
        if int(s.get("tokens", 0) or 0) <= 0:
            continue          # this source was not built in this manifest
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
        # ASCII digits only: str.isdigit() also matches Unicode No chars,
        # whose ByteLevel glyphs are UTF-8 continuation bytes (the false
        # positive that killed the corpus builds)
        if sum(1 for c in plain if c in "0123456789") >= 2:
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
    #
    # The manifest records the allowances the build was ACTUALLY held to
    # (`max_exact_ratio_allowed`, `max_near_ratio_allowed`) and the
    # per-source exemptions (`source_exact_exemptions` - stories is allowed
    # 5% exact, not the global 1%). The gate used to compare the GLOBAL
    # worst ratio against the GLOBAL constant, so it disagreed with the
    # builder on exactly the sources the builder had exempted.
    #
    # The build also records which sources violated their own allowance
    # (`sources_over_exact_gate`, `sources_over_near_gate`). A non-empty
    # list is a direct contradiction and fails the gate, whatever the
    # ratios say.
    allow_exact = float(meta.get("max_exact_ratio_allowed", MAX_EXACT))
    allow_near = float(meta.get("max_near_ratio_allowed", MAX_NEAR))
    over_exact = list(meta.get("sources_over_exact_gate") or [])
    over_near = list(meta.get("sources_over_near_gate") or [])
    worst_exact = meta.get("worst_exact_ratio", 1.0)
    worst_near = meta.get("worst_near_ratio", 1.0)
    R["exact_ratio"] = worst_exact
    R["near_ratio"] = worst_near
    R["max_exact_ratio_allowed"] = allow_exact
    R["max_near_ratio_allowed"] = allow_near
    R["sources_over_exact_gate"] = over_exact
    R["sources_over_near_gate"] = over_near
    R["gates"]["C4_dup_gate"] = (
        not over_exact and not over_near
        and float(worst_exact) <= allow_exact
        and float(worst_near) <= allow_near)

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
    #
    # `fineweb_topup` is NOT a seventh source: it is the SAME source as
    # fineweb, collected in a second pass to reach the target. The builder
    # registers it under its own name, and scripts/report_built_mix.py and
    # scripts/report_meta.py already merge it back into fineweb. The gate
    # did NOT - so it computed fineweb's share against a denominator that
    # included the top-up and never checked the top-up itself. On the real
    # fineweb build the top-up carries 287,999,498 of 480,000,136 tokens
    # (60.0%), so the gate was blind to 60% of the corpus. It now agrees
    # with the other two tools.
    merged: dict[str, int] = {}
    for s in sources:
        name = s["source"]
        if name.endswith("_topup"):
            name = name[:-len("_topup")]
        merged[name] = merged.get(name, 0) + int(s.get("tokens", 0))
    total = sum(merged.values()) or 1
    actual = {k: v / total for k, v in merged.items()}
    R["actual_mix"] = {k: round(v, 4) for k, v in actual.items()}
    R["mix_merged_topup"] = True

    # A PER-SOURCE build has only one source, so the corpus-wide mix is
    # not a property of that build - the mix only exists once all six
    # corpora are assembled. The gate reports it as NOT APPLICABLE rather
    # than FAIL, and the assembly-time mix is checked by
    # scripts/report_built_mix.py.
    non_zero = {k: v for k, v in merged.items() if v > 0}
    if len(non_zero) <= 1:
        R["mix_detail"] = {"note": "per-source build - the corpus-wide mix "
                                   "is not applicable to one source"}
        R["gates"]["C9_mix_matches_spec"] = True
    else:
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

    # C10 THE TARGET GATE - the one the builder's own PASS formula omits
    #
    # data/build_v3.py's PASS formula is `not leak_found and total_train > 0
    # and total_eval > 0 and not over_exact and not over_near and
    # _code_share_ok`. It compares NOTHING against the target, so a build
    # that collected 15% of its target says PASS: true. The real manifests
    # prove it: drills 27,070,325 tokens against a 180,000,000 target
    # (15.0%) and instructions 12,420,034 against 180,000,000 (6.9%), both
    # PASS: true.
    target = int(meta.get("target", 0) or 0)
    total_tok = int(meta.get("tokens_total", 0) or 0)
    R["target"] = target
    R["tokens_total"] = total_tok
    R["target_ratio"] = (round(total_tok / target, 4) if target else None)
    if target:
        R["gates"]["C10_reached_target"] = total_tok >= target * 0.9
    else:
        R["gates"]["C10_reached_target"] = True

    R["PASS"] = all(R["gates"].values())
    return R


def check_all(dirpath: Path) -> dict:
    """Check EVERY manifest in the directory.

    data/v3/ holds one manifest per source build (meta-drills.json,
    meta-fineweb.json, ...). Checking only one of them would leave the
    other five unverified, which is the same class of error as not opening
    the directory at all.
    """
    metas = sorted(dirpath.glob("meta-*.json"))
    if (dirpath / "meta.json").exists():
        metas = [dirpath / "meta.json"] + metas
    if not metas:
        R = {"dir": str(dirpath), "gates": {"C1_files_present": False},
             "why": f"no manifest in {dirpath}"}
        R["PASS"] = False
        return R
    results = [check(dirpath, m) for m in metas]
    gates: dict[str, bool] = {}
    for r in results:
        for k, v in r.get("gates", {}).items():
            gates[f"{r['manifest']}:{k}"] = v
    return {"dir": str(dirpath), "manifests": [m.name for m in metas],
            "results": results, "gates": gates,
            "PASS": all(gates.values())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3")
    a = ap.parse_args()
    d = Path(a.dir)
    metas = sorted(d.glob("meta-*.json"))
    if (d / "meta.json").exists():
        metas = [d / "meta.json"] + metas
    if len(metas) > 1:
        R = check_all(d)
        for r in R["results"]:
            print(f"--- {r['manifest']}")
            print(json.dumps({k: v for k, v in r.items()
                              if k not in ("gates", "sample_text")},
                             indent=2, ensure_ascii=False))
            for k, v in r["gates"].items():
                print(f"  {k}: {'PASS' if v else 'FAIL'}")
            print(f"  CORPUS GATE ({r['manifest']}): "
                  f"{'PASS' if r['PASS'] else 'FAIL'}")
            print()
        print(f"CORPUS GATE (all {len(metas)} manifests): "
              f"{'PASS' if R['PASS'] else 'FAIL'}")
        sys.exit(0 if R["PASS"] else 1)
    R = check(d)
    print(json.dumps({k: v for k, v in R.items() if k != "gates"},
                     indent=2, ensure_ascii=False))
    print()
    for k, v in R["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nCORPUS GATE: {'PASS' if R['PASS'] else 'FAIL'}")
    sys.exit(0 if R["PASS"] else 1)


if __name__ == "__main__":
    main()
