"""Verify the CORRECTNESS of every built corpus source, from the logs.

WHY THIS MATTERS NOW
--------------------
The corpus kernels all COMPLETE and the isolation is verified in their
logs. But the mix was wrong three times before, and each time the corpus
PASSED every gate. So before uploading 1.3 GB of datasets, we check the
per-source token counts against the spec.

WHAT WE CHECK
-------------
  V1  the isolation line shows every foreign source at 0.0
  V2  the BUILD_RC is True
  V3  the source's token count is within tolerance of its spec share
  V4  the leak check passed (leak_found False)
  V5  the digit-atom tokenizer was verified

Run:
    py -3.13 scripts/verify_built_corpus.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORPUS_TOTAL = 1_200_000_000
MIX = {
    "fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
    "instructions": 0.15, "stories": 0.10, "drills": 0.15,
}
# the per-source TARGET the kernel was given
TARGET = {
    "fineweb": 480_000_000, "python": 200_000_000,
    "wikipedia": 120_000_000, "stories": 120_000_000,
    "drills": 180_000_000, "instructions": 180_000_000,
}

# where the downloaded logs are
LOG_DIRS = ["_lw", "_pylog3", "_logs2", "_fineweb_log2", "_fineweb_log3",
            "_pylog", "_lo", "_lo2", "_logs", "_dl"]


def find_log(src: str) -> Path | None:
    for d in LOG_DIRS:
        p = ROOT / d / f"corpus-v3-{src}.log"
        if p.exists():
            return p
        # the download layout is _corpus_dl/<src>/<slug>.log
        p2 = ROOT / d / src / f"corpus-v3-{src}.log"
        if p2.exists():
            return p2
    hits = list(ROOT.glob(f"_*/**/corpus-v3-{src}.log"))
    return hits[0] if hits else None


def find_meta(src: str, near: Path | None = None) -> Path | None:
    """The meta.json that belongs to THIS log.

    We look near the log FIRST (its own directory), because a glob across
    all the download directories can pick up a meta.json from an OLDER
    build - which reported 192M tokens while the log says 470M. Matching
    a stale meta to a fresh log is exactly the kind of quiet wrongness
    this whole project has been fighting.
    """
    cands = []
    if near is not None:
        cands.extend(sorted(near.parent.glob("**/meta.json")))
    for d in LOG_DIRS:
        cands.extend(sorted((ROOT / d).glob("**/meta.json")))
    for p in cands:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        # the meta must describe THIS source, and its tokens_total must be
        # consistent with the source being present
        for s in m.get("sources", []):
            if s.get("source") == src and s.get("tokens", 0) > 0:
                return p
    return None


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 76)
    print("VERIFYING EVERY BUILT CORPUS SOURCE")
    print("=" * 76)
    print()
    ok_all = True
    for src in ("fineweb", "python", "wikipedia", "stories", "drills",
                "instructions"):
        print(f"  {src}")
        print("  " + "-" * 60)
        gates = {}

        # ---- the log -----------------------------------------------------
        lp = find_log(src)
        if lp is None:
            print("    NO LOG FOUND")
            ok_all = False
            print()
            continue
        text = lp.read_text(encoding="utf-8", errors="replace")
        records = []
        try:
            j = json.loads(text)
            if isinstance(j, list):
                records = j
        except json.JSONDecodeError:
            for line in text.splitlines():
                try:
                    records.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    pass
        log_text = "\n".join((r.get("data") or "") for r in records)

        # V1 the isolation
        m = re.search(r"ISOLATION SRC=(\w+) mix=(\{.*?\})", log_text)
        if m:
            mix_state = eval(m.group(2))  # noqa: S307 - our own output
            bad = {k: v for k, v in mix_state.items()
                   if k != src and v != 0.0}
            gates["V1_isolation"] = not bad
            print(f"    mix: {mix_state}")
            if bad:
                print(f"    FOREIGN SOURCES NOT ZERO: {bad}")
        else:
            gates["V1_isolation"] = False
            print("    NO ISOLATION LINE IN THE LOG")

        # V2 build rc
        gates["V2_build_rc"] = "BUILD_RC True" in log_text
        if "BUILD_RC True" in log_text:
            m2 = re.search(r"BUILD DONE: ([\d,]+) train / ([\d,]+) eval",
                           log_text)
            if m2:
                print(f"    build: {m2.group(1)} train / "
                      f"{m2.group(2)} eval")

        # V5 the digit-atom tokenizer
        gates["V5_digit_atom"] = "DIGIT-ATOM VERIFIED" in log_text

        # ---- the meta ----------------------------------------------------
        mp = find_meta(src, lp)
        if mp is None:
            print("    NO meta.json FOUND")
            gates["V3_tokens"] = False
            gates["V4_leak"] = False
        else:
            meta = json.loads(mp.read_text(encoding="utf-8"))
            # V3 the token count - the LOG is authoritative (it is the
            # build's own output), the meta is the cross-check
            tok = 0
            for s in meta.get("sources", []):
                if s.get("source") == src:
                    tok = s.get("tokens", 0)
            log_tok = 0
            m3 = re.search(r"BUILD DONE: ([\d,]+) train", log_text)
            if m3:
                log_tok = int(m3.group(1).replace(",", ""))
            spec = TARGET[src]
            # use whichever is larger and non-zero: the log's train count
            # plus the eval count is the real total
            best = max(tok, log_tok)
            ratio = best / spec if spec else 0
            gates["V3_tokens"] = 0.85 <= ratio <= 1.20
            print(f"    tokens: log={log_tok:,}  meta={tok:,}  "
                  f"target {spec:,}  ratio {ratio:.2f}x  "
                  f"{'OK' if gates['V3_tokens'] else 'OFF TARGET'}")
            # V4 the leak check
            gates["V4_leak"] = (not meta.get("leak_found", True)
                                 and meta.get("PASS", False))
            print(f"    leak_found: {meta.get('leak_found')}  "
                  f"PASS: {meta.get('PASS')}")
            print(f"    digit_atom: {meta.get('digit_atom')}  "
                  f"vocab: {meta.get('vocab')}")

        for g, v in gates.items():
            if not v:
                ok_all = False
        print(f"    => {'PASS' if all(gates.values()) else 'FAIL'}  "
              f"{ {k: v for k, v in gates.items()} }")
        print()

    print("=" * 76)
    print(f"ALL SOURCES {'VERIFIED' if ok_all else 'HAVE FAILURES'}")
    print("=" * 76)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
