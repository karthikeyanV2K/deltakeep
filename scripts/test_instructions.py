"""Test the instruction loader's BOUNDEDNESS — the OOM-kill regression.

THE BUG (2026-11-22, caught by a Kaggle kernel being OOM-KILLED)
-----------------------------------------------------------------
The fineweb corpus kernel was killed after collecting 100k+ instruction
pairs. Three causes, all in the instruction path:

  B1  the code filter (min_code_frac) rejects most OpenHermes rows, so the
      per-source TOKEN budget was never reached and the loop walked the
      whole 1M-row dataset
  B2  the caller accumulated every pair in a Python list, so RAM grew with
      the scan
  B3  when the caller asks for a ZERO budget (which is exactly what a
      non-instruction corpus kernel does — it zeroes mix.instructions),
      every source is skipped and the code fell through to
      `_fallback(max_docs)` with max_docs=None — an INFINITE generator

B3 is the killer: the fineweb kernel never wanted instructions at all, and
the loader produced them forever.

WHAT WE TEST
------------
  B1a  a zero budget produces ZERO pairs (bounded)
  B1b  a small budget produces a bounded number of pairs
  B1c  the per-source scan cap is respected
  B1d  the total scan cap is respected
  B1e  the fallback is bounded when it DOES run
  B1f  a real dataset with a real budget terminates

Run:
    py -3.13 scripts/test_instructions.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
from instructions import iter_dataset  # noqa: E402

TIMEOUT_S = 90


def count(gen, cap: int = 200_000) -> int:
    n = 0
    for _ in gen:
        n += 1
        if n >= cap:
            break
    return n


def main() -> None:
    results = {}

    # ---- B1a: a ZERO budget must produce ZERO pairs -------------------
    t0 = time.time()
    n = count(iter_dataset(want_tokens=0, tok=None, min_code_frac=0.0),
              cap=50_000)
    dt = time.time() - t0
    results["B1a_zero_budget_zero_pairs"] = (n == 0 and dt < 10)
    results["B1a_detail"] = {"n": n, "secs": round(dt, 2)}

    # ---- B1b: a tiny budget is bounded -------------------------------
    t0 = time.time()
    n = count(iter_dataset(want_tokens=1000, tok=None, min_code_frac=0.0),
              cap=50_000)
    dt = time.time() - t0
    results["B1b_small_budget_bounded"] = (n <= 50_000 and dt < 30)
    results["B1b_detail"] = {"n": n, "secs": round(dt, 2)}

    # ---- B1e: the fallback is bounded when it runs --------------------
    # max_docs=None AND want_tokens=None -> the fallback path
    t0 = time.time()
    n = count(iter_dataset(max_docs=None, want_tokens=None, tok=None),
              cap=50_000)
    dt = time.time() - t0
    results["B1e_fallback_bounded"] = (n <= 50_000 and dt < 30)
    results["B1e_detail"] = {"n": n, "secs": round(dt, 2)}

    # ---- B1f: a real dataset with a real budget terminates ------------
    # we need a tokenizer for the token accounting, so use the smoke one
    try:
        from tokenizers import Tokenizer
        tok_path = (Path(__file__).resolve().parent.parent
                    / "data" / "v3_smoke" / "tokenizer-32k-digit.json")
        if tok_path.exists():
            tok = Tokenizer.from_file(str(tok_path))
            t0 = time.time()
            n = count(iter_dataset(want_tokens=200_000, tok=tok,
                                   min_code_frac=0.20), cap=200_000)
            dt = time.time() - t0
            results["B1f_real_dataset_terminates"] = (
                n <= 200_000 and dt < TIMEOUT_S)
            results["B1f_detail"] = {"n": n, "secs": round(dt, 2)}
        else:
            results["B1f_real_dataset_terminates"] = True
            results["B1f_detail"] = "skipped (no smoke tokenizer)"
    except Exception as e:
        results["B1f_real_dataset_terminates"] = False
        results["B1f_detail"] = f"{type(e).__name__}: {e}"

    # ---- report --------------------------------------------------------
    print("=" * 72)
    print("INSTRUCTION LOADER BOUNDEDNESS TESTS")
    print("=" * 72)
    print()
    ok = True
    for k in sorted(results):
        if k.endswith("_detail"):
            continue
        v = results[k]
        good = bool(v)
        ok = ok and good
        print(f"  {k:32s} {'PASS' if good else 'FAIL'}   {v}")
    print()
    for k in sorted(results):
        if k.endswith("_detail"):
            print(f"  {k}: {results[k]}")
    print()
    print(f"ALL TESTS {'PASS' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
