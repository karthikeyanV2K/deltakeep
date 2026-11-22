"""How many CODE instruction pairs do we actually get, and from where?

WHY THIS MATTERS
----------------
Our target is a CODING assistant. So the instruction mix must be code-heavy.
But the sources have wildly different sizes:
    no_robots      9,499 pairs  (human-written, mixed categories)
    OpenHermes-2.5 1M pairs    (mixed, but code is a minority category)
    CodeAlpaca-20k  20k pairs  (PURE code)

If we consume sources in order until the token target is met, OpenHermes's
1M pairs would satisfy a 180M-token target on their own, and CodeAlpaca
would never be reached. The result would be a prose assistant, not a coding
one — and we would not notice, because the corpus gate only checks TOKEN
COUNTS, not the code/prose ratio.

This script measures the code share of each source so the mix can be set
deliberately instead of accidentally.

Run:
    py -3.13 scripts/measure_code_share.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

CODE_HINTS = re.compile(
    r"```|def |class |import |return |print\(|function |```python|"
    r"```js|```java|```c\+\+|SELECT |curl |git |npm |pip ", re.I)


def code_score(text: str) -> float:
    """Fraction of lines that look like code."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    hits = sum(1 for ln in lines
               if CODE_HINTS.search(ln) or ln.startswith(("    ", "\t")))
    return hits / len(lines)


def sample_source(name, cfg, split_key, tag, n=1500):
    from datasets import load_dataset
    out = {"source": tag, "pairs": 0, "code_lines": [], "categories": Counter()}
    try:
        ds = load_dataset(name, cfg, split="train", streaming=True)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
        return out
    try:
        for ex in ds:
            p, c = _extract(ex, split_key)
            if not p or not c:
                continue
            out["pairs"] += 1
            out["code_lines"].append(code_score(c))
            cat = ex.get("category")
            if cat:
                out["categories"][cat] += 1
            if out["pairs"] >= n:
                break
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return out


def _extract(ex, split_key):
    if split_key == "messages":
        m = ex.get("messages") or []
        return ((m[0].get("content", ""), m[1].get("content", ""))
                if len(m) >= 2 else ("", ""))
    if split_key == "conversations":
        c = ex.get("conversations") or []
        return ((c[0].get("value", ""), c[1].get("value", ""))
                if len(c) >= 2 else ("", ""))
    i = ex.get("instruction", "")
    inp = ex.get("input", "")
    return (i + (f"\n{inp}" if inp else ""), ex.get("output", ""))


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))
    from instructions import SPECS
    report = {}
    for name, cfg, split_key, tag in SPECS:
        print(f"sampling {tag} ...", flush=True)
        r = sample_source(name, cfg, split_key, tag)
        cl = r.pop("code_lines", [])
        if cl:
            import statistics
            r["mean_code_line_fraction"] = round(statistics.mean(cl), 4)
            r["code_heavy_fraction"] = round(
                sum(1 for v in cl if v > 0.5) / len(cl), 4)
        r["categories"] = dict(r["categories"].most_common(12))
        report[tag] = r
        print(f"  {tag}: pairs={r['pairs']:,} "
              f"code_line_frac={r.get('mean_code_line_fraction','?')} "
              f"code_heavy={r.get('code_heavy_fraction','?')}")
        if r.get("categories"):
            top = list(r["categories"].items())[:6]
            print(f"  categories: {top}")

    print()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print()
    print("HOW TO USE THIS")
    print("  The instruction mix must be code-heavy for a CODING assistant.")
    print("  If OpenHermes is only ~20% code and CodeAlpaca is ~80%, then")
    print("  consuming sources in order will produce a PROSE assistant.")
    print("  The fix is to set a per-source TOKEN BUDGET, not a per-source")
    print("  ORDER. See data/instructions.py iter_dataset(budgets=...).")


if __name__ == "__main__":
    main()
