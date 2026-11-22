"""Code detection heuristics — shared by the instruction loader and the
measurement script.

WHY A SEPARATE MODULE
----------------------
Two places need to agree on "does this look like code":
  - data/instructions.py  (filters the instruction mix)
  - scripts/measure_code_share.py  (measures the mix)
If they used different heuristics, the measurement would not describe the
filter. One module, one definition.

THE HEURISTIC
--------------
A line counts as code if it:
  - contains a code keyword or fence (```python, def, class, import, ...)
  - OR is indented (leading whitespace) — the strongest signal in Python
  - OR looks like a shell/DB/web call (SELECT, curl, git, npm, pip)

The fraction of code lines in a completion is the "code score". A pair with
a code score above the threshold is a code example.

MEASURED (2026-11-22, 1,500 pairs per source):
    no_robots      mean 0.037   code-heavy(>0.5) 3.2%
    openhermes     mean 0.169   code-heavy(>0.5) 14.7%
    codealpaca     mean 0.491   code-heavy(>0.5) 47.3%
"""
from __future__ import annotations

import re

CODE_KEYWORDS = re.compile(
    r"```|^\s*(def|class|import|from|return|if|elif|else|for|while|try|"
    r"except|with|lambda|async|await|yield|raise|assert|print|pass|break|"
    r"continue|global|nonlocal|var|let|const|function|public|private|"
    r"protected|static|void|int|str|bool|float|double|long|char|struct|"
    r"typedef|include|package|namespace|public|new|delete|null|nil)\b|"
    r"self\.|this\.|console\.|System\.out|printf\(|println\(|fmt\.|"
    r"SELECT\s|INSERT\s|UPDATE\s|DELETE\s|CREATE\s|DROP\s|"
    r"curl\s|wget\s|git\s|npm\s|pip\s|yarn\s|cargo\s|docker\s|"
    r"#!/|<\?php|<html|<div|</\w+>",
    re.IGNORECASE | re.MULTILINE)

FENCE = re.compile(r"```")


def code_line_fraction(text: str) -> float:
    """Fraction of non-blank lines in `text` that look like code."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    hits = 0
    for ln in lines:
        if CODE_KEYWORDS.search(ln):
            hits += 1
        elif ln.startswith(("    ", "\t")):
            hits += 1
    return hits / len(lines)


def has_code_fence(text: str) -> bool:
    return bool(FENCE.search(text))


def is_code_heavy(text: str, min_frac: float = 0.5) -> bool:
    return code_line_fraction(text) >= min_frac
