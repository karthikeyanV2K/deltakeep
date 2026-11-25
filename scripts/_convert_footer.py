"""Convert the FOOTER template from .format() to .replace().

WHY
---
The FOOTER contains real Python dict literals:
    _ITER_FOR_SOURCE = {"fineweb": ("fineweb",), ...}
    _all = {"fineweb": mix.fineweb, ...}

With str.format(), every literal brace must be doubled ({{ and }}), and a
single missed brace is a KeyError at GENERATION time - which is at least
loud. But it also means the template is full of confusing {{}} noise that
a future edit can silently break.

str.replace() has no such problem: the braces stay single, and the
placeholders are unmistakable sentinels that cannot appear in Python code.

This script rewrites the FOOTER's placeholders from {source}/{target}/
{slug} to __SOURCE__/__TARGET__/__SLUG__ and undoubles the braces.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

P = Path(__file__).resolve().parent / "build_v3_kaggle.py"
src = P.read_text(encoding="utf-8")

# 1. inside the FOOTER triple-quoted string, undouble the braces
m = re.search(r"FOOTER = '''\n(.*?)\n'''", src, re.S)
if not m:
    raise SystemExit("FOOTER not found")
body = m.group(1)

# count what we will change
n_open = body.count("{{")
n_close = body.count("}}")
print(f"FOOTER: {n_open} '{{{{' and {n_close} '}}}}' to undouble")
print(f"FOOTER: {body.count('{source}')} {{source}}, "
      f"{body.count('{target}')} {{target}}, "
      f"{body.count('{slug}')} {{slug}} placeholders")

# undouble ONLY the braces (not the single ones)
body = body.replace("{{", "{").replace("}}", "}")

# replace the placeholders with sentinels
body = body.replace("{source}", "__SOURCE__")
body = body.replace("{target}", "__TARGET__")
body = body.replace("{slug}", "__SLUG__")

# 2. replace the FOOTER in the file
new_foot = "FOOTER = '''\n" + body + "\n'''"
src = src[:m.start()] + new_foot + src[m.end():]

# 3. change the call site
src = src.replace(
    "+ FOOTER.format(source=source, target=target, slug=slug))",
    "+ FOOTER.replace(\"__SOURCE__\", source)\n"
    "                   .replace(\"__TARGET__\", str(target))\n"
    "                   .replace(\"__SLUG__\", slug))")

P.write_text(src, encoding="utf-8")
print("\nrewritten: scripts/build_v3_kaggle.py")
print("the FOOTER now uses .replace() with __SOURCE__/__TARGET__/__SLUG__")
