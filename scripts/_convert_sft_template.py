"""Convert the SFT kernel template from .format() to .replace().

Same reason as the pretrain template: the doubled braces become a set
containing a dict, and the checkpoint save dies with
    TypeError: unhashable type: 'dict'

Run:
    py -3.13 scripts/_convert_sft_template.py
"""
from __future__ import annotations

import re
from pathlib import Path

P = Path(__file__).resolve().parent / "build_sft_kernel.py"
src = P.read_text(encoding="utf-8")

m = re.search(r"SFT_KERNEL = '''(.*?)'''", src, re.S)
if not m:
    raise SystemExit("SFT_KERNEL not found")
body = m.group(1)

n_open = body.count("{{")
n_close = body.count("}}")
print(f"SFT_KERNEL: {n_open} doubled-open and {n_close} doubled-close "
      f"to undouble")
for ph in ("seed", "tokens", "steps", "batch"):
    c = body.count("{" + ph + "}")
    if c:
        print(f"  placeholder {{{ph}}}: {c}")

body = body.replace("{{", "{").replace("}}", "}")
for ph in ("seed", "tokens", "steps", "batch"):
    body = body.replace("{" + ph + "}", "__" + ph.upper() + "__")

src = src[:m.start()] + "SFT_KERNEL = '''" + body + "'''" + src[m.end():]

old_call = """    return (SFT_KERNEL.format(seed=seed, tokens=tokens, steps=steps,
                               batch=batch)
            + retention"""
new_call = """    return (SFT_KERNEL
            .replace("__SEED__", str(seed))
            .replace("__TOKENS__", str(tokens))
            .replace("__STEPS__", str(steps))
            .replace("__BATCH__", str(batch))
            + retention"""
if old_call not in src:
    raise SystemExit("the format() call site not found")
src = src.replace(old_call, new_call)

P.write_text(src, encoding="utf-8")
print("\nrewritten: scripts/build_sft_kernel.py")
