"""Convert the TRAINING kernel templates from .format() to .replace().

WHY
---
The corpus kernel's FOOTER was converted (that fixed the "set of dict"
bug). The TRAINING kernels still use .format(), so every literal brace in
them must be doubled - and a missed one is a runtime bug, not a
generation-time error:

    blob = {{"step": step, ...}}      -> becomes a SET containing a dict
    torch.save(blob, ...)             -> TypeError: unhashable type: 'dict'

That is exactly what killed all 3 training arms. And the log lines show
the same problem:
    step {step}/{steps} loss {ml:.4f}   -> printed literally

So we convert the training templates to .replace() with sentinels, the
same as the corpus FOOTER. Then the braces are single and correct.

Run:
    py -3.13 scripts/_convert_train_templates.py
"""
from __future__ import annotations

import re
from pathlib import Path

P = Path(__file__).resolve().parent / "build_train_kernels.py"
src = P.read_text(encoding="utf-8")

# The two templates: PRETRAIN_KERNEL and (in build_sft_kernel.py) SFT_KERNEL
# We convert PRETRAIN_KERNEL here. The SFT one is in a different file.

# 1. find PRETRAIN_KERNEL = ''' ... '''
m = re.search(r"PRETRAIN_KERNEL = '''(.*?)'''", src, re.S)
if not m:
    raise SystemExit("PRETRAIN_KERNEL not found")
body = m.group(1)

n_open = body.count("{{")
n_close = body.count("}}")
print(f"PRETRAIN_KERNEL: {n_open} '{{{{' and {n_close} '}}}}' to undouble")
for ph in ("{arm}", "{seed}", "{seat}", "{tokens}", "{steps}", "{batch}",
           "{ckpt_title}", "{ckpt_slug}"):
    c = body.count(ph)
    if c:
        print(f"  placeholder {ph}: {c}")

# undouble the braces
body = body.replace("{{", "{").replace("}}", "}")

# replace the placeholders with sentinels
for ph in ("arm", "seed", "seat", "tokens", "steps", "batch",
           "ckpt_title", "ckpt_slug"):
    body = body.replace("{" + ph + "}", "__" + ph.upper() + "__")

new_foot = "PRETRAIN_KERNEL = '''" + body + "'''"
src = src[:m.start()] + new_foot + src[m.end():]

# 2. the format() call site
old_call = """    return (PRETRAIN_KERNEL.format(
        arm=arm, seed=seed, seat=seat, tokens=tokens, steps=steps,
        batch=batch, ckpt_title=ckpt_title, ckpt_slug=ckpt_slug)
        + retention"""
new_call = """    return (PRETRAIN_KERNEL
            .replace("__ARM__", str(arm))
            .replace("__SEED__", str(seed))
            .replace("__SEAT__", str(seat))
            .replace("__TOKENS__", str(tokens))
            .replace("__STEPS__", str(steps))
            .replace("__BATCH__", str(batch))
            .replace("__CKPT_TITLE__", ckpt_title)
            .replace("__CKPT_SLUG__", ckpt_slug)
        + retention"""
if old_call not in src:
    raise SystemExit("the format() call site not found")
src = src.replace(old_call, new_call)

P.write_text(src, encoding="utf-8")
print("\nrewritten: scripts/build_train_kernels.py")
print("PRETRAIN_KERNEL now uses .replace() with __ARM__/__SEED__/... sentinels")
