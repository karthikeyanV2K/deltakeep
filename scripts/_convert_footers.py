"""Convert the PRETRAIN_FOOTER and SFT_FOOTER to .replace() too.

The bug class: a template that uses .format() needs every literal brace
doubled, and a missed one is a RUNTIME bug - not a generation-time error.
The PRETRAIN_KERNEL's footer (the actual training loop) is a SEPARATE
string, so converting the kernel part was not enough:

    log(f"  step {{step}}/{{steps}} loss {{ml:.4f}}")
        -> the log printed its own braces
    blob = {{"step": step, ...}}
        -> a SET containing a dict
        -> TypeError: unhashable type: 'dict'
        -> killed all 3 training arms at the first checkpoint save

THE RULE, WRITTEN DOWN
----------------------
A template that is rendered with .format() must have EVERY literal brace
doubled, and every real placeholder single. That is a rule with no
syntax to help you, so we stop using .format() for templates entirely:
every template uses .replace() with __SENTINEL__ placeholders, and the
braces in the body are always single.

Run:
    py -3.13 scripts/_convert_footers.py
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

TARGETS = [
    (HERE / "build_train_kernels.py", "PRETRAIN_FOOTER",
     ["{arm}", "{seed}", "{seat}", "{tokens}", "{steps}", "{batch}",
      "{ckpt_title}", "{ckpt_slug}"]),
    (HERE / "build_sft_kernel.py", "SFT_FOOTER",
     ["{seed}", "{tokens}", "{steps}", "{batch}"]),
]


def convert(path: Path, name: str, placeholders: list[str]) -> None:
    src = path.read_text(encoding="utf-8")
    m = re.search(name + r" = '''(.*?)'''", src, re.S)
    if not m:
        print(f"  {name:18s} NOT FOUND in {path.name}")
        return
    body = m.group(1)
    n_open = body.count("{{")
    n_close = body.count("}}")
    print(f"  {name:18s} {n_open} doubled-open, {n_close} doubled-close")
    body = body.replace("{{", "{").replace("}}", "}")
    for ph in placeholders:
        key = ph.strip("{}")
        body = body.replace(ph, "__" + key.upper() + "__")
    src = src[:m.start()] + name + " = '''" + body + "'''" + src[m.end():]
    path.write_text(src, encoding="utf-8")
    print(f"  {name:18s} converted")


def main() -> None:
    for path, name, phs in TARGETS:
        convert(path, name, phs)


if __name__ == "__main__":
    main()
