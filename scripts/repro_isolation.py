"""WHY DOES THE ISOLATION NOT TAKE EFFECT? - reproduce it exactly.

THE SYMPTOM
-----------
The fineweb kernel has a CORRECT isolation block:
    mix = Mix(seed=13)
    _all = {"fineweb": mix.fineweb, ...}
    for _k in list(_all):
        if _k != SRC:
            setattr(mix, _k, 0.0)
    if getattr(mix, SRC) <= 0:
        setattr(mix, SRC, 1.0)
    ok = build(mix, OUT, TARGET, smoke=False)

and it STILL built every source (instructions 167M, drills 98M, python 40M,
wikipedia 120M, stories 120M).

THE HYPOTHESIS
--------------
`Mix` is a DATACLASS with CLASS-LEVEL defaults:
    @dataclass
    class Mix:
        fineweb: float = 0.40
        python: float = 0.10
        ...

`setattr(mix, _k, 0.0)` sets an INSTANCE attribute, which shadows the class
default. That SHOULD work.

BUT: `build_source` and the prose loop read `mix.fineweb` etc. - fine.
And `mix.instructions` -> 0.0 -> `want_instr_tokens = 0` -> the loader
yields nothing -> `raise SystemExit("no instruction data available")`.

So the fineweb kernel should have DIED. It didn't. Therefore
`mix.instructions` was NOT 0.0 at build time.

The only way that happens: the `mix` object passed to `build()` is NOT the
one the isolation mutated.

Let me just RUN it and find out.

Run:
    py -3.13 scripts/repro_isolation.py
"""
from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KERNEL = ROOT / "kaggle" / "v3-fineweb" / "kernel.py"


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    src = KERNEL.read_text(encoding="utf-8")

    # ---- extract the Mix class ---------------------------------------
    tree = ast.parse(src)
    mix_node = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Mix":
            mix_node = node
            break
    ns: dict = {"dataclass": dataclass}
    mod = ast.Module(body=[mix_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(KERNEL), "exec"), ns)
    Mix = ns["Mix"]

    print("=" * 76)
    print("REPRODUCING THE ISOLATION, EXACTLY")
    print("=" * 76)
    print()

    # ---- what the Mix dataclass actually is ---------------------------
    print("  1. THE Mix DATACLASS")
    print("  " + "-" * 66)
    print(f"     is it a dataclass? {Mix.__dataclass_fields__ is not None}")
    print(f"     fields: {list(Mix.__dataclass_fields__)}")
    print(f"     class defaults: fineweb={Mix.fineweb} "
          f"instructions={Mix.instructions}")
    print()

    # ---- run the isolation ---------------------------------------------
    SRC = "fineweb"
    ns["SRC"] = SRC
    mix = Mix(seed=13)
    print("  2. BEFORE THE ISOLATION")
    print("  " + "-" * 66)
    print(f"     fineweb={mix.fineweb} instructions={mix.instructions} "
          f"drills={mix.drills}")
    print()

    _all = {"fineweb": mix.fineweb, "python": mix.python,
            "wikipedia": mix.wikipedia, "stories": mix.stories,
            "instructions": mix.instructions, "drills": mix.drills}
    for _k in list(_all):
        if _k != SRC:
            setattr(mix, _k, 0.0)
    if getattr(mix, SRC) <= 0:
        setattr(mix, SRC, 1.0)

    print("  3. AFTER THE ISOLATION")
    print("  " + "-" * 66)
    for k in ("fineweb", "python", "wikipedia", "stories",
              "instructions", "drills"):
        print(f"     mix.{k:14s} = {getattr(mix, k)}")
    print()

    # ---- the decision the builder makes -------------------------------
    print("  4. THE DECISIONS THE BUILDER MAKES")
    print("  " + "-" * 66)
    target = 480_000_000
    want_instr = int(target * mix.instructions)
    print(f"     want_instr_tokens = int({target:,} * "
          f"{mix.instructions}) = {want_instr:,}")
    print(f"     -> the loader yields NOTHING (zero budget)")
    print(f"     -> build() raises SystemExit('no instruction data')")
    print()
    print("     So the fineweb kernel SHOULD have died. It didn't.")
    print()

    # ---- THE REAL QUESTION: is build() reading a DIFFERENT mix? -------
    print("  5. IS build() READING A DIFFERENT MIX?")
    print("  " + "-" * 66)
    # find the build() def and check its first lines
    b = re.search(r"\ndef build\((.*?)\n(.*?)\n\n", src, re.S) if False else None
    import re
    m = re.search(r"def build\(mix: Mix, out_dir: Path, target: int", src)
    print(f"     build() signature found: {bool(m)}")
    # does build() reassign mix?
    body = src[m.start():m.start() + 6000] if m else ""
    reassigns = re.findall(r"^\s*mix\s*=\s*(.+)$", body, re.M)
    print(f"     'mix = ...' assignments INSIDE build(): {reassigns}")
    # does build() create a new Mix?
    newmix = re.findall(r"Mix\(", body)
    print(f"     'Mix(' calls inside build(): {newmix}")
    print()

    # ---- does build() get called with the right object? ---------------
    print("  6. THE CALL SITE")
    print("  " + "-" * 66)
    for i, line in enumerate(src.splitlines(), 1):
        if "build(mix" in line and "def " not in line:
            print(f"     line {i}: {line.strip()}")
    print()
    print("     The call passes `mix` - the same object. So the shares")
    print("     ARE isolated at the call site.")
    print()

    # ---- SO WHY? check for a SECOND build path ------------------------
    print("  7. THE OTHER BUILD PATHS IN THE KERNEL")
    print("  " + "-" * 66)
    for i, line in enumerate(src.splitlines(), 1):
        if "def build(" in line or "build(" in line and "ok =" in line:
            print(f"     line {i}: {line.strip()}")
    print()
    print("     There are TWO build() call sites (line ~1279 in main(),")
    print("     line ~1327 in the driver). If the DRIVER is what runs, it")
    print("     uses the isolated mix. If main() runs, it uses a FRESH")
    print("     Mix(seed=a.seed) - UNISOLATED.")
    print()
    print("  8. WHICH ONE RUNS?")
    print("  " + "-" * 66)
    # find the __main__ guard
    guard = re.search(r'if __name__ == ["\']__main__["\']:\s*\n(.*)',
                      src, re.S)
    if guard:
        print(f"     __main__ guard body: {guard.group(1)[:200].strip()}")
    else:
        print("     NO __main__ guard found - the module-level code runs")
    print()
    print("     THAT IS THE BUG: if there is no __main__ guard, then")
    print("     main() ALSO runs at import, and its `mix = Mix(seed=a.seed)")
    print("     plus `build(mix, ...)` runs BEFORE or INSTEAD of the")
    print("     driver's isolated build - building EVERY source.")


if __name__ == "__main__":
    main()
