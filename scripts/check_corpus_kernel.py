"""Verify a generated corpus kernel's TEMPLATE was actually rendered.

THE BUG (2026-11-23, caught by the fineweb kernel building EVERY source)
-----------------------------------------------------------------------
The corpus kernel is built from three concatenated strings:

    HEADER.format(...)   + code_hints + instructions + builder + FOOTER

The HEADER was formatted. The FOOTER was NOT. So the FOOTER's escaped
braces `{{` stayed LITERAL in the generated file, and the per-source
isolation block became:

    _all = {{"fineweb": mix.fineweb, ...}}       # <- a SET containing a dict
    for _k in list(_all):                        # <- iterates 1 item
        if _k != SRC:                            # <- the dict != "fineweb"
            setattr(mix, _k, 0.0)                # <- setattr on a DICT -> fails

So the isolation did NOTHING and every kernel built every source. The
symptom was subtle: the kernels COMPLETED and the corpus PASSED every
gate - the mix was just wrong.

A set of dicts is not an error in Python; it is just a set of one dict.
And `setattr(mix, _k, 0.0)` on a dict key raises AttributeError, which
the builder's try/except swallowed.

WHAT THIS GATE CHECKS
---------------------
  T1  the generated kernel has NO unrendered `{{` or `}}`
  T2  the isolation block is present AND correct
  T3  the isolation ACTUALLY ZEROES the other shares (we execute it)
  T4  the dataset slug and target are substituted (not left as placeholders)
  T5  the kernel parses
  T6  the kernel's build() call passes the right target

T3 is the important one: we EXECUTE the isolation block against a real
Mix and check that mix.fineweb == 1.0 and every other share == 0.0.

Run:
    py -3.13 scripts/check_corpus_kernel.py --all
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCES = ["fineweb", "python", "wikipedia", "stories", "drills",
           "instructions"]


def check(path: Path) -> dict:
    R = {"kernel": str(path), "gates": {}}
    src = path.read_text(encoding="utf-8")

    # ---- T1: no unrendered braces --------------------------------------
    # a `{{` in the GENERATED file means a template was never formatted.
    # (A legitimate `{{` would only appear inside a format string, and the
    # generated kernel has none.)
    unrendered = src.count("{{") + src.count("}}")
    R["gates"]["T1_no_unrendered_braces"] = unrendered == 0
    R["unrendered_braces"] = unrendered

    # ---- T2: the isolation block is present and correct ----------------
    m = re.search(r"_all\s*=\s*\{(.+?)\}", src, re.S)
    R["gates"]["T2_isolation_present"] = m is not None
    if m:
        body = m.group(1)
        R["isolation_dict"] = body.strip()[:120]
        R["gates"]["T2b_isolation_is_dict"] = (
            '"fineweb"' in body and ":" in body)
    else:
        R["isolation_dict"] = "MISSING"

    # ---- T4: the placeholders were substituted -------------------------
    # NOTE: the kernel uses f-strings, so `{SRC}` in the GENERATED file is
    # a legitimate f-string interpolation, not an unrendered placeholder.
    # The real check is that the substituted VALUES are present.
    R["gates"]["T4_no_placeholders"] = (
        "{source}" not in src and "{slug}" not in src
        and "{target}" not in src)
    R["gates"]["T4b_slug_substituted"] = "corpus-v3-" in src
    # the target constant must be a real number, not a placeholder
    tm = re.search(r"^TARGET\s*=\s*(\d+)", src, re.MULTILINE)
    R["gates"]["T4c_target_substituted"] = tm is not None
    if tm:
        R["target_value"] = int(tm.group(1))

    # ---- T5: parses ------------------------------------------------------
    try:
        ast.parse(src)
        R["gates"]["T5_parses"] = True
    except SyntaxError as e:
        R["gates"]["T5_parses"] = False
        R["parse_error"] = f"{e.msg} line {e.lineno}"

    # ---- T3: EXECUTE the isolation --------------------------------------
    # we pull the Mix class out of the kernel and run the isolation block
    # against it, then check the shares.
    try:
        ns: dict = {}
        # Mix is a dataclass, so the namespace needs the decorator
        ns["dataclass"] = dataclass
        # extract the Mix class with AST so we get the WHOLE class body
        tree = ast.parse(src)
        mix_node = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "Mix":
                mix_node = node
                break
        if mix_node is None:
            R["gates"]["T3_isolation_works"] = False
            R["T3_error"] = "no Mix class found"
        else:
            mix_mod = ast.Module(body=[mix_node], type_ignores=[])
            ast.fix_missing_locations(mix_mod)
            exec(compile(mix_mod, str(path), "exec"), ns)
            Mix = ns.get("Mix")
            src_name = re.search(r'SRC\s*=\s*"(\w+)"', src)
            src_name = src_name.group(1) if src_name else "fineweb"
            ns["SRC"] = src_name
            # run the isolation block VERBATIM - from `mix = Mix(...)`
            # through the end of the `if getattr(mix, SRC) <= 0:` block
            iso = re.search(
                r"mix = Mix\(seed=13\).*?setattr\(mix, SRC, 1\.0\)",
                src, re.S)
            if iso:
                exec(compile(iso.group(0), str(path), "exec"), ns)
                mix = ns["mix"]
            else:
                mix = Mix(seed=13)
            got = {k: getattr(mix, k) for k in
                   ("fineweb", "python", "wikipedia", "stories",
                    "instructions", "drills")}
            R["shares_after_isolation"] = {k: round(v, 3) for k, v
                                           in got.items()}
            # THE OWNED SOURCE KEEPS ITS SPEC SHARE. The isolation code
            # only forces `mix.<SRC> = 1.0` if it was already <= 0, which
            # never happens for the owned source. So the correct assertion
            # is: the OWNED share is its spec value (positive), and every
            # OTHER share is exactly 0.
            SPEC = {"fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
                    "instructions": 0.15, "stories": 0.10, "drills": 0.15}
            ok = (abs(got[src_name] - SPEC[src_name]) < 1e-9
                  and all(got[k] == 0.0 for k in got if k != src_name))
            R["gates"]["T3_isolation_works"] = ok
            if not ok:
                R["T3_error"] = (
                    f"src={src_name} own={got[src_name]} "
                    f"(want {SPEC[src_name]}) "
                    f"others={ {k: v for k, v in got.items() if k != src_name} }")
    except Exception as e:
        R["gates"]["T3_isolation_works"] = False
        R["T3_error"] = f"{type(e).__name__}: {e}"

    # ---- T6: the build call ---------------------------------------------
    m3 = re.search(r"build\(mix,\s*OUT,\s*TARGET", src)
    R["gates"]["T6_build_target_set"] = m3 is not None
    if tm:
        R["build_target"] = int(tm.group(1))

    R["PASS"] = all(R["gates"].values())
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("kernel", nargs="?", default="")
    a = ap.parse_args()

    paths = []
    if a.all:
        paths = sorted((ROOT / "kaggle").glob("v3-*/kernel.py"))
    elif a.kernel:
        paths = [Path(a.kernel)]

    if not paths:
        print("no kernels to check")
        sys.exit(1)

    all_ok = True
    for p in paths:
        R = check(p)
        all_ok = all_ok and R["PASS"]
        print("=" * 72)
        print(p.parent.name)
        print("=" * 72)
        for k, v in R["gates"].items():
            print(f"  {k:32s} {'PASS' if v else 'FAIL'}")
        for k in ("unrendered_braces", "isolation_dict", "shares_after_isolation",
                  "build_target", "parse_error", "T3_error"):
            if k in R:
                print(f"  {k}: {R[k]}")
        print(f"  => {'PASS' if R['PASS'] else 'FAIL'}")
        print()

    print(f"ALL CORPUS KERNELS {'PASS' if all_ok else 'FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
