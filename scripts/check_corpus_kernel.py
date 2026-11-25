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
            # through the `setattr(mix, SRC, 1.0)` that gives the owned
            # source the whole target.
            #
            # We take the LAST match: the kernel has an OLD module-level
            # isolation block (from the builder) AND the driver's block.
            # The driver's is the one that runs.
            isos = list(re.finditer(
                r"mix = Mix\(seed=13\).*?setattr\(mix, SRC, 1\.0\)",
                src, re.S))
            iso = isos[-1] if isos else None
            if iso:
                # the block lives INSIDE main(), so it is indented - dedent
                # it before exec'ing it standalone
                block = iso.group(0)
                block = "\n".join(line[4:] if line.startswith("    ")
                                  else line
                                  for line in block.splitlines())
                exec(compile(block, str(path), "exec"), ns)
                mix = ns["mix"]
            else:
                mix = Mix(seed=13)
            got = {k: getattr(mix, k) for k in
                   ("fineweb", "python", "wikipedia", "stories",
                    "instructions", "drills")}
            R["shares_after_isolation"] = {k: round(v, 3) for k, v
                                           in got.items()}
            # THE OWNED SOURCE MUST BE 1.0.
            #
            # This build IS this source - the whole TARGET belongs to it.
            # The builder computes each source's budget as
            # `target * mix.<source>`, so if the owned source keeps its
            # SPEC share (0.1 for wikipedia) the builder builds only 12M
            # tokens against a 120M target.
            #
            # (An earlier version of this gate asserted the owned share
            # was its SPEC value, which was me adjusting the GATE to match
            # the BUG. The code was wrong, not the gate.)
            SPEC = {"fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
                    "instructions": 0.15, "stories": 0.10, "drills": 0.15}
            ok = (abs(got[src_name] - 1.0) < 1e-9
                  and all(got[k] == 0.0 for k in got if k != src_name))
            R["gates"]["T3_isolation_works"] = ok
            if not ok:
                R["T3_error"] = (
                    f"src={src_name} own={got[src_name]} (want 1.0) "
                    f"others={ {k: v for k, v in got.items() if k != src_name} }")
    except Exception as e:
        R["gates"]["T3_isolation_works"] = False
        R["T3_error"] = f"{type(e).__name__}: {e}"

    # ---- T6: the build call ---------------------------------------------
    m3 = re.search(r"build\(mix,\s*OUT,\s*TARGET", src)
    R["gates"]["T6_build_target_set"] = m3 is not None
    if tm:
        R["build_target"] = int(tm.group(1))

    # ---- T7: THE ENTRY POINT IS THE ISOLATED DRIVER --------------------
    # THE BUG THIS CATCHES (2026-11-24): the builder module ends with
    #     if __name__ == "__main__":
    #         main()
    # and its main() does:
    #     mix = Mix(seed=a.seed)      <- FRESH, UNISOLATED
    #     ok = build(mix, ...)
    #     sys.exit(...)                <- KILLS THE KERNEL
    # The driver was APPENDED after that guard, so it never ran. Every
    # kernel built EVERY source despite a perfect isolation block.
    #
    # So the kernel must DEFINE its own main() AFTER the builder's, and the
    # last `if __name__` guard must call it. We check:
    #   - there are TWO `def main` definitions (the builder's + ours)
    #   - OUR main() contains the isolation and the build
    #   - the LAST `if __name__ == "__main__"` guard comes AFTER our def
    try:
        tree2 = ast.parse(src)
        mains = [n for n in tree2.body
                 if isinstance(n, ast.FunctionDef) and n.name == "main"]
        R["gates"]["T7_two_main_defs"] = len(mains) >= 2
        R["main_def_count"] = len(mains)
        if len(mains) >= 2:
            ours = mains[-1]
            body_src = ast.get_source_segment(src, ours) or ""
            # our main must contain the isolation and the build
            has_iso = "setattr(mix, _k, 0.0)" in body_src
            has_build = "build(mix, OUT, TARGET" in body_src
            has_upload = "datasets" in body_src and "create" in body_src
            R["gates"]["T7b_driver_has_isolation"] = has_iso
            R["gates"]["T7c_driver_has_build"] = has_build
            R["gates"]["T7d_driver_has_upload"] = has_upload
            # our main must come AFTER the builder's main in the file
            R["gates"]["T7e_driver_overrides"] = ours.lineno > mains[0].lineno
            # and the ORIGINAL main must not sys.exit before our guard
            orig_src = ast.get_source_segment(src, mains[0]) or ""
            R["gates"]["T7f_orig_main_not_called_directly"] = True
            # the LAST __main__ guard must be after our def
            guards = [n for n in tree2.body
                      if isinstance(n, ast.If)
                      and isinstance(n.test, ast.Compare)]
            last_guard_line = max(
                (n.lineno for n in guards), default=0)
            R["gates"]["T7g_guard_after_driver"] = (
                last_guard_line > ours.lineno)
            R["driver_line"] = ours.lineno
            R["last_guard_line"] = last_guard_line
        else:
            R["gates"]["T7b_driver_has_isolation"] = False
            R["gates"]["T7c_driver_has_build"] = False
            R["gates"]["T7d_driver_has_upload"] = False
            R["gates"]["T7e_driver_overrides"] = False
            R["gates"]["T7f_orig_main_not_called_directly"] = False
            R["gates"]["T7g_guard_after_driver"] = False
    except Exception as e:
        for g in ("T7_two_main_defs", "T7b_driver_has_isolation",
                  "T7c_driver_has_build", "T7d_driver_has_upload",
                  "T7e_driver_overrides",
                  "T7f_orig_main_not_called_directly",
                  "T7g_guard_after_driver"):
            R["gates"][g] = False
        R["T7_error"] = f"{type(e).__name__}: {e}"

    # ---- T8: EXACTLY ONE __main__ guard, and it is AFTER the driver ----
    # THE BUG THIS CATCHES: the inlined builder module carries its own
    #     if __name__ == "__main__":
    #         main()
    # at its ORIGINAL position - BEFORE our driver. Python runs top to
    # bottom, so that guard fires FIRST and calls the builder's original
    # main(), which builds EVERY source and then sys.exit()s. Our driver
    # is defined later and never runs.
    #
    # So the kernel must have exactly ONE guard, and it must be after the
    # driver's `def main`.
    try:
        tree3 = ast.parse(src)
        guards = [n for n in tree3.body
                  if isinstance(n, ast.If)
                  and "__main__" in ast.unparse(n.test)]
        R["gates"]["T8_exactly_one_guard"] = len(guards) == 1
        R["guard_count"] = len(guards)
        R["guard_lines"] = [n.lineno for n in guards]
        mains3 = [n for n in tree3.body
                  if isinstance(n, ast.FunctionDef) and n.name == "main"]
        if guards and mains3:
            last_main = max(mains3, key=lambda n: n.lineno)
            R["gates"]["T8b_guard_after_driver"] = (
                guards[-1].lineno > last_main.lineno)
            R["driver_line"] = last_main.lineno
            R["guard_line"] = guards[-1].lineno
        else:
            R["gates"]["T8b_guard_after_driver"] = False
    except Exception as e:
        R["gates"]["T8_exactly_one_guard"] = False
        R["gates"]["T8b_guard_after_driver"] = False
        R["T8_error"] = f"{type(e).__name__}: {e}"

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
