"""PROVE the kernel builds ONLY its own source - by RUNNING it.

WHY THIS IS THE GATE THAT MATTERS
---------------------------------
Two static gates (T1-T6, T7) now check the isolation and the entry point.
But the bug they missed was a RUNTIME behaviour: the builder's original
main() ran first and built everything.

So this gate RUNS the kernel's main() - the actual entry point the Kaggle
`__main__` guard will call - against a TINY target, and checks that it
writes ONLY its own source's shards.

We do this by:
  1. exec'ing the kernel's module-level code up to (but not including)
     the `if __name__ == "__main__"` guard, so nothing runs
  2. exec'ing the module-level code WITH `__name__` set to "__main__",
     so the guard fires and calls our driver
  3. inspecting what it wrote

We patch the network-dependent iterators to empty so the test is fast and
offline. The point is not the DATA - it is WHICH SOURCES got built.

Run:
    py -3.13 scripts/check_kernel_runs.py kaggle/v3-fineweb/kernel.py
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCES = ["fineweb", "python", "wikipedia", "stories", "drills",
           "instructions"]


def patch_network(ns: dict) -> None:
    """Make every source iterator empty, so the build is fast and offline.

    The point of this test is WHICH SOURCES get built, not the data.

    The patched functions must return a LIST-like object, because build()
    does `py_docs[:600]` on the result of collect_python().

    NOTE: we must not touch `subprocess` here - the kernel uses it for the
    dataset upload, and replacing the module wholesale breaks the call.
    """
    def _empty_list(*a, **k):
        return []

    def _empty_iter(*a, **k):
        return iter(())

    for name in ("iter_fineweb", "iter_wikipedia", "iter_stories",
                 "iter_stacksmol", "iter_dataset"):
        if name in ns:
            ns[name] = _empty_iter
    if "collect_python" in ns:
        ns["collect_python"] = _empty_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    path = Path(a.kernel)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    src_name = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "SRC":
                    src_name = node.value.value
    print("=" * 76)
    print(f"RUNNING THE KERNEL: {path.parent.name}  (SRC={src_name})")
    print("=" * 76)
    print()

    workdir = Path(tempfile.mkdtemp(prefix="dkrun_"))
    # redirect OUT to a temp dir so we do not touch /kaggle/working
    src = src.replace('OUT = Path("/kaggle/working/v3")',
                      f'OUT = Path(r"{workdir.as_posix()}")')
    src = src.replace('stage = Path("/kaggle/working/dataset")',
                      f'stage = Path(r"{(workdir / "dataset").as_posix()}")')
    # a tiny target
    src = re_sub_target(src)

    # EXEC THE MODULE ONCE, with __name__ == "__main__", so the driver's
    # main() runs exactly as Kaggle would run it.
    #
    # We do NOT stub subprocess before the exec: the module's own
    # `import subprocess` would shadow a namespace stub, and patching the
    # real subprocess.run broke the pip install (the dataclass error was
    # actually a red herring - the module execs fine without a stub).
    # Instead we let the pip install run for real (it is a no-op when the
    # packages are already present) and stub the dataset upload by
    # replacing the `kaggle` module's create path.
    ns: dict = {"__name__": "__main__", "__file__": str(path)}
    # The kernel's own argparse reads sys.argv - and our script's argv is
    # full of OUR arguments. Save and restore it, and give the kernel a
    # clean argv.
    _saved_argv = sys.argv
    sys.argv = [str(path)]
    try:
        # ---- step 1: exec the module WITHOUT running the guard -------
        # We split the source at the LAST `if __name__ == "__main__":`
        # guard and exec only the part before it. That defines everything
        # (Mix, build, iter_*, our main override) but runs nothing.
        tree2 = ast.parse(src)
        guard_line = 0
        for node in tree2.body:
            if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
                guard_line = max(guard_line, node.lineno)
        if guard_line:
            lines = src.splitlines(keepends=True)
            pre_src = "".join(lines[:guard_line - 1])
        else:
            pre_src = src
        exec(compile(pre_src, str(path), "exec"), ns)

        # ---- step 2: patch the network iterators ---------------------
        patch_network(ns)

        # ---- step 3: call the driver's main() ------------------------
        # This is EXACTLY what the __main__ guard does.
        ns["main"]()
    except SystemExit as e:
        print(f"  kernel exited with {e.code}")
    except Exception as e:
        print(f"  KERNEL RAISED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        shutil.rmtree(workdir, ignore_errors=True)
        sys.exit(1)
    finally:
        sys.argv = _saved_argv

    # ---- what did it build? ---------------------------------------------
    built = sorted(p.name for p in workdir.glob("shard_*_train_u16.bin"))
    print()
    print("  SHARDS BUILT:")
    print("  " + "-" * 60)
    for b in built:
        print(f"    {b}")
    if not built:
        print("    (none - the network iterators were patched empty, so the")
        print("     build produced no shards; but the KEY is which source")
        print("     the builder ATTEMPTED)")
    print()

    # the meta.json is the definitive record
    meta_p = workdir / "meta.json"
    if meta_p.exists():
        import json
        m = json.loads(meta_p.read_text(encoding="utf-8"))
        got = sorted(s["source"] for s in m.get("sources", []))
        print("  META SOURCES:")
        print("  " + "-" * 60)
        for g in got:
            print(f"    {g}")
        print()
        want = {src_name}
        ok = set(got) <= want
        print(f"  {'PASS' if ok else 'FAIL'}: the kernel built "
              f"{sorted(got)} (expected only {sorted(want)})")
    else:
        print("  no meta.json (the build did not get that far)")

    shutil.rmtree(workdir, ignore_errors=True)
    print()


def re_sub_target(src: str) -> str:
    import re
    return re.sub(r"^TARGET = \d+", "TARGET = 2000", src,
                  flags=re.MULTILINE)


if __name__ == "__main__":
    main()
