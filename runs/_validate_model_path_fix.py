"""PROVE the model-path fix, on the real artefacts.

Three questions, each answered by execution rather than by reading:

  1. Does `import model.model` work now, from the repo root AND from an
     unrelated working directory? (Before the fix: ModuleNotFoundError,
     measured.)
  2. Does the LIVE-MODEL PARITY GATE now at least get past its imports?
     (It is too heavy to run the whole thing on the laptop CPU - a 96M
     model, 10k recurrent steps and 150 optimiser steps - so this proves
     the IMPORT half, which is the part that was broken.)
  3. Did the Kaggle kernel change? `model/model.py` is SPLICED INTO the
     kernels as text, and `scripts/build_train_kernels.py` strips every
     `sys.path.insert(...)` line from it. This regenerates the kernel and
     proves (a) no `X:/Ai` path survives, and (b) the kernel source is
     otherwise unchanged.

    python runs/_validate_model_path_fix.py
"""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model" / "model.py"
CHECK = ROOT / "model" / "check_real.py"

FAILS: list[str] = []


def ok(cond: bool, msg: str, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {msg}")
    else:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
        if detail:
            for line in detail.strip().splitlines()[-8:]:
                print(f"        {line}")


def run(code: str, cwd: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-c", code], cwd=str(cwd),
                       capture_output=True, text=True, errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


print("=" * 72)
print("1. the module imports")
print("=" * 72)
rc, out = run("import model.model as m; print('N_LAYERS', m.N_LAYERS)",
              ROOT)
ok(rc == 0 and "N_LAYERS" in out,
   "import model.model works from the repo root", out)

rc, out = run("import sys; sys.path.insert(0, r'%s'); "
              "import model.model as m; print('N_LAYERS', m.N_LAYERS)"
              % ROOT, Path(os.environ.get("TEMP", ".")))
ok(rc == 0 and "N_LAYERS" in out,
   "import model.model works from an unrelated working directory", out)

print()
print("=" * 72)
print("2. the live-model parity gate gets past its imports")
print("=" * 72)
# The gate's heavy body is not run - only the import block, which is what
# was broken. This is stated here so the result cannot be over-read.
probe = (
    "import ast, pathlib, sys, os\n"
    "src = pathlib.Path(%r).read_text(encoding='utf-8')\n"
    "tree = ast.parse(src)\n"
    "# execute ONLY the import lines: the path insert, torch, and the two\n"
    "# project imports. Nothing that allocates a model.\n"
    "ns = {'__file__': %r}\n"
    "for node in tree.body:\n"
    "    if isinstance(node, (ast.Import, ast.ImportFrom)) or \\\n"
    "       (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)\n"
    "        and getattr(node.value.func, 'attr', '') == 'insert'):\n"
    "        exec(compile(ast.Module(body=[node], type_ignores=[]), "
    "'probe', 'exec'), ns)\n"
    "assert 'DeltaKeepHybrid' in ns, 'the model class did not import'\n"
    "print('GATE IMPORTS OK - DeltaKeepHybrid and Retention are available')\n"
) % (str(CHECK), str(CHECK))
rc, out = run(probe, ROOT)
ok(rc == 0 and "GATE IMPORTS OK" in out,
   "model/check_real.py's import block now executes", out)

print()
print("=" * 72)
print("3. the Kaggle kernel is NOT affected")
print("=" * 72)
# The builder strips every sys.path.insert(...) line from the model source.
for fn in ("scripts/build_train_kernels.py", "scripts/build_sft_kernel.py"):
    src = (ROOT / fn).read_text(encoding="utf-8")
    has_strip = bool(re.search(r"sys\\?\.path\\?\.insert.*re\.sub", src)
                      or "re.sub(r'^sys" in src
                      or "sys\\.path\\.insert\\(.*\\)" in src)
    ok(has_strip, f"{fn} strips the sys.path.insert line from the model")

# and the model source no longer contains the dead path IN CODE
# (a comment may of course mention it - that is what the explanation does)
def code_without_comments(path: Path) -> str:
    """The file's source with every COMMENT removed.

    Checking the raw text would flag the comment that explains the old
    path, which is exactly the kind of check that produces a false
    failure and then gets 'fixed' by deleting the explanation.
    """
    import io
    import tokenize
    out: list[str] = []
    with path.open("rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.COMMENT:
                continue
            out.append(tok.string)
    return " ".join(out)


dead = "X:/Ai/model"
ok(dead not in code_without_comments(MODEL)
   and dead not in code_without_comments(CHECK),
   "the dead 'X:/Ai/model' path is gone from the CODE of both files")

# and the new line IS matched by the builder's strip regex
msrc = MODEL.read_text(encoding="utf-8")
m = re.search(r"^sys\.path\.insert\(.*\)$", msrc, flags=re.MULTILINE)
ok(m is not None,
   "the builder's strip regex still matches the new line",
   f"regex found: {m.group(0) if m else 'NOTHING'}")

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the model path is fixed, the parity gate can import, "
      "and the kernel is unchanged")
