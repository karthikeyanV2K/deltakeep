"""Check the GENERATED corpus-v3 kernel before it is pushed.

WHY A GATE ON THE GENERATED FILE
--------------------------------
The Kaggle kernel is not the source file: `scripts/build_v3_kaggle.py` INLINES
`data/build_v3.py` (and `data/code_hints.py`, `data/instructions.py`) into a
single self-contained `kernel.py`, because Kaggle only materialises the
code_file next to kernel.py.

So a fix in `data/build_v3.py` does NOT reach Kaggle until the kernel is
REBUILT - and a kernel built before the fix is a kernel that still carries
the bug. This gate proves, on the exact file that will be pushed, that:

  G2  it parses
  G3  the digit counter is the ASCII-only one (and the Unicode-wide one is
      gone from executable code)
  G4  the digit-atom GUARD is still there - the gate must still be able to
      FAIL, otherwise a broken tokenizer would sail through
  G5  the splitter is the one production uses (Split(Regex(r"\\d"))), i.e.
      it was not weakened while fixing the counter
  G6  the driver still replaces main() and still uploads the dataset
  G7  the dataset metadata slug matches the kernel slug + "-data"

Run:
    python scripts/check_v3_kernel_gate.py [kaggle/v3-python]
Exit code 0 = safe to push.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "kaggle" / "v3-python"
    kernel = out / "kernel.py"
    meta_p = out / "kernel-metadata.json"

    if not kernel.exists():
        print(f"MISSING {kernel} - run scripts/build_v3_kaggle.py first")
        sys.exit(1)
    src = kernel.read_text(encoding="utf-8")
    code = "\n".join(ln for ln in src.splitlines()
                     if not ln.lstrip().startswith("#"))

    print(f"gate file: {kernel}  ({kernel.stat().st_size:,} bytes)")

    print("G2  syntax")
    try:
        ast.parse(src)
        check("kernel.py parses", True)
    except SyntaxError as e:
        check("kernel.py parses", False, f"{e}")
        return

    print("G3  the digit counter is the ASCII-only one")
    check('ASCII counter present', 'c in "0123456789"' in code)
    check("Unicode-wide counter gone", ".isdigit()" not in code)

    print("G4  the digit-atom guard can still FAIL")
    check("DIGIT-ATOM VERIFY FAILED message present",
          "DIGIT-ATOM VERIFY FAILED" in src)
    check("the guard raises", "raise SystemExit" in code)

    print("G5  the splitter was not weakened")
    check("Split(Regex(r'\\d'), behavior='isolated') present",
          'Split(Regex(r"\\d"), behavior="isolated")' in src
          or "Split(Regex(r'\\d'), behavior='isolated')" in src)

    print("G6  the driver still isolates the source and uploads the dataset")
    check("driver replaces main()", "_orig_main = main" in src
          or "def main(*_a, **_k):" in src)
    check("ISOLATION proof is printed", "ISOLATION SRC=" in src)
    check("datasets create is called", "datasets" in code and "create" in code)
    check("the CLI is upgraded before use", "pip" in code and "install" in code)

    print("G8  EVERY shard is staged (the top-up must not be dropped)")
    check("staging globs the shards by kind",
          'shard_*_{_kind}_u16.bin' in code)
    check("both train and eval are staged",
          'for _kind in ("train", "eval")' in code)
    check("the old exact-name staging list is gone",
          '_wanted = [f"shard_{SRC}_train_u16.bin"' not in code)
    check("the shards are concatenated into the 2 known names",
          "_stage_group" in code and "w.write(chunk)" in code)

    print("G9  the dataset is PUBLIC (cross-account attachment)")
    # G9 USED TO CHECK A DECORATIVE STRING.
    #
    # It asserted `"isPrivate": False` appeared in the kernel source. That
    # string is in `dataset-metadata.json`, and MEASURED IN THE CLI'S OWN
    # SOURCE (kaggle_api_extended.py 2.2.5):
    #
    #     def dataset_create_new(self, folder, public: bool = False, ...):
    #         request.is_private = not public      # the FLAG, not the file
    #
    #     def dataset_create_version(...):
    #         body = ApiCreateDatasetVersionRequestBody()
    #         ...                                 # NO is_private field
    #
    # So the CLI NEVER READS `isPrivate` for datasets, and a version
    # upload can never change visibility. G9 passed while all six corpus
    # datasets were PRIVATE - defect 13, the same shape as every other
    # finding in this project: a gate that reports success while the
    # thing it guards is wrong.
    #
    # G9 NOW CHECKS THE FLAG THE CLI ACTUALLY READS.
    check("the create command passes --public (the flag the CLI reads)",
          '"--public"' in code)
    check("the metadata still declares the intent",
          '"isPrivate": False' in src)

    print("G10 the upload can replace an EXISTING dataset")
    check("datasets version is attempted", '"datasets", "version"' in code)
    check("the upload result is printed",
          "DATASET_UPLOAD_RC" in src)
    check("a duplicate-slug error is tolerated",
          "already in use" in code)
    check("the driver asks whether the dataset already exists",
          "def _slug_exists" in code)
    check("the uploaded size is VERIFIED against the staged size",
          "UPLOAD_VERIFY" in src and "_got_size" in code)
    check("a stale dataset raises instead of passing silently",
          "raise SystemExit(2)" in code)

    print("G7  metadata matches the dataset the kernel will upload")
    if not meta_p.exists():
        check("kernel-metadata.json exists", False, str(meta_p))
    else:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        check("kernel-metadata.json exists", True)
        check("code_file is kernel.py", meta.get("code_file") == "kernel.py")
        check("cpu only (no GPU quota spent)", meta.get("enable_gpu") is False)
        kid = meta.get("id", "")
        # the dataset slug is CONSTRUCTED at runtime from DATASET_SLUG, so the
        # literal "<id>-data" is never in the source
        check(f"DATASET_SLUG is set to {kid}", f'DATASET_SLUG = "{kid}"' in src)
        check("the dataset id is DATASET_SLUG + '-data'",
              'f"{DATASET_SLUG}-data"' in src)
        check("the dataset title is derived from the source",
              '"title": f"corpus v3 ' in src)

    print()
    if FAILURES:
        print(f"V3 KERNEL GATE FAILED ({len(FAILURES)}): {FAILURES}")
        print("DO NOT PUSH.")
        sys.exit(1)
    print("V3 KERNEL GATE PASS - safe to push")


if __name__ == "__main__":
    main()
