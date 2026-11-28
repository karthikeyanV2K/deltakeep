"""Poll everything and print ONE status page.

This is the command to run when you want to know where the whole project
is, without running four different scripts.

WHAT IT REPORTS
---------------
  1. the 6 corpus kernels (status on each account)
  2. the corpus datasets (do they exist yet?)
  3. the 4 training arms (pushed? running? done?)
  4. the GPU quota on all 4 accounts
  5. the watcher's last action
  6. the next thing that will happen

Run:
    py -3.13 scripts/status.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

CORPUS = [
    ("main", "corpus-v3-fineweb", "480M"),
    ("main", "corpus-v3-python", "200M"),
    ("main", "corpus-v3-wikipedia", "120M"),
    ("main", "corpus-v3-stories", "120M"),
    ("main", "corpus-v3-drills", "180M"),
    ("main", "corpus-v3-instructions", "180M"),
]

CORPUS_DATASETS = {
    "fineweb": ("main", "karthikeyanv2k/corpus-v3-fineweb-data"),
    "python": ("main", "karthikeyanv2k/corpus-v3-python-data"),
    "wikipedia": ("main", "karthikeyanv2k/corpus-v3-wikipedia-data"),
    "stories": ("main", "karthikeyanv2k/corpus-v3-stories-data"),
    "drills": ("main", "karthikeyanv2k/corpus-v3-drills-data"),
    "instructions": ("main", "karthikeyanv2k/corpus-v3-instructions-data"),
}

ARMS = [
    ("main", "dk-pretrain-s13", "ARM 1 base LM"),
    ("main", "dk-pretrain-s7331", "ARM 2 seed control"),
    ("main", "dk-pretrain-seat", "ARM 4 precision"),
    ("main", "dk-sft", "ARM 3 SFT (the unlock)"),
]

ARM1_CKPT = "karthikeyanv2k/dk-pretrain-s13-ckpt"


def kernel_status(alias: str, owner: str, slug: str) -> str:
    rc, out = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
    if rc != 0:
        return "not pushed"
    m = re.search(r'has status "KernelWorkerStatus\.(\w+)"', out)
    return m.group(1) if m else "unknown"


def datasets_of(alias: str) -> set[str]:
    rc, out = kag(alias, ["datasets", "list", "-m", "-v", "--page-size", "100"])
    if rc != 0:
        return set()
    refs = set()
    for line in out.splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        first = s.split(",")[0].strip()
        if "/" in first and first.lower() not in ("ref", "id"):
            refs.add(first)
    return refs


def quota_of(alias: str) -> str:
    rc, out = kag(alias, ["quota"])
    if rc != 0:
        return "?"
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            return s
    return "?"


def main() -> None:
    print()
    print("=" * 76)
    print(f" DELTAKEEP OMEGA - STATUS   {time.strftime('%Y-%m-%d %H:%M')}")
    print("=" * 76)

    # ---- 1. corpus kernels --------------------------------------------
    print()
    print("  1. CORPUS BUILD KERNELS (free CPU)")
    print("     " + "-" * 60)
    for alias, slug, target in CORPUS:
        owner = ACCOUNT_OWNER[alias]
        st = kernel_status(alias, owner, slug)
        print(f"     {slug:26s} {owner:24s} {target:>6s}  {st}")

    # ---- 2. corpus datasets -------------------------------------------
    print()
    print("  2. CORPUS DATASETS (what the arms attach)")
    print("     " + "-" * 60)
    n_have = 0
    for name, (alias, slug) in CORPUS_DATASETS.items():
        ok = slug in datasets_of(alias)
        n_have += ok
        print(f"     {slug:46s} {'EXISTS' if ok else '-'}")
    print(f"     {n_have}/6 present")

    # ---- 3. training arms ---------------------------------------------
    print()
    print("  3. TRAINING ARMS (GPU)")
    print("     " + "-" * 60)
    for alias, slug, label in ARMS:
        owner = ACCOUNT_OWNER[alias]
        st = kernel_status(alias, owner, slug)
        print(f"     {slug:22s} {owner:22s} {label:24s} {st}")

    # ---- 4. GPU quota --------------------------------------------------
    print()
    print("  4. GPU QUOTA")
    print("     " + "-" * 60)
    total_free = 0.0
    for alias in ("main", "acc1", "acc3", "acc4"):
        q = quota_of(alias)
        m = re.search(r"GPU\s+([\d.]+)h\s+([\d.]+)h", q)
        if m:
            total_free += float(m.group(2))
        print(f"     {alias:6s} {ACCOUNT_OWNER[alias]:24s} {q}")
    print(f"     TOTAL FREE: {total_free:.0f} h")

    # ---- 5. watcher ----------------------------------------------------
    print()
    print("  5. WATCHER")
    print("     " + "-" * 60)
    logp = ROOT / "runs" / "watcher.log"
    if logp.exists():
        lines = logp.read_text(encoding="utf-8").splitlines()
        for ln in lines[-4:]:
            print(f"     {ln}")
    else:
        print("     no watcher log")

    # ---- 6. next action ------------------------------------------------
    print()
    print("  6. NEXT ACTION")
    print("     " + "-" * 60)
    if n_have < 6:
        print(f"     Waiting for the corpus datasets ({n_have}/6).")
        print("     The watcher fires ARMS 1, 2, 4 as soon as all 6 exist,")
        print("     and ARM 3 once ARM 1's checkpoint dataset appears.")
    else:
        main_ds = datasets_of("main")
        if ARM1_CKPT in main_ds:
            print("     Corpus is in and ARM 1 finished -> ARM 3 should fire.")
        else:
            print("     Corpus is in -> the pretrain arms should be running.")
    print()


if __name__ == "__main__":
    main()


