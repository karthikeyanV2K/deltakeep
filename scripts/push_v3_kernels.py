"""Push ALL 6 corpus v3 build kernels to the 4 Kaggle accounts.

THE ALLOCATION
--------------
Each account owns its own source so the builds run in parallel across 4
independent quota buckets and 4 independent network paths. If one account's
network dies, the other three still deliver.

  main (karthikeyanv2k) -> fineweb       (the prose backbone)
  acc1 (family-acc1)  -> python        (real code)
  acc3 (family-acc3) -> wikipedia (factual grounding)
  acc4 (family-acc4) -> stories     (the small-net property)
  main (karthikeyanv2k) -> drills        (the arithmetic levers)
  main (karthikeyanv2k) -> instructions  (the life-stage substrate)

WHY CPU: the corpus build is I/O + tokenization bound. Kaggle CPU is FREE
and does not touch the 120h GPU quota. The GPU budget is reserved for the
SFT run, which is where the hours actually matter.

Run:
    py -3.13 scripts/push_v3_kernels.py
    py -3.13 scripts/push_v3_kernels.py --status
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# (alias, source, target_tokens)
# The targets are the PER-SOURCE token budgets from the mix spec, scaled to
# a 1.2B corpus. Each kernel builds ONLY its own source (the isolation is
# what makes the mix exact) and uploads it as a Kaggle dataset.
#
# ALL SIX NOW BUILD ON `main` (2026-11-28). The digit-atom gate bug killed
# every source's build, so all 6 had to be rebuilt; building them on the
# project's own account means the whole corpus phase needs no permission
# from any family account. Kaggle allows 5 concurrent CPU sessions per
# account, so 5 builds still run in parallel.
PLAN = [
    ("main", "fineweb",      480_000_000),
    ("main", "python",       120_000_000),
    ("main", "wikipedia",    120_000_000),
    ("main", "stories",      120_000_000),
    ("main", "drills",       180_000_000),
    ("main", "instructions", 180_000_000),
]

# The python source on Kaggle can ONLY come from stacksmol (a HF dataset).
# The local sys.path crawl gives ~6k stdlib docs = 3.9M tokens = 0.3% of the
# mix, which is what the measured build delivered against a 10% target.
# So the python kernel gets a bigger target to compensate for the fact that
# stacksmol's yield per token is lower than prose.
PYTHON_TARGET = 200_000_000

ACCOUNT_OWNER = {
    "main": "karthikeyanv2k",
    "acc1": "family-acc1",
    "acc2": "karthikeyanv2k",
    "acc3": "family-acc3",
    "acc4": "family-acc4",
}


def kag(alias: str, args: list[str], permission: bool = False,
        cwd: str | None = None) -> tuple[int, str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "kag.py"), alias, *args]
    if permission:
        cmd.append("--i-have-permission")
    # THE WORKING DIRECTORY IS A PARAMETER, NOT A CONSTANT.
    #
    # `kaggle datasets metadata <slug>` DOWNLOADS `dataset-metadata.json`
    # into the CURRENT DIRECTORY and prints no metadata. With a fixed
    # cwd=ROOT, that file landed in the repository root, and every caller
    # that chdir'd to a temp directory to read it found NOTHING - so
    # `pipeline_runner.dataset_is_private` ALWAYS returned None, the
    # privacy check NEVER FIRED, and the runner printed "public" for
    # datasets that were private. (Defect 13.)
    #
    # A caller that wants a file downloaded somewhere else must be able to
    # say so.
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       cwd=str(cwd) if cwd else str(ROOT))
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true",
                    help="check kernel status instead of pushing")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="acknowledge that the family account owners have "
                         "agreed to use their quota for this project")
    a = ap.parse_args()

    if a.status:
        for alias, source, _t in PLAN:
            owner = ACCOUNT_OWNER[alias]
            slug = f"corpus-v3-{source}"
            rc, out = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
            state = "unknown"
            for line in out.splitlines():
                if "status" in line.lower() or "complete" in line.lower():
                    state = line.strip()[:100]
                    break
            print(f"  {alias:5s} {owner}/{slug:28s} rc={rc}  {state}")
        return

    print("PUSHING 6 corpus v3 build kernels (CPU, free)\n")
    for alias, source, target in PLAN:
        owner = ACCOUNT_OWNER[alias]
        if source == "python":
            target = PYTHON_TARGET
        out_dir = ROOT / "kaggle" / f"v3-{source}"
        # regenerate the kernel with the right account + target
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_v3_kaggle.py"),
             "--source", source, "--account", owner,
             "--target", str(target), "--out", str(out_dir)],
            capture_output=True, text=True, cwd=str(ROOT))
        if r.returncode != 0:
            print(f"  {source}: GENERATE FAILED\n{r.stderr[:300]}")
            continue

        rc, out = kag(alias, ["kernels", "push", "-p", str(out_dir)],
                      permission=a.i_have_permission)
        ok = "successfully pushed" in out.lower() or "version" in out.lower()
        print(f"  {alias:5s} {owner}/{out_dir.name:20s} "
              f"{'PUSHED' if ok else 'FAILED'}  target {target/1e6:.0f}M tok")
        if not ok:
            print(f"      {out.strip()[:300]}")


if __name__ == "__main__":
    main()
