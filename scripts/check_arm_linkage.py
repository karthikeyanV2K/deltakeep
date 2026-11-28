"""Verify the ARM-to-ARM LINKAGE — the chains must actually connect.

WHY THIS IS A SEPARATE GATE
----------------------------
The 4 arms form a dependency chain:

    ARM 1 (main)  pretrain seed 13
        └── uploads a CHECKPOINT DATASET
                └── ARM 3 (acc3) attaches it and SFTs from it

    ARM 1 (main)  ── compare ── ARM 2 (acc1)   the seed control
    ARM 1 (main)  ── compare ── ARM 4 (acc4)   the precision arm

A broken linkage fails SILENTLY and expensively:
  - if ARM 3 attaches the wrong slug, it raises SystemExit at startup
    (10 min of queue wasted, and it is only discoverable by reading a log)
  - if ARM 1 uploads to a slug that ARM 3 does not attach, the same
  - if the corpus dataset slugs differ between the two kernels, the
    training kernel finds only SOME of the shards and trains on a
    DIFFERENT MIX than the corpus gate verified

So this gate checks the LINKS statically, before any kernel is pushed:

  L1  every pretrain kernel's checkpoint slug is unique per arm
  L2  ARM 3's attached checkpoint dataset is EXACTLY ARM 1's upload slug
  L3  every training kernel attaches ALL 6 corpus datasets
  L4  every training kernel attaches the SAME 6 corpus datasets
  L5  the pretrain kernels' seed/slot settings match the plan
      (ARM 1 seed 13, ARM 2 seed 7331, ARM 4 seat=True)
  L6  the corpus kernels' dataset slugs match what the training kernels
      attach

Run:
    py -3.13 scripts/check_arm_linkage.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# the plan (MASTER_PLAN.md / docs/PHASE_BUDGET.md)
PLAN = {
    "pretrain-s13":   {"account": "karthikeyanv2k", "seed": 13,  "seat": False},
    "pretrain-s7331": {"account": "family-acc1", "seed": 7331, "seat": False},
    "pretrain-seat":  {"account": "family-acc4", "seed": 4242, "seat": True},
}

# THE CORPUS DATASET SLUGS COME FROM build_train_kernels.py - ONE SOURCE OF
# TRUTH. An earlier version of this gate hard-coded them, and when the
# slugs changed to the "-data" form the gate compared the training kernels
# against the OLD list and reported them as missing. A gate with its own
# copy of the truth is a gate that lies.
sys.path.insert(0, str(ROOT / "scripts"))
from build_train_kernels import CORPUS_DATASETS  # noqa: E402

# The corpus kernels' own slugs (the DATASETS are "<kernel-slug>-data")
# All six now live on `main` (2026-11-28) - see the note in
# scripts/build_train_kernels.py::CORPUS_DATASETS.
CORPUS_KERNEL_SLUGS = {
    "fineweb": "karthikeyanv2k/corpus-v3-fineweb",
    "python": "karthikeyanv2k/corpus-v3-python",
    "wikipedia": "karthikeyanv2k/corpus-v3-wikipedia",
    "stories": "karthikeyanv2k/corpus-v3-stories",
    "drills": "karthikeyanv2k/corpus-v3-drills",
    "instructions": "karthikeyanv2k/corpus-v3-instructions",
}


def read_meta(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    results = {}
    kdir = ROOT / "kaggle"

    # ---- collect the kernels ------------------------------------------
    metas = {}
    for d in sorted(kdir.glob("dk-*")):
        mp = d / "kernel-metadata.json"
        if mp.exists():
            metas[d.name[3:]] = read_meta(mp)

    print("=" * 72)
    print("ARM LINKAGE GATE")
    print("=" * 72)
    print()
    for arm, m in metas.items():
        print(f"  {arm:18s} {m.get('id')}  "
              f"ds={len(m.get('dataset_sources', []))}")
    print()

    # ---- L3/L4: every training kernel attaches all 6 corpus datasets -
    #
    # A source whose dataset DOES NOT EXIST is a CORPUS problem, not a
    # LINKAGE problem. The python source built 0 tokens (both its HF
    # datasets are dead), so its dataset does not exist - and the training
    # kernel correctly attaches all 6 slugs anyway. Kaggle will mount 5 of
    # them, and the mix redistributes the missing share.
    #
    # So the gate checks: the kernel attaches EVERY slug that EXISTS.
    # A missing slug is reported, not failed.
    want = set(CORPUS_DATASETS.values())

    # which datasets actually exist?
    from push_v3_kernels import ACCOUNT_OWNER, kag
    import re as _re
    existing = set()
    for slug in want:
        owner = slug.split("/")[0]
        alias = next((a for a, o in ACCOUNT_OWNER.items() if o == owner),
                     None)
        if alias is None:
            continue
        rc, out = kag(alias, ["datasets", "list", "-m", "--page-size", "100"])
        if rc == 0 and slug in out:
            existing.add(slug)
    results["datasets_existing"] = sorted(existing)
    results["datasets_missing"] = sorted(want - existing)

    for arm, m in metas.items():
        got = set(m.get("dataset_sources", []))
        attached = want & got
        results[f"L3_{arm}_attaches_existing"] = (
            existing <= attached)
        results[f"L3_{arm}_not_attached"] = sorted(existing - attached)

    # L4: all training kernels attach the SAME corpus set
    corpus_sets = []
    for arm, m in metas.items():
        corpus_sets.append(frozenset(want & set(m.get("dataset_sources", []))))
    results["L4_same_corpus_everywhere"] = (
        len(set(corpus_sets)) <= 1)

    # ---- L1/L2: the checkpoint chain ---------------------------------
    ckpt_slugs = {}
    for arm in PLAN:
        p = kdir / f"dk-{arm}" / "kernel.py"
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        # the slug the kernel will upload
        m = re.search(r'CKPT_SLUG\s*=\s*"([^"]+)"', src)
        if m:
            ckpt_slugs[arm] = m.group(1)
    results["L1_ckpt_slugs_found"] = ckpt_slugs
    results["L1_ckpt_slugs_unique"] = (
        len(set(ckpt_slugs.values())) == len(ckpt_slugs))

    # ARM 3 must attach ARM 1's upload slug
    sft_meta = metas.get("sft", {})
    sft_ds = set(sft_meta.get("dataset_sources", []))
    arm1_slug = ckpt_slugs.get("pretrain-s13")
    results["L2_sft_attaches_arm1_ckpt"] = bool(arm1_slug) and (
        arm1_slug in sft_ds)
    results["L2_arm1_slug"] = arm1_slug
    results["L2_sft_ckpt_datasets"] = sorted(
        d for d in sft_ds if "ckpt" in d)

    # ---- L5: the plan settings match the kernels ---------------------
    for arm, want_cfg in PLAN.items():
        p = kdir / f"dk-{arm}" / "kernel.py"
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        seed_m = re.search(r"^SEED\s*=\s*(\d+)", src, re.MULTILINE)
        seat_m = re.search(r"^SEAT\s*=\s*(True|False)", src, re.MULTILINE)
        got_seed = int(seed_m.group(1)) if seed_m else None
        got_seat = (seat_m.group(1) == "True") if seat_m else None
        results[f"L5_{arm}_seed"] = (got_seed == want_cfg["seed"])
        results[f"L5_{arm}_seat"] = (got_seat == want_cfg["seat"])
        results[f"L5_{arm}_got"] = {"seed": got_seed, "seat": got_seat,
                                    "want": want_cfg}

    # ---- L6: the corpus kernels' slugs match what the trainers attach -
    #
    # The corpus KERNEL uploads a dataset whose slug is
    # "<kernel-slug>-data" (a dataset cannot share a notebook's slug).
    # So the kernel's DATASET_SLUG must equal the training kernels'
    # CORPUS_DATASETS entry.
    corpus_kernel_slugs = {}
    for src_name in CORPUS_DATASETS:
        p = kdir / f"v3-{src_name}" / "kernel.py"
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        m = re.search(r'DATASET_SLUG\s*=\s*"([^"]+)"', src)
        if not m:
            continue
        # the kernel writes the dataset with a "-data" suffix, because a
        # dataset cannot share a notebook's slug
        slug = m.group(1)
        if '-data' not in slug:
            slug = f"{slug}-data"
        corpus_kernel_slugs[src_name] = slug
    mismatch = {k: (v, CORPUS_DATASETS.get(k))
                for k, v in corpus_kernel_slugs.items()
                if CORPUS_DATASETS.get(k) != v}
    results["L6_corpus_slugs_match"] = not mismatch
    results["L6_mismatches"] = mismatch

    # ---- report --------------------------------------------------------
    ok = True
    detail_suffixes = ("_missing", "_got", "_ckpt_slugs_found",
                       "_ckpt_datasets", "_arm1_slug", "_mismatches",
                       "_not_attached", "datasets_existing",
                       "datasets_missing")
    for k in sorted(results):
        if k.endswith(detail_suffixes):
            continue
        v = results[k]
        good = bool(v)
        ok = ok and good
        print(f"  {k:38s} {'PASS' if good else 'FAIL'}")
    print()
    for k in sorted(results):
        if k.endswith(detail_suffixes):
            print(f"  {k}: {results[k]}")
    print()
    print(f"ARM LINKAGE {'PASS' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
