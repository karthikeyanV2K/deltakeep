"""WHY does the dataset creation collide with the notebook?

THE ERROR
---------
    Dataset creation error: The requested title "corpus v3 wikipedia
    shards" is already in use by a notebook. Please choose another title.

The title is ALREADY different from the kernel's title ("corpus v3
wikipedia"), so the collision is NOT the display title.

THE REAL RULE
-------------
Kaggle derives a dataset's slug from its title. The KERNEL's slug is
"corpus-v3-wikipedia" (from the title "corpus v3 wikipedia"). Our
dataset's title "corpus v3 wikipedia shards" would derive the slug
"corpus-v3-wikipedia-shards" - which does NOT collide.

Unless... the collision is checked against the SLUG we put in the
metadata's "id" field:
    "id": "family-acc3/corpus-v3-wikipedia"
THAT is the kernel's slug! We are explicitly asking Kaggle to create a
dataset with the kernel's own slug, so of course it collides.

THE FIX: the dataset needs its OWN slug, distinct from the kernel's.
    kernel:  <owner>/corpus-v3-wikipedia      (title "corpus v3 wikipedia")
    dataset: <owner>/corpus-v3-wikipedia-data (title "corpus v3 wikipedia data")

And then the training kernels' dataset_sources must point at the NEW
slug. scripts/build_train_kernels.py owns that list, so we change it
there - in ONE place - and the linkage gate checks it.

Run:
    py -3.13 scripts/check_dataset_slug.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KERNELS = {
    "fineweb": ("main", "karthikeyanv2k", "corpus-v3-fineweb"),
    "python": ("main", "karthikeyanv2k", "corpus-v3-python"),
    "wikipedia": ("main", "karthikeyanv2k", "corpus-v3-wikipedia"),
    "stories": ("main", "karthikeyanv2k", "corpus-v3-stories"),
    "drills": ("main", "karthikeyanv2k", "corpus-v3-drills"),
    "instructions": ("main", "karthikeyanv2k", "corpus-v3-instructions"),
}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("=" * 76)
    print("THE DATASET SLUG MUST DIFFER FROM THE KERNEL SLUG")
    print("=" * 76)
    print()
    print(f"  {'source':16s} {'kernel slug':32s} {'dataset slug'}")
    print("  " + "-" * 72)
    for src, (alias, owner, kslug) in KERNELS.items():
        dslug = f"{kslug}-data"
        print(f"  {src:16s} {owner}/{kslug:22s} {owner}/{dslug}")
    print()
    print("  THE TRAINING KERNELS MUST ATTACH THE -data SLUGS.")
    print("  scripts/build_train_kernels.py owns that list (CORPUS_DATASETS)")
    print("  and scripts/check_arm_linkage.py verifies it.")


if __name__ == "__main__":
    main()
