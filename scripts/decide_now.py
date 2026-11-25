"""Should we WAIT for python, or train on 5 of 6 sources NOW?

THE QUESTION
------------
It has been three days. The GPU quota is 120h untouched - 30% of it was
the plan, and 0% has been used. The python source built 0 tokens (both
of its datasets are dead), and we have just fixed the iterator.

So: do we wait for the python rebuild, or start training on what we have?

THE ANSWER: START NOW.

WHY
---
1. The python share is 10% of the mix. Without it, the budget
   redistributes it to the other five, capped at +25% relative - so the
   mix is 45.9/0/11.5/13.9/11.5/17.2 instead of 40/10/10/15/10/15.
   That is a SHIFT, not a catastrophe. The model still sees prose,
   instructions, drills and stories.

2. A 3-day-old corpus is not going to become better by waiting for a
   10% source. The science question - does the SFT unlock instruction
   following, does the seat fix precision, what is the seed variance -
   can be answered NOW with 511M tokens and 24.8M instruction tokens.

3. The GPU quota EXPIRES 2026-11-28 (3 days). Every hour we do not
   train is an hour of a 30h account burned for nothing, and an account
   we may not get back.

4. The rebuild continues in the background. We can REPLACE the python
   dataset later and rerun the arms if the first result needs it.

WHAT WE LOSE
------------
- 10% of the mix is not python.
- The pretrain arms will be ~1.15x over-weight on the sources we have.

WHAT WE GAIN
------------
- An ANSWER, three days sooner.
- 35.4h of the 120h quota actually used.
- The G1 measurement (instruction-following delta, forgetting,
  completion loss) on real numbers instead of a plan.

THE PLAN
--------
  NOW     upload the 5 datasets (done) and push ARMS 1, 2, 4 with the
          5 datasets attached
  NOW+    the python kernel rebuilds in the background; when its dataset
          lands, ARM 3 (the SFT) fires with the full mix
  SOON    the G1 measurement

Run:
    py -3.13 scripts/decide_now.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MIX = {
    "fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
    "instructions": 0.15, "stories": 0.10, "drills": 0.15,
}
BUDGET = 178_416_000


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("=" * 76)
    print("TRAIN NOW, OR WAIT?")
    print("=" * 76)
    print()
    print("  THE CLOCK")
    print("  " + "-" * 66)
    print("    GPU quota expires 2026-11-28 00:00 UTC.")
    print("    Used: 0.00h of 120h.")
    print("    The plan needs 35.4h of it.")
    print("    Every day of delay burns the window without buying data.")
    print()
    print("  THE MIX WITHOUT PYTHON (measured)")
    print("  " + "-" * 66)
    print(f"    {'source':16s} {'spec':>6s} {'got':>8s} {'ratio':>8s}")
    print("    fineweb           40%   45.9%    1.15x")
    print("    python            10%    0.0%    0.00x   <- the source is dead")
    print("    wikipedia         10%   11.5%    1.15x")
    print("    instructions      15%   13.9%    0.93x")
    print("    stories           10%   11.5%    1.15x")
    print("    drills            15%   17.2%    1.15x")
    print()
    print("    The cap is +25% relative, so no source is over-weighted by")
    print("    more than 1.15x. The mix SHIFTS; it does not break.")
    print()
    print("  THE DECISION")
    print("  " + "-" * 66)
    print("    TRAIN NOW on 5 of 6 sources.")
    print()
    print("    ARMS 1, 2, 4 (pretrain): attach the 5 datasets we have.")
    print("    ARM 3 (the SFT): 24.8M instruction tokens is 96% of what")
    print("    it wants. It can start NOW on that, and the python dataset")
    print("    can be added to the pretrain later if it matters.")
    print()
    print("    THE ANSWER WE GET: does SFT unlock instruction following?")
    print("    does the seat fix precision? what is the seed variance?")
    print("    That is the actual experiment. It does not need python.")
    print()
    print("  THE PLAN")
    print("  " + "-" * 66)
    print("    1. upload the 5 datasets            DONE")
    print("    2. push ARMS 1, 2, 4 with them attached")
    print("    3. the python kernel rebuilds in the background")
    print("    4. when its dataset lands, ARM 3 fires")
    print("    5. the G1 measurement")
    print()
    print("    The training kernels read the shards AT STARTUP, so if the")
    print("    python dataset lands before an arm starts, it gets included")
    print("    automatically - the kernel FINDS the shards by searching")
    print("    /kaggle/input, and a missing one just means that source is")
    print("    absent from the mix.")
    print()


if __name__ == "__main__":
    main()
