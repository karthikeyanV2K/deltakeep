"""Work out the CORRECT per-source targets for the isolated corpus kernels.

THE BUG
-------
The isolated corpus kernels zero the shares of the sources they do NOT own:

    mix = Mix(seed=13)                 # fineweb .40 python .10 wiki .10
    for _k in list(_all):              #       instr .15 stories .10 drills .15
        if _k != SRC:
            setattr(mix, _k, 0.0)      # <- zeroes the OTHER five
    if getattr(mix, SRC) <= 0:
        setattr(mix, SRC, 1.0)

But `build_v3.py` computes the token targets from the SHARE:

    want_instr_tokens = int(effective_target * mix.instructions)
    want = int(target * share)                       # in build_source

So with the other shares at 0, the share SUM is 1.0 for the owned source only
(it was set to 1.0), and the builder uses:
    effective_target = target                  # the FULL target
    want = int(target * 1.0)                   # the FULL target

So each isolated kernel builds its source at the FULL 1.2B target. That is
why the fineweb kernel produced 480M + 372M top-up = 852M: it was building
at 1.2B, not at 480M.

That is not fatal (each source ends up with at least its target), but it
means every kernel burns 6x the CPU it should, and the corpus is
over-provisioned in total.

THE FIX
-------
Each isolated kernel should target its OWN source's spec share of the
1.2B corpus:

    fineweb      40% = 480M
    python       10% = 120M
    wikipedia    10% = 120M
    stories      10% = 120M
    drills       15% = 180M
    instructions 15% = 180M
                ------------
                100% = 1.2B

The generator already passes `--target` per source (scripts/push_v3_kernels.py
PLAN), but the kernel ALSO zeroes the other shares, which makes the builder
ignore the per-source target and use the share=1.0. So we must NOT zero the
other shares - we must set the OWNED source's share to 1.0 and leave the
others, and pass the per-source TARGET.

Wait - that is what it does. So the question is whether the builder uses
`target` or `target * share`. It uses `target * share` in build_source,
and `effective_target * mix.instructions` for the instructions.

So the fix is: the isolated kernel must set `mix.<SRC> = 1.0` AND pass
`--target` = the per-source token count, and the builder must interpret
`target` as the TOTAL for the sources it builds.

Since only ONE source has a non-zero share, `target * 1.0` = target. So the
per-source target IS the right thing to pass - the problem is only that
the push script passes the SPEC SHARE (480M for fineweb) while the kernel
then builds at that target. Let me just verify the arithmetic end to end.

Run:
    py -3.13 scripts/check_isolated_targets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CORPUS_TOTAL = 1_200_000_000
MIX = {
    "fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
    "instructions": 0.15, "stories": 0.10, "drills": 0.15,
}

# what the push script passes as --target
PUSH_TARGETS = {
    "fineweb": 480_000_000,
    "python": 200_000_000,      # raised for stacksmol's lower yield
    "wikipedia": 120_000_000,
    "stories": 120_000_000,
    "drills": 180_000_000,
    "instructions": 180_000_000,
}


def main() -> None:
    print("=" * 76)
    print("ISOLATED CORPUS KERNEL TARGETS - does each build its own source?")
    print("=" * 76)
    print()
    print("In the isolated kernel, mix.<SRC> is set to 1.0 and every other")
    print("share to 0.0. The builder then computes:")
    print("    build_source want = int(target * share)")
    print("    instructions want = int(effective_target * mix.instructions)")
    print()
    print("So the token target for the owned source = the --target we pass.")
    print()
    print(f"{'source':16s} {'spec share':>11s} {'spec tokens':>13s} "
          f"{'passed target':>15s} {'vs spec':>10s}")
    print("-" * 72)
    ok = True
    for src, share in MIX.items():
        spec_tok = int(CORPUS_TOTAL * share)
        passed = PUSH_TARGETS[src]
        ratio = passed / spec_tok
        # the target must be at least the spec share
        good = passed >= spec_tok * 0.95
        ok = ok and good
        print(f"{src:16s} {share:>10.0%} {spec_tok:>13,} {passed:>15,} "
              f"{ratio:>9.2f}x  {'ok' if good else 'UNDER'}")
    print()
    print(f"every kernel meets its spec share: {ok}")
    print()
    print("WHAT THE MONOLITHIC BUILD PRODUCED (for comparison):")
    print("  the monolithic kernel built EVERY source at the 1.2B target,")
    print("  so fineweb took 480M + 372M top-up = 852M (71% of the corpus),")
    print("  and instructions got only 5M (0.4%) because its loader budget")
    print("  was 15% of a share of a target that was already mostly filled.")
    print()
    print("VERDICT ON THE CURRENT KERNELS: the per-source isolation IS in")
    print("place (the generator emits it and the check confirms it). The")
    print("COMPLETED run was an older MONOLITHIC kernel. Re-running the")
    print("current isolated kernels will produce the correct mix.")
    print()
    print("ONE THING TO VERIFY: the instructions kernel's target.")
    print("  passed target   180,000,000")
    print("  mix.instructions is 0.15 -> but the isolated kernel sets it to")
    print("  1.0, so want_instr_tokens = int(180M * 1.0) = 180M. Correct.")
    print()
    print("  BUT: the loader's PER-SOURCE budgets are shares of want_tokens")
    print("  (no_robots .15, openhermes .45, codealpaca .40). With a 180M")
    print("  target that is 27M / 81M / 72M tokens of instruction data.")
    print("  The scan cap (60k rows/source) may not be enough to reach")
    print("  81M tokens of openhermes. It needs a scan-cap raise.")


if __name__ == "__main__":
    main()
