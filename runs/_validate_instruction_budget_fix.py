"""PROVE the instructions collection fix, with FAKE sources - no network.

THE BUG
-------
`iter_dataset` gave each source an INDEPENDENT budget of
`share * want_tokens`, and a source that ran out of data simply moved on.
The unspent budget was LOST. The yield was therefore NOT MONOTONIC in the
target, which is absurd:

    want_tokens = 180,000,000  ->  yielded 12,420,034
    want_tokens =  11,500,000  ->  yielded  7,255,471   <-- SMALLER

MEASURED on the real Kaggle build: no_robots 1,008 pairs (~0.3M tok, budget
1.725M - DATA EXHAUSTED), openhermes 9,271 pairs (~5.2M tok, budget 5.175M -
BUDGET REACHED although it had a million rows), codealpaca 15,434 pairs
(~1.8M tok, budget 4.600M - DATA EXHAUSTED).

THE FIX
-------
After the nominal pass, the unspent budget is REDISTRIBUTED to the sources
that still have data, weighted by the same shares, in successive rounds.
A redistributed pass re-opens the source and RESUMES after the rows the
previous pass consumed, so no pair is emitted twice.

WHAT THIS TEST DOES
-------------------
It replaces `datasets.load_dataset` with a fake that serves a KNOWN number
of rows per source, and a fake tokenizer that counts characters. Then it
checks the properties that matter:

  T1  the OLD behaviour is reproduced by the OLD code (the yield really did
      shrink when the target shrank) - so the test is not vacuous
  T2  the NEW code reaches the target when the sources CAN supply it
  T3  the yield is MONOTONIC in the target (a bigger target never yields
      less)
  T4  NO PAIR IS EMITTED TWICE across the redistribution passes
  T5  the code-share preference is respected: a source that CAN fill its
      share gets it, and the leftover goes elsewhere
  T6  when the sources CANNOT supply the target, the loader stops at what
      is available and does not spin
  T7  a zero token budget still yields NOTHING (the OOM fix is intact)
  T8  the bounded fallback still runs when there is no budget at all

    python runs/_validate_instruction_budget_fix.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))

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


# --------------------------------------------------------------- the fakes
# Each fake source has a KNOWN number of rows and a KNOWN per-pair token
# count. The row content is identical for every source, so a pair's text
# identifies exactly which source and which row it came from.
#
# THE SIZING MATTERS. It has to reproduce the real situation:
#
#   no_robots   2,000 pairs x 300 tok =   600,000  (EXHAUSTED - it holds
#                                                    less than its 15% share
#                                                    of an 11.5M target)
#   openhermes 20,000 pairs x 560 tok = 11,200,000 (NOT exhausted - the
#                                                    independent-budget scheme
#                                                    truncates it at its 45%
#                                                    share, which is the bug)
#   codealpaca 20,000 pairs x 115 tok =  2,300,000 (EXHAUSTED - it holds
#                                                    less than its 40% share)
#                                          -----------
#   available                       14,100,000
#
# So the old algorithm yields 8,075,000 at an 11.5M target but 14,100,000 at
# a 180M target - LESS when the target is SMALLER. That is the bug.
FAKE_ROWS = {"no_robots": 2_000, "openhermes": 20_000, "codealpaca": 20_000}
TOKENS_PER_PAIR = {"no_robots": 300, "openhermes": 560, "codealpaca": 115}


class FakeTok:
    def encode(self, text):
        n = max(1, len(text) // 100)
        return types.SimpleNamespace(ids=list(range(n)))


def fake_load_dataset(name, cfg, split=None, streaming=None):
    tag = {"HuggingFaceH4/no_robots": "no_robots",
           "teknium/OpenHermes-2.5": "openhermes",
           "sahil2801/CodeAlpaca-20k": "codealpaca"}[name]
    n = FAKE_ROWS[tag]

    def gen():
        for i in range(n):
            if tag == "openhermes":
                yield {"category": "coding",
                       "conversations": [{"value": f"{tag}#{i} prompt"},
                                         {"value": f"{tag}#{i} completion"}]}
            elif tag == "no_robots":
                yield {"messages": [{"content": f"{tag}#{i} prompt"},
                                    {"content": f"{tag}#{i} completion"}]}
            else:
                yield {"instruction": f"{tag}#{i} prompt",
                       "output": f"{tag}#{i} completion"}
    return gen()


fake_datasets = types.ModuleType("datasets")
fake_datasets.load_dataset = fake_load_dataset
sys.modules["datasets"] = fake_datasets

import instructions as I                                   # noqa: E402

# the fake tokenizer must produce the SAME token count the fake sources
# assume, so the budgets mean what the test says they mean
_real_format = I.format_pair


class CountingTok:
    def encode(self, text):
        tag = text.split("#", 1)[0].split(" ", 1)[-1] if "#" in text else ""
        for t, k in TOKENS_PER_PAIR.items():
            if f"{t}#" in text:
                n = k
                break
        else:
            n = max(1, len(text) // 100)
        return types.SimpleNamespace(ids=list(range(n)))


def collect(want_tokens, shares=None):
    """Run the REAL iter_dataset with the fakes, and report."""
    pairs = []
    tags = []
    for p, c, tag in I.iter_dataset(want_tokens=want_tokens,
                                    tok=CountingTok(),
                                    source_shares=shares,
                                    min_code_frac=0.0):
        pairs.append((p, c))
        tags.append(tag)
    return pairs, tags


def tokens_of(tag: str) -> int:
    """The token cost of one pair FROM THIS SOURCE.

    The loader counts `len(tok.encode(format_pair(p, c)).ids) + 1` - the
    `+1` is the EOS. The fake tokenizer returns TOKENS_PER_PAIR ids, so a
    pair costs TOKENS_PER_PAIR + 1. (Getting this wrong in the TEST made
    the first run of this file report two false failures; the fix was in
    the test, not in the loader.)
    """
    return TOKENS_PER_PAIR[tag] + 1


print("=" * 72)
print("T1  the OLD behaviour really did shrink the yield")
print("=" * 72)
# Reproduce the old algorithm inline (independent budgets, no
# redistribution) and show that its yield is NOT monotonic.
def old_collect(want_tokens, shares):
    got = 0
    per = []
    for tag in ("no_robots", "openhermes", "codealpaca"):
        budget = int(want_tokens * shares[tag])
        src = 0
        for i in range(FAKE_ROWS[tag]):
            if src >= budget:
                break
            src += tokens_of(tag)
        per.append((tag, src))
        got += src
    return got


shares = dict(I.SOURCE_SHARES)
old_big = old_collect(180_000_000, shares)
old_small = old_collect(11_500_000, shares)
print(f"  old algorithm: target 180M -> {old_big:,} tok; "
      f"target 11.5M -> {old_small:,} tok")
ok(old_big > old_small,
   "the OLD algorithm yields LESS when the target is SMALLER "
   "(that is the bug, reproduced)")

print()
print("=" * 72)
print("T2/T3  the NEW code reaches the target, and is monotonic")
print("=" * 72)
p11, t11 = collect(11_500_000)
tok11 = sum(tokens_of(t) for t in t11)
ok(tok11 >= 11_500_000,
   f"target 11,500,000 is REACHED (got {tok11:,} tok, {len(t11):,} pairs)")
p18, t18 = collect(180_000_000)
tok18 = sum(tokens_of(t) for t in t18)
total_available = sum(FAKE_ROWS[t] * tokens_of(t) for t in FAKE_ROWS)
print(f"  target 180M -> {tok18:,} tok (all the fake sources hold "
      f"{total_available:,})")
ok(tok18 == total_available,
   "a target above what the sources hold yields EXACTLY what they hold",
   f"got {tok18:,}, available {total_available:,}")
ok(tok18 >= tok11,
   "the yield is MONOTONIC in the target (a bigger target never yields less)")

print()
print("=" * 72)
print("T4  no pair is emitted twice")
print("=" * 72)
for label, pairs in (("11.5M", p11), ("180M", p18)):
    keys = [f"{p}|{c}" for p, c in pairs]
    ok(len(keys) == len(set(keys)),
       f"target {label}: all {len(keys):,} pairs are DISTINCT")

print()
print("=" * 72)
print("T5  the share preference is respected before redistribution")
print("=" * 72)
# With a target the fake sources CAN all fill, the FIRST source's share
# should be honoured: no_robots gets its 15% before openhermes is touched.
p_small, t_small = collect(1_000_000)
first_nr = sum(1 for t in t_small if t == "no_robots")
first_oh = sum(1 for t in t_small if t == "openhermes")
print(f"  target 1M -> no_robots {first_nr} pairs, openhermes {first_oh} pairs")
ok(first_nr * tokens_of("no_robots") >= int(1_000_000 * shares["no_robots"]),
   "no_robots filled its 15% share (its budget was reachable)")
ok(first_oh * tokens_of("openhermes") <= int(1_000_000 * shares["openhermes"]) + tokens_of("openhermes"),
   "openhermes did NOT overrun its 45% share by more than one pair")

print()
print("=" * 72)
print("T6  an unreachable target stops at what is available")
print("=" * 72)
p_huge, t_huge = collect(10_000_000_000)
tok_huge = sum(tokens_of(t) for t in t_huge)
ok(tok_huge == total_available,
   f"an impossible target yields exactly the available {total_available:,} tok",
   f"got {tok_huge:,}")

print()
print("=" * 72)
print("T7  a zero token budget still yields NOTHING (the OOM fix)")
print("=" * 72)
p0, t0 = collect(0)
ok(len(p0) == 0, "want_tokens=0 yields no pairs at all")

print()
print("=" * 72)
print("T8  the bounded fallback still runs when there is no budget")
print("=" * 72)
fallback = list(I.iter_dataset(max_docs=25))
ok(len(fallback) == 25,
   "iter_dataset(max_docs=25) yields exactly 25 fallback pairs",
   f"got {len(fallback)}")

print()
print("=" * 72)
print("T9  the `cost` callable is used for the budget")
print("=" * 72)
# The builder passes the REAL fit_pair, so the budget is counted in
# WRITTEN tokens. MEASURED on the real build of 2026-11-28: the raw-token
# estimate was 7,255,471 and the shards held 6,403,366 - a 12%
# over-estimate that made the target unreachable by construction.
seen_costs = []


def fake_cost(txt):
    # a pair is "written" with half its raw tokens
    c = max(1, len(txt) // 200)
    seen_costs.append(c)
    return c


pairs_c, tags_c = [], []
for p, c, tag in I.iter_dataset(want_tokens=11_500_000, tok=CountingTok(),
                                min_code_frac=0.0, cost=fake_cost):
    pairs_c.append((p, c))
    tags_c.append(tag)
ok(len(seen_costs) == len(pairs_c),
   "the cost callable was called once per pair",
   f"calls {len(seen_costs)}, pairs {len(pairs_c)}")
raw = sum(tokens_of(t) for t in tags_c)
cheap = sum(seen_costs)
print(f"  raw-token accounting would give {raw:,}; "
      f"the cost callable gives {cheap:,}")
ok(cheap < raw,
   "the cost callable REDUCES the counted total (the over-estimate is gone)")
ok(cheap <= 11_500_000,
   f"the budget was respected with the cost callable ({cheap:,} <= 11,500,000)")

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the collection now fills the target, is monotonic, and never "
      "emits a pair twice")
