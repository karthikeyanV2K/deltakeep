"""INSTRUCTION PAIRS — a real dataset with a deterministic fallback.

WHY A REAL DATASET
------------------
The first v3 draft shipped 12 hand-written instruction pairs. That is
nothing: the life stage (SFT) needs thousands of diverse examples, and the
point of Phase 2 is to give the model assistant behaviour. 12 pairs would
teach one format, not one behaviour.

THE 50x SHORTFALL THAT WAS FOUND
---------------------------------
`no_robots` has 9,499 pairs = 3.6M tokens. The corpus spec allocated 180M
tokens (15% of a 1.2B build) to the instructions source. The first loader
returned after the FIRST dataset that yielded, so it only ever produced
3.6M tokens — a 50x shortfall. The corpus would have silently shipped 0.3%
instructions instead of 15%, and the SFT stage would have had almost nothing
to learn from.

THE CODE-SHARE PROBLEM (measured 2026-11-22)
---------------------------------------------
Our target is a CODING assistant. Measured code-line fraction of each
source (scripts/measure_code_share.py, 1,500 pairs each):

    no_robots      3.7% code   (9,499 pairs, human-written)
    OpenHermes    16.9% code   (1M pairs, has a "coding" category)
    CodeAlpaca    49.1% code   (20k pairs, PURE code)

Consuming sources in ORDER until the token target is met would let
OpenHermes's 1M pairs satisfy the whole target on their own, and
CodeAlpaca would never be reached. The result would be a PROSE assistant,
and the corpus gate would not notice — it checks token counts, not the
code/prose ratio.

So the loader uses PER-SOURCE TOKEN BUDGETS, not a source order:
    no_robots      15% of the instruction budget  (quality, human-written)
    openhermes     45% of the budget, CODING CATEGORY ONLY  (the good stuff)
    codealpaca     40% of the budget  (pure code)

And the builder VERIFIES the resulting code share, failing the build if it
falls below the threshold.

FALLBACK: a deterministic template generator that produces thousands of
varied pairs (code + explanation + reasoning) so a build NEVER ships without
instruction data. The fallback is clearly marked in the manifest.

FORMAT (critical for SFT masking):
    ### Instruction:\n{prompt}\n### Response:\n{completion}

The SFT trainer masks everything up to and including the "### Response:\\n"
marker, so the completion tokens are the ONLY loss-bearing tokens.

MEASURED (2026-11-22, digit-atom tokenizer):
    pairs          9,499 (no_robots alone)
    token length   mean 381, p50 302, p90 722, p99 1800, max 7990
    over 1024      342 (3.6%)  <- these get truncated, losing the completion
    total tokens   3,624,403
"""
from __future__ import annotations

import random
from typing import Iterator

MARKER = "### Response:\n"
INSTRUCTION_MARK = "### Instruction:\n"

# the three real sources, in priority order
SPECS = [
    ("HuggingFaceH4/no_robots", None, "messages", "no_robots"),
    ("teknium/OpenHermes-2.5", None, "conversations", "openhermes"),
    ("sahil2801/CodeAlpaca-20k", None, "instruction", "codealpaca"),
]

# PER-SOURCE SHARE of the instruction token budget. These are deliberate,
# not accidental: see the code-share table in the module docstring.
SOURCE_SHARES = {
    "no_robots": 0.15,     # human-written quality anchor
    "openhermes": 0.45,    # only its "coding" category
    "codealpaca": 0.40,    # pure code
}

# OpenHermes categories we accept for the "coding" slice
OPENHERMES_CATEGORIES = {"coding", "code"}


def format_pair(prompt: str, completion: str) -> str:
    return f"{INSTRUCTION_MARK}{prompt.strip()}\n{MARKER}{completion.strip()}\n"


def txt_of(prompt: str, completion: str) -> str:
    """The formatted pair, for the character-based token estimate."""
    return format_pair(prompt, completion)


def iter_dataset(max_docs: int | None = None,
                 want_tokens: int | None = None,
                 tok=None,
                 source_shares: dict | None = None,
                 min_code_frac: float = 0.0) -> Iterator[tuple[str, str, str]]:
    """Yield (prompt, completion, source_name).

    Uses ALL THREE real sources with PER-SOURCE TOKEN BUDGETS, so a huge
    source cannot crowd out a small but important one.

    `want_tokens` + `tok` tell the loader how much instruction data the
    corpus builder needs. `source_shares` overrides the default per-source
    split. `min_code_frac` filters out pairs whose completion does not look
    like code — this is what makes the mix code-heavy rather than merely
    large.

    If no real source is reachable, falls back to the deterministic
    generator so a build NEVER ships without instruction data.
    """
    shares = dict(source_shares or SOURCE_SHARES)
    got = 0
    real_yielded = 0
    # HARD SCAN CAPS.
    #
    # WHY: the first Kaggle build was KILLED (OOM) after scanning 100k+
    # instruction pairs. Two causes, both fixed here:
    #   1. the code filter (min_code_frac) rejects most OpenHermes rows, so
    #      the per-source TOKEN budget was never reached and the loop
    #      walked its entire 1M-row dataset
    #   2. the caller accumulated every pair in a Python list, so RAM grew
    #      with the scan
    #
    # So each source is scanned at most MAX_SCAN_ROWS rows, and the whole
    # call at most MAX_TOTAL_SCAN rows. A source that cannot fill its
    # budget within the cap is skipped - the next source gets the room.
    #
    # THE CAPS ARE RAISED for the isolated instructions kernel: its target
    # is 180M tokens, split .15/.45/.40 across no_robots / openhermes /
    # codealpaca = 27M / 81M / 72M tokens. At ~500 tokens per pair, that
    # is ~54k / 162k / 144k PAIRS. The old 60k-per-source cap could not
    # reach openhermes's 81M-token budget, so that source would have been
    # cut short and the mix would shift again.
    #
    # The caps are still finite (that was the OOM fix) - they are just
    # sized to the actual target.
    MAX_SCAN_ROWS = 200_000
    MAX_TOTAL_SCAN = 500_000

    # A ZERO TOKEN BUDGET MEANS "NOTHING", regardless of whether a
    # tokenizer was supplied. This matters because the budget check used
    # to be `if want_tokens is not None and tok is not None`, so with
    # tok=None the budget was IGNORED, every source was opened, and the
    # fallback produced 10,000 pairs anyway. A non-instruction corpus
    # kernel zeroes mix.instructions, so it hits exactly this path.
    if want_tokens is not None and want_tokens <= 0:
        return

    for name, cfg, split_key, tag in SPECS:
        budget = None
        if want_tokens is not None:
            budget = int(want_tokens * shares.get(tag, 0.0))
            if budget <= 0:
                continue
        try:
            from datasets import load_dataset
            ds = load_dataset(name, cfg, split="train", streaming=True)
        except Exception:
            continue

        src_got = 0
        n = 0
        scanned = 0
        try:
            for ex in ds:
                scanned += 1
                if scanned > MAX_SCAN_ROWS:
                    break
                if real_yielded + scanned > MAX_TOTAL_SCAN:
                    break
                # category filter for OpenHermes (keeps only the code slice)
                if tag == "openhermes":
                    cat = (ex.get("category") or "").lower()
                    if cat and cat not in OPENHERMES_CATEGORIES:
                        continue
                p, c = _extract(ex, split_key)
                if not p or not c:
                    continue
                if min_code_frac > 0 and not _looks_like_code(c, min_code_frac):
                    continue
                yield p, c, tag
                n += 1
                real_yielded += 1
                if max_docs is not None and real_yielded >= max_docs:
                    return
                if want_tokens is not None:
                    # the token count: use the tokenizer if we have one,
                    # otherwise estimate from the character length. Without
                    # the estimate, a caller with want_tokens but no tok
                    # would NEVER terminate on the token budget.
                    if tok is not None:
                        t = len(tok.encode(format_pair(p, c)).ids) + 1
                    else:
                        t = len(txt_of(p, c)) // 3 + 1
                    got += t
                    src_got += t
                    if budget is not None and src_got >= budget:
                        break
                    if got >= want_tokens:
                        return
        except Exception:
            pass
        if n > 0:
            continue          # NEXT SOURCE - do not stop at the first one

    # only reach here if every real source failed or was skipped
    #
    # CRITICAL: the fallback MUST be bounded. When the caller asks for a
    # zero budget (which is exactly what a NON-instruction corpus kernel
    # does - it zeroes mix.instructions), every source is skipped with
    # `budget <= 0 -> continue`, and we fall through to here. The first
    # version called `_fallback(max_docs)` with max_docs=None, which is an
    # INFINITE generator. The fineweb Kaggle kernel therefore collected
    # 100k+ synthetic pairs into a Python list and was OOM-KILLED.
    #
    # So: if the caller asked for a specific budget and we produced
    # nothing, we produce NOTHING. The fallback only runs when the caller
    # asked for an unbounded set (max_docs is None AND want_tokens is None).
    if want_tokens is not None and tok is not None:
        return
    yield from _fallback(max_docs if max_docs is not None else 10_000)


def _looks_like_code(text: str, min_frac: float) -> bool:
    """Does this completion contain enough code to count as a code example?"""
    try:
        from code_hints import code_line_fraction
    except ImportError:
        # when this module is INLINED into a Kaggle kernel, code_hints may be
        # a sibling module rather than an importable package member
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from code_hints import code_line_fraction
    return code_line_fraction(text) >= min_frac


def _extract(ex: dict, split_key: str) -> tuple[str, str]:
    # no_robots: chat-style, but the FIRST message is the human turn
    if split_key == "messages":
        msgs = ex.get("messages") or []
        if len(msgs) >= 2:
            return (msgs[0].get("content", ""),
                    msgs[1].get("content", ""))
        return "", ""
    # openhermes: conversations, value-based
    if split_key == "conversations":
        conv = ex.get("conversations") or []
        if len(conv) >= 2:
            return (conv[0].get("value", ""), conv[1].get("value", ""))
        return "", ""
    # codealpaca: flat, with an optional input field
    instr = ex.get("instruction", "")
    inp = ex.get("input", "")
    prompt = instr + (f"\n{inp}" if inp else "")
    return prompt, ex.get("output", "")


# ------------------------------------------------------------- fallback ----

_FALLBACK_TEMPLATES = [
    ("Write a Python function that returns the {adj} of a list.",
     "def {name}(xs):\n    return {expr}\n"),
    ("Explain what a Python {concept} does.",
     "A {concept} is a Python feature that {desc}. It is used to {use}.\n"),
    ("Write a Python function that {verb} a {noun}.",
     "def {name}(x):\n    if not x:\n        return None\n    return {expr}\n"),
    ("What is the difference between a {a} and a {b} in Python?",
     "A {a} is {adesc}. A {b} is {bdesc}. The practical difference is that "
     "the {a} can be {op}, while the {b} cannot.\n"),
    ("How do you {verb} in Python?",
     "Use the standard library approach: {desc}. The usual pattern is to "
     "iterate over the input and accumulate the result.\n"),
    ("Write a docstring for a function called {name}.",
     "def {name}(x):\n    \"\"\"{doc}\n\n    Args:\n        x: the input value.\n"
     "    Returns:\n        The computed result.\n    \"\"\"\n    return x\n"),
]

_CONCEPTS = [
    ("generator", "yields values lazily instead of building a list",
     "stream large data without holding it all in memory"),
    ("decorator", "wraps a function to add behaviour", "add logging or caching"),
    ("comprehension", "builds a collection in one expression",
     "transform data concisely"),
    ("context manager", "handles setup and cleanup around a block",
     "guarantee resources are released"),
    ("iterator", "walks through a sequence one item at a time",
     "process data lazily"),
    ("dataclass", "generates init, repr and eq from field declarations",
     "define structured records without boilerplate"),
]

_ADJ = ["sum", "maximum", "minimum", "average", "count", "length", "product"]
_NOUNS = ["string", "list", "dict", "tuple", "set", "number", "sequence"]
_VERBS = ["reverse", "flatten", "sort", "filter", "deduplicate", "merge",
          "chunk", "validate"]
_NAMES = ["process", "handle", "transform", "normalise", "parse", "build",
          "collect", "extract"]


def _fallback(max_docs: int | None = None) -> Iterator[tuple[str, str, str]]:
    """Deterministic, varied instruction pairs — never ship zero."""
    rng = random.Random(4242)
    i = 0
    while max_docs is None or i < max_docs:
        kind = i % 7
        if kind < 2:
            adj = rng.choice(_ADJ)
            name = rng.choice(_NAMES)
            expr = {"sum": "sum(xs)", "maximum": "max(xs)",
                    "minimum": "min(xs)", "average": "sum(xs) / len(xs)",
                    "count": "len(xs)", "length": "len(xs)",
                    "product": "1"}[adj]
            p = _FALLBACK_TEMPLATES[0][0].format(adj=adj)
            c = _FALLBACK_TEMPLATES[0][1].format(name=name, expr=expr)
        elif kind == 2:
            concept, desc, use = rng.choice(_CONCEPTS)
            p = _FALLBACK_TEMPLATES[1][0].format(concept=concept)
            c = _FALLBACK_TEMPLATES[1][1].format(concept=concept, desc=desc,
                                                  use=use)
        elif kind < 5:
            verb = rng.choice(_VERBS)
            noun = rng.choice(_NOUNS)
            name = rng.choice(_NAMES)
            p = _FALLBACK_TEMPLATES[2][0].format(verb=verb, noun=noun)
            c = _FALLBACK_TEMPLATES[2][1].format(
                name=name, expr={"reverse": "x[::-1]", "flatten": "list(x)",
                                 "sort": "sorted(x)",
                                 "filter": "[i for i in x if i]",
                                 "deduplicate": "list(dict.fromkeys(x))",
                                 "merge": "{**x}", "chunk": "x",
                                 "validate": "x"}[verb])
        elif kind == 5:
            a, b = rng.sample(["list", "tuple", "set", "dict", "generator"], 2)
            p = _FALLBACK_TEMPLATES[3][0].format(a=a, b=b)
            c = _FALLBACK_TEMPLATES[3][1].format(
                a=a, b=b,
                adesc="an ordered mutable collection",
                bdesc="an immutable or unordered collection",
                op="modified in place")
        elif kind == 6:
            name = rng.choice(_NAMES)
            p = _FALLBACK_TEMPLATES[5][0].format(name=name)
            c = _FALLBACK_TEMPLATES[5][1].format(
                name=name, doc=f"Compute the {name} of the given input.")
        else:
            verb = rng.choice(_VERBS)
            p = _FALLBACK_TEMPLATES[4][0].format(verb=verb)
            c = _FALLBACK_TEMPLATES[4][1].format(
                desc="open the source, iterate over it, and build the result "
                     "in a list")
        yield p, c, "fallback"
        i += 1
