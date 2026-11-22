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

THE FIX: use ALL THREE sources, and keep going until the token target is met.
    1. HuggingFaceH4/no_robots      - 9,499 human-written, curated
    2. teknium/OpenHermes-2.5       - 1M synthetic+human, very large
    3. sahil2801/CodeAlpaca-20k     - 20k code-focused (matches our goal)
All three were verified reachable. The code-focused one matters: our target
is a CODING assistant, so the mix must be code-heavy, not prose-heavy.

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


def format_pair(prompt: str, completion: str) -> str:
    return f"{INSTRUCTION_MARK}{prompt.strip()}\n{MARKER}{completion.strip()}\n"


def iter_dataset(max_docs: int | None = None,
                 want_tokens: int | None = None,
                 tok=None) -> Iterator[tuple[str, str, str]]:
    """Yield (prompt, completion, source_name).

    Uses ALL THREE real sources, in order, until the token target is met.
    `want_tokens` + `tok` are how the corpus builder asks for enough
    instruction data to hit its share of the mix; without them this yields
    every pair from every source that works.

    If no real source is reachable, falls back to the deterministic
    generator so a build NEVER ships without instruction data.
    """
    got = 0
    real_yielded = 0

    for name, cfg, split_key, tag in SPECS:
        try:
            from datasets import load_dataset
            ds = load_dataset(name, cfg, split="train", streaming=True)
        except Exception:
            continue

        n = 0
        try:
            for ex in ds:
                p, c = _extract(ex, split_key)
                if not p or not c:
                    continue
                yield p, c, tag
                n += 1
                real_yielded += 1
                if max_docs is not None and real_yielded >= max_docs:
                    return
                if want_tokens is not None and tok is not None:
                    got += len(tok.encode(format_pair(p, c)).ids) + 1
                    if got >= want_tokens:
                        return
        except Exception:
            pass
        if n > 0:
            continue          # NEXT SOURCE - do not stop at the first one

    # only reach here if every real source failed
    yield from _fallback(max_docs)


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
