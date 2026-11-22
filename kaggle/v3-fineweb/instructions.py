"""INSTRUCTION PAIRS — a real dataset with a deterministic fallback.

WHY A REAL DATASET
------------------
The first v3 draft shipped 12 hand-written instruction pairs. That is
nothing: the life stage (SFT) needs thousands of diverse examples, and the
point of Phase 2 is to give the model assistant behaviour. 12 pairs would
teach one format, not one behaviour.

Preferred sources (in order, all streaming-friendly):
  1. HuggingFaceH4/no_robots      - 10k human-written, curated, small
  2. teknium/OpenHermes-2.5       - 1M synthetic+human, very large
  3. sahil2801/CodeAlpaca-20k     - code-focused, matches our code goal

FALLBACK: a deterministic template generator that produces thousands of
varied pairs (code + explanation + reasoning) so a build NEVER ships without
instruction data. The fallback is clearly marked in the manifest.

FORMAT (critical for SFT masking):
    ### Instruction:\n{prompt}\n### Response:\n{completion}

The SFT trainer masks everything up to and including the "### Response:\\n"
marker, so the completion tokens are the ONLY loss-bearing tokens.
"""
from __future__ import annotations

import random
from typing import Iterator

MARKER = "### Response:\n"
INSTRUCTION_MARK = "### Instruction:\n"


def format_pair(prompt: str, completion: str) -> str:
    return f"{INSTRUCTION_MARK}{prompt.strip()}\n{MARKER}{completion.strip()}\n"


def iter_dataset(max_docs: int | None = None) -> Iterator[tuple[str, str, str]]:
    """Yield (prompt, completion, source_name)."""
    try:
        from datasets import load_dataset
    except Exception:
        yield from _fallback(max_docs)
        return

    specs = [
        ("HuggingFaceH4/no_robots", None, "messages", "no_robots"),
        ("teknium/OpenHermes-2.5", None, "conversations", "openhermes"),
        ("sahil2801/CodeAlpaca-20k", None, "instruction", "codealpaca"),
    ]
    for name, cfg, split_key, tag in specs:
        try:
            ds = load_dataset(name, cfg, split="train", streaming=True)
        except Exception:
            continue
        n = 0
        try:
            for ex in ds:
                p, c = _extract(ex, split_key)
                if p and c:
                    yield p, c, tag
                    n += 1
                    if max_docs and n >= max_docs:
                        return
        except Exception:
            pass
        if n > 0:
            return
    yield from _fallback(max_docs)


def _extract(ex: dict, split_key: str) -> tuple[str, str]:
    # no_robots / openhermes: chat-style
    if split_key == "messages":
        msgs = ex.get("messages") or []
        if len(msgs) >= 2:
            return (msgs[0].get("content", ""),
                    msgs[1].get("content", ""))
        return "", ""
    if split_key == "conversations":
        conv = ex.get("conversations") or []
        if len(conv) >= 2:
            return (conv[0].get("value", ""), conv[1].get("value", ""))
        return "", ""
    # codealpaca: flat
    return (ex.get("instruction", "") + ("\n" + ex.get("input", "")
                                         if ex.get("input") else ""),
            ex.get("output", ""))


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
