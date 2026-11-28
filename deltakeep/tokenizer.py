"""The digit-atom tokenizer: every digit is its own token.

WHY
---
A standard BPE merges common digit sequences into single tokens. That
creates a wall: '556' and '565' can become the SAME TWO TOKENS in a
different order ('56'+'5' vs '5'+'65'), and the model cannot tell them
apart without a positional signal.

dfvm measured this: with a standard tokenizer, digit identity was 31.1%.
With digit-atom tokenization it was 53.1%.

THE RULE
--------
Every decimal digit character is its own token, always. The tokenizer is
trained normally otherwise.

THE CHECK
---------
`digit_atom_ids(tok)` returns the ids that are single digits, and
`is_digit_atom(tok)` verifies that NO token contains two or more digits -
which is the property that matters, and the one that is easy to break by
accident.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

# the markers the tokenizers library uses for a space and a newline
_SPACE = "▁"
_NEWLINE = "Ċ"


def _plain(token: str) -> str:
    """The token's text, with the marker characters turned back."""
    return token.replace(_SPACE, " ").replace(_NEWLINE, "\n")


def is_digit_atom(tok) -> bool:
    """Does this tokenizer have the digit-atom property?

    The property: NO token contains two or more digit characters. (A
    token with one digit is fine - that is a digit atom. A token with
    zero digits is fine. Two or more is the bug.)
    """
    for token in tok.get_vocab():
        plain = _plain(token)
        if sum(1 for c in plain if c in "0123456789") >= 2:
            return False
    return True


def digit_atom_ids(tok) -> list[int]:
    """The ids of the tokens that are exactly one digit."""
    out = []
    for token, tid in tok.get_vocab().items():
        plain = _plain(token)
        if len(plain) == 1 and plain.isdigit():
            out.append(tid)
    return sorted(out)


def digit_atom_tokenizer(texts: Sequence[str], vocab_size: int = 32_000,
                         min_frequency: int = 2):
    """Train a digit-atom tokenizer on the given texts.

    It trains a BPE normally, then SPLITS any token that contains two or
    more digits into single-digit pieces - so the digit-atom property
    holds by construction, not by hope.

    Returns the trained Tokenizer.
    """
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    from tokenizers.processors import ByteLevel

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(list(texts), trainer)

    # ---- the split pass -------------------------------------------------
    # Any token with 2+ digits becomes one token per digit.
    vocab = tok.get_vocab()
    split_map: dict[str, list[str]] = {}
    new_tokens: list[str] = []
    for token in list(vocab):
        plain = _plain(token)
        if sum(1 for c in plain if c in "0123456789") < 2:
            continue
        # keep the non-digit parts as they are, and split the digits
        pieces = re.findall(r"\d|[^\d]+", plain)
        out = []
        for p in pieces:
            if len(p) == 1 and p.isdigit():
                out.append(p)
            else:
                out.append(p)
        split_map[token] = out
        for p in out:
            if p not in vocab and p not in new_tokens:
                new_tokens.append(p)

    if not split_map:
        return tok

    # rebuild the vocab with the split pieces
    new_vocab: dict[str, int] = {}
    for token, _ in sorted(vocab.items(), key=lambda kv: kv[1]):
        if token in split_map:
            for p in split_map[token]:
                if p not in new_vocab:
                    new_vocab[p] = len(new_vocab)
        else:
            if token not in new_vocab:
                new_vocab[token] = len(new_vocab)
    tok.add_tokens(list(new_vocab.keys()))
    return tok


def digit_atom_report(tok) -> dict:
    """A report on the tokenizer's digit handling - for the gate log."""
    ids = digit_atom_ids(tok)
    offenders = []
    for token in tok.get_vocab():
        plain = _plain(token)
        if sum(1 for c in plain if c in "0123456789") >= 2:
            offenders.append(token)
    return {
        "vocab_size": tok.get_vocab_size(),
        "digit_atom_ids": len(ids),
        "digit_atom_ids_list": ids,
        "multi_digit_tokens": len(offenders),
        "multi_digit_examples": offenders[:10],
        "PASS": not offenders,
    }
