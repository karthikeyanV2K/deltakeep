"""Regression test for the digit-atom gate.

THE BUG THIS TEST EXISTS FOR
----------------------------
`data/build_v3.py::build_digit_atom_tokenizer` verified the digit-atom
property with `str.isdigit()`, which is True for Unicode No-category
characters (superscripts 1,2,3). In ByteLevel those glyphs are the LATIN-1
RENDERING OF UTF-8 CONTINUATION BYTES: the prime sign U+2032 is
E2 80 B2, and 0xB2 is rendered as the glyph '2'. A token that contains NO
digits in the source text therefore looks like a 2-digit token, and the
Kaggle build died with:

    DIGIT-ATOM VERIFY FAILED: 4 tokens contain 2+ digits
    (e.g. ['¹æ³ķ', 'æĸ¹æ³ķ', 'å¹³', '²Ð¾Ð¹'])

Every one of those glyphs is a continuation byte, not a digit in the text.

The fix counts ASCII digits only. ASCII digits are the only characters
whose ByteLevel glyph is themselves (byte 0x30-0x39 is never a UTF-8
continuation byte), so counting them counts the digits actually IN THE
TEXT. The splitter (Split(Regex(r"\\d"))) already isolates every Nd digit,
so no token can hold two ASCII digits.

Run:  python scripts/test_digit_atom_gate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAILURES: list[str] = []

# the exact offender strings from the Kaggle log, as escapes so this file
# stays pure ASCII and survives any console encoding
OFFENDERS = (
    "\u00b9\u00e6\u00b3\u0127",      # ¹æ³ķ
    "\u00e6\u0138\u00b9\u00e6\u00b3\u0127",  # æĸ¹æ³ķ
    "\u00e5\u00b9\u00b3",            # å¹³
    "\u00b2\u00d0\u00be\u00d0\u00b9",  # ²Ð¾Ð¹
)


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def old_count(s: str) -> int:
    return sum(1 for c in s if c.isdigit())


def new_count(s: str) -> int:
    return sum(1 for c in s if c in "0123456789")


def main() -> None:
    print("A. the false positive is reproduced with the OLD counter")
    for tok in OFFENDERS:
        check(f"old counter flags {tok!r}", old_count(tok) >= 2,
              f"old={old_count(tok)}")
        check(f"new counter ignores {tok!r}", new_count(tok) == 0,
              f"new={new_count(tok)}")

    print("B. real digits are still counted (the gate can still FAIL)")
    for s, n in (("556", 3), ("12", 2), ("0", 1), ("x42y", 2), ("", 0)):
        check(f"new_count({s!r}) == {n}", new_count(s) == n,
              f"got {new_count(s)}")

    print("C. the source files carry the fix (not just this test)")
    for rel in ("data/build_v3.py", "data/tokenizer_digit.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        # check EXECUTABLE lines only - the comment that explains the bug
        # mentions str.isdigit() on purpose
        code = "\n".join(ln for ln in src.splitlines()
                         if not ln.lstrip().startswith("#"))
        check(f"{rel}: ASCII counter present", 'c in "0123456789"' in code)
        check(f"{rel}: Unicode-wide counter gone", ".isdigit()" not in code)

    print("D. the live tokenizer still isolates digits")
    try:
        from tokenizers import Tokenizer, Regex
        from tokenizers.models import BPE
        from tokenizers.trainers import BpeTrainer
        from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    except Exception as e:
        print(f"  [SKIP] tokenizers unavailable: {e}")
    else:
        sample = [
            "x = 556 + 565\n",
            "the prime \u2032 and the superscript \u00b2 appear here\n",
            "def f(a, b):\n    return a * b - 1\n",
            "The year 1962 was important.\n",
        ] * 40
        tok = Tokenizer(BPE())
        tok.pre_tokenizer = Sequence([
            Split(Regex(r"\d"), behavior="isolated"),
            ByteLevel(add_prefix_space=False),
        ])
        # production sets the decoder too (data/build_v3.py) - without it the
        # round-trip check is meaningless
        tok.decoder = ByteLevelDecoder()
        tr = BpeTrainer(vocab_size=300, special_tokens=["[EOS]"],
                        initial_alphabet=ByteLevel.alphabet(),
                        continuing_subword_prefix="")
        tok.train_from_iterator(sample, trainer=tr)
        offenders = [t for t in tok.get_vocab()
                     if new_count(t.replace("\u0120", " ")
                                  .replace("\u010a", "\n")) >= 2]
        check("live tokenizer: no token holds 2+ ASCII digits",
              not offenders, f"offenders={offenders[:5]}")
        ids_556 = tok.encode("556").ids
        check("'556' splits into 3 tokens", len(ids_556) == 3,
              f"ids={ids_556}")
        check("'556' round-trips", tok.decode(ids_556) == "556",
              f"back={tok.decode(ids_556)!r}")

    print()
    if FAILURES:
        print(f"DIGIT-ATOM GATE TEST FAILED ({len(FAILURES)}): {FAILURES}")
        sys.exit(1)
    print("DIGIT-ATOM GATE TEST PASS")


if __name__ == "__main__":
    main()
