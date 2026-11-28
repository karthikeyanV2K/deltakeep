"""Digit-atom tokenizer — the measured fix for the number-precision wall.

WHY THIS EXISTS
---------------
dfvm's deep analysis (RESULTS.md) found the real wall:

    2-digit numbers are 100% atomic BPE ids
    3-digit numbers are only ~16% atomic, and the splits are NOT
    place-consistent: '556' and '565' tokenize to THE SAME two tokens
    IN REVERSE ORDER.

That is not a capacity problem. It is a SURFACE problem, and surface problems
have surface fixes. The same weights, with a different number surface, moved
Claude-2.1 from 28.3% -> 100% on add. dfvm v17a measured the same effect:
digit identity 31.1% -> 53.1% (2x) with atomization.

WHAT THIS DOES
--------------
Trains a ByteLevel BPE where NO vocabulary token contains two or more digit
characters. Digit runs are split into single-character tokens BEFORE BPE can
merge them.

    '556'  ->  ['5', '5', '6']     (never a merged '55' or '556')
    'x42y' ->  ['x', '4', '2', 'y']

Implementation: `Split(Regex(r'\d'), behavior='isolated')` + `ByteLevel`
in a `Sequence`. Because BPE merges never see a digit-run as a unit, no merge
can contain 2+ digits.

THE ASSERTION IS THE POINT
--------------------------
`verify_digit_atom()` fails loudly if any vocabulary token contains 2+ digits.
This is the same discipline as dfvm's `load_gate` kill-switch: the feature
must be able to be switched OFF (and then the model must be bit-identical to
the pre-feature model), and it must be possible to PROVE the feature is on.

Run:
    py -3.13 data/tokenizer_digit.py --train --sample 4000 --out data/kaggle-line/tokenizer-32k-digit.json
    py -3.13 data/tokenizer_digit.py --verify data/kaggle-line/tokenizer-32k-digit.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def count_digits(s: str) -> int:
    # ASCII only - see the comment in data/build_v3.py::build_digit_atom_tokenizer
    return sum(1 for c in s if c in "0123456789")


def build_tokenizer(sample_texts, vocab_size: int = 32000):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers import Regex

    tok = Tokenizer(BPE())
    # Split on individual digits, then ByteLevel the rest.
    # `isolated` means each match becomes its own token.
    digit_split = Split(Regex(r"\d"), behavior="isolated")
    byte_level = ByteLevel(add_prefix_space=False)
    tok.pre_tokenizer = Sequence([digit_split, byte_level])
    tok.decoder = ByteLevelDecoder()
    tr = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[EOS]"],
        initial_alphabet=ByteLevel.alphabet(),
        continuing_subword_prefix="",
    )
    tok.train_from_iterator(sample_texts, trainer=tr)
    return tok


def verify_digit_atom(tok) -> dict:
    """PROVE the property. Returns a report; raises if the guarantee fails."""
    vocab = tok.get_vocab()
    offenders = []
    for token, _tid in vocab.items():
        # tokenizers' ByteLevel uses the 'Ġ' prefix for space; strip the
        # byte-level alphabet markers before counting digits.
        plain = token.replace("Ġ", " ").replace("Ċ", "\n")
        if count_digits(plain) >= 2:
            offenders.append((token, count_digits(plain)))

    report = {
        "vocab_size": len(vocab),
        "offender_count": len(offenders),
        "offenders_sample": offenders[:20],
        "PASS": len(offenders) == 0,
    }
    return report


def roundtrip_probe(tok, samples) -> list[dict]:
    """Prove the tokenizer still round-trips text exactly."""
    rows = []
    for s in samples:
        ids = tok.encode(s).ids
        back = tok.decode(ids)
        rows.append({
            "text": s[:80],
            "n_tokens": len(ids),
            "roundtrip_ok": back == s,
            "back": back[:80],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--verify", default="", help="path to a tokenizer json")
    ap.add_argument("--out", default="data/kaggle-line/tokenizer-32k-digit.json")
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    if a.verify:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.verify)
        rep = verify_digit_atom(tok)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["PASS"]:
            raise SystemExit(f"DIGIT-ATOM VERIFY FAILED: "
                             f"{rep['offender_count']} tokens contain 2+ digits")
        print("DIGIT-ATOM VERIFY PASS")
        return

    if not a.train:
        ap.error("need --train or --verify")

    # sample text: local python + any local .txt corpora if present
    sample: list[str] = []
    rng = random.Random(a.seed)
    py_files: list[Path] = []
    for root in sys.path:
        p = Path(root)
        if p.is_dir():
            try:
                py_files.extend(sorted(p.rglob("*.py"))[:400])
            except Exception:
                continue
    rng.shuffle(py_files)
    for f in py_files:
        if len(sample) >= a.sample:
            break
        try:
            t = f.read_text(errors="ignore")
        except Exception:
            continue
        if 200 < len(t) < 60_000:
            sample.append(t[:4000])

    for extra in ("X:/Ai/data/raw/tinystories", "data/raw/tinystories"):
        d = Path(extra)
        if d.is_dir():
            txts = sorted(d.glob("*.txt"))
            rng.shuffle(txts)
            for f in txts:
                if len(sample) >= a.sample:
                    break
                try:
                    sample.append(f.read_text(errors="ignore")[:4000])
                except Exception:
                    continue

    if not sample:
        raise SystemExit("no training text found locally - attach corpora first")

    print(f"[digit-atom] training on {len(sample)} docs, vocab={a.vocab}")
    tok = build_tokenizer(sample, a.vocab)
    rep = verify_digit_atom(tok)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if not rep["PASS"]:
        raise SystemExit(f"DIGIT-ATOM VERIFY FAILED during build: "
                         f"{rep['offender_count']} offenders")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"saved {out}")

    probes = roundtrip_probe(tok, [
        "x = 556 + 565",
        "def f(a, b):\n    return a * b - 1",
        "The year 1962 was important.",
        "12 + 34 = 46",
        "print(f'{x:03d}')",
    ])
    print(json.dumps(probes, indent=2, ensure_ascii=False))
    bad = [p for p in probes if not p["roundtrip_ok"]]
    if bad:
        raise SystemExit(f"ROUNDTRIP FAILED on {len(bad)}/{len(probes)} probes")


if __name__ == "__main__":
    main()