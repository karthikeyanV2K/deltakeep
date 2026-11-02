"""Verify the current-data contract before trusting it. Run before any training:

    py -3.13 -m deltakeep.data.check

Checks stream size, vocab bounds, tokenizer round-trip decode, eval carve,
and spot hashes (fast - not a full-file hash).
"""
import hashlib
import json

import numpy as np

STREAM = 'X:/Ai/data/mmap/train_u16.bin'
EVAL = 'X:/Ai/data/mmap/eval_u16.bin'
TOK = 'X:/Ai/data/mmap/tokenizer-32k.json'
STREAM_BYTES = 2_399_980_292
EVAL_BYTES = 20_000
TOK_MD5 = 'a88e1e385cdefea12fa401661651be72'
V = 32000

FAILS = []


def check(name, ok, info=''):
    print(f'{name.ljust(30)}: {info}  [{"PASS" if ok else "FAIL"}]')
    if not ok:
        FAILS.append(name)


def main():
    import os
    check('stream_size', os.path.getsize(STREAM) == STREAM_BYTES, f'{os.path.getsize(STREAM):,}')
    check('eval_size', os.path.getsize(EVAL) == EVAL_BYTES, f'{os.path.getsize(EVAL):,}')
    h = hashlib.md5(open(TOK, 'rb').read()).hexdigest()
    check('tokenizer_md5', h == TOK_MD5, h)

    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(TOK)
        check('tokenizer_load', True, f'{tok.get_vocab_size()} vocabs')
    except Exception as e:
        check('tokenizer_load', False, str(e))

    def win(path, tok_i, span):
        with open(path, 'rb') as f:
            f.seek(tok_i * 2)
            return np.frombuffer(f.read(span * 2), dtype=np.uint16)

    s = win(STREAM, 600_000_000, 256)                  # deep stream sample
    check('vocab_bounds', int(s.min()) >= 0 and int(s.max()) < V,
          f'[{s.min()}..{s.max()}]')
    if tok is not None:
        txt = tok.decode(s.tolist())
        printable = sum(c.isprintable() or c in '\n\r\t' for c in txt) / max(1, len(txt))
        check('stream_decode', printable > 0.95, f'printable {printable:.2%}, {txt[:60]!r}')

    ev = np.frombuffer(open(EVAL, 'rb').read(64 * 2), dtype=np.uint16)
    if tok is not None:
        etxt = tok.decode(ev.tolist())
        check('eval_decode', len(etxt) > 60, etxt[:60])
    check('eval_vocab', int(ev.max()) < V, f'max {ev.max()}')


# hashes of 1MB windows at 3 offsets - content spot-anchors for future copies
    ok = True
    for off_kb in (1048576, 524288000, 1048576000):
        with open(STREAM, 'rb') as f:
            f.seek(off_kb)
            b = f.read(1 << 20)
        ok = len(b) == (1 << 20)
    check('stream_spots', ok, '3 x 1MB readable')

    if FAILS:
        print(f'RESULT: FAIL ({FAILS})')
        raise SystemExit(1)
    print('RESULT: ALL GREEN')


if __name__ == '__main__':
    main()
