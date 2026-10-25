"""V1 DATA BUILDER v2 (FIX-CORE).
H1: main() actually wires all steps.  H2: numpy buffered pack (was struct.pack/token).
H3: [EOS] after every doc.  H4: ByteLevel BPE - byte fallback, preserves indents (was Whitespace+UNK).
H5: tokenizer trained on mixed stories+python sample.  F3: held-out 10k carved OUT of train file.
Offline-safe: python stdlib encoded FIRST (no download), TinyStories optional (needs datasets).
Run:  py -3.13 X:/Ai/data/build_real.py --max-tokens 100000000
      py -3.13 X:/Ai/data/build_real.py --max-tokens 300000 --skip-stories   (fast smoke)
"""
import argparse, hashlib, sys, time
from pathlib import Path
import numpy as np

OUT = Path("X:/Ai/data/mmap")
OUT.mkdir(parents=True, exist_ok=True)
RAW = Path("X:/Ai/data/raw")
VOCAB = 32000
HELD_OUT = 10_000
TOK_PATH = OUT / "tokenizer-32k.json"
TRAIN_BIN = OUT / "train_u16.bin"
EVAL_BIN = OUT / "eval_u16.bin"
SEQ = 1024
FLUSH_TOKENS = 1_000_000


def collect_python(max_files=4000):
    docs = []
    for root in sys.path:
        p = Path(root)
        if not p.is_dir():
            continue
        try:
            cands = sorted(p.rglob("*.py"))
        except Exception:
            continue
        for f in cands:
            if len(docs) >= max_files:
                return docs
            try:
                t = f.read_text(errors="ignore")
            except Exception:
                continue
            if 200 < len(t) < 60_000:
                docs.append(t)
    return docs


def python_windows(docs, win=4000, step=3000):
    for t in docs:
        for s in range(0, max(1, len(t) - 200), step):
            yield t[s:s + win]


def stories_iter(max_stories=None):
    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"  datasets unavailable ({e}) - skipping TinyStories")
        return
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    n = 0
    for ex in ds:
        yield ex.get("text", "")
        n += 1
        if max_stories and n >= max_stories:
            return


def train_tokenizer(sample_texts):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)   # H4: indents survive
    tok.decoder = ByteLevelDecoder()
    tr = BpeTrainer(vocab_size=VOCAB, special_tokens=["[EOS]"],
                    initial_alphabet=ByteLevel.alphabet())  # H4: 256-byte fallback, no UNK
    tok.train_from_iterator(sample_texts, trainer=tr)
    tok.save(str(TOK_PATH))
    return tok


class Packer:
    """H2: buffered u16 pack. H3: [EOS] after every doc. Dedup blake2b-64."""

    def __init__(self, path, tok):
        self.f = open(path, "wb")
        self.tok = tok
        self.eos = tok.token_to_id("[EOS]")
        self.seen = set()
        self.buf = []
        self.n_tok = 0
        self.n_docs = 0

    def add(self, txt):
        h = hashlib.blake2b(txt.encode("utf-8", "ignore")[:2000], digest_size=8).digest()
        if h in self.seen:
            return False
        self.seen.add(h)
        ids = self.tok.encode(txt).ids
        if len(ids) < 8:
            return False
        self.buf.extend(ids[:SEQ])
        self.buf.append(self.eos)
        self.n_tok += min(len(ids), SEQ) + 1
        self.n_docs += 1
        if len(self.buf) >= FLUSH_TOKENS:
            self.flush()
        return True

    def flush(self):
        if self.buf:
            self.f.write(np.asarray(self.buf, dtype=np.uint16).tobytes())
            self.buf = []

    def close(self):
        self.flush()
        self.f.close()


def carve_held_out():
    n_bytes = TRAIN_BIN.stat().st_size
    n_tok = n_bytes // 2
    keep = n_tok - HELD_OUT
    if keep <= 0:
        print(f"  too few tokens ({n_tok}) to carve {HELD_OUT} - skipping carve")
        return 0
    with open(TRAIN_BIN, "rb") as f:
        f.seek(keep * 2)
        eval_bytes = f.read()
    EVAL_BIN.write_bytes(eval_bytes)
    with open(TRAIN_BIN, "r+b") as f:
        f.truncate(keep * 2)
    print(f"[4/4] F3 carve: train {keep:,} tok -> train_u16.bin | "
          f"held-out {HELD_OUT:,} tok -> eval_u16.bin (disjoint)")
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=100_000_000)
    ap.add_argument("--skip-stories", action="store_true")
    ap.add_argument("--retrain-tok", action="store_true")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="keep python-first order (v1 behavior)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--stories-max", type=int, default=420_000)
    a = ap.parse_args()

    py_docs = collect_python()
    print(f"[1/4] stdlib python: {len(py_docs)} files collected (offline-safe)")

    if TOK_PATH.exists() and not a.retrain_tok:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOK_PATH))
        print(f"[2/4] tokenizer loaded: {TOK_PATH.name} ({tok.get_vocab_size()} merges vocab)")
    else:
        sample = list(python_windows(py_docs[:1200]))[:4000]
        if not a.skip_stories:
            sample += [t for t in stories_iter(max_stories=8000)]
        print(f"[2/4] training ByteLevel BPE {VOCAB} on {len(sample)} mixed docs...")
        tok = train_tokenizer(sample)

    print(f"[3/4] encoding to {TRAIN_BIN.name} (target {a.max_tokens:,} tokens)...")
    docs = list(python_windows(py_docs))
    if not a.skip_stories:
        t0s = time.time()
        docs.extend(t for t in stories_iter(max_stories=a.stories_max))
        print(f"  stories materialized: {len(docs)} total docs in memory "
              f"({time.time() - t0s:.0f}s)")
    if a.no_shuffle:
        print("  order: python-first (v1)")
    else:
        import random
        random.Random(a.seed).shuffle(docs)
        print(f"  SHUFFLED {len(docs)} docs (seed {a.seed}) - interleaved python+stories")
    pack = Packer(TRAIN_BIN, tok)
    for w in docs:
        if pack.n_tok >= a.max_tokens:
            break
        pack.add(w)
    print(f"  encoded: {pack.n_docs} docs, {pack.n_tok:,} tokens")
    if not a.skip_stories and pack.n_tok < a.max_tokens:
        t0 = pack.n_tok
        for txt in stories_iter():
            if pack.n_tok >= a.max_tokens:
                break
            pack.add(txt)
        print(f"  top-up: +{pack.n_tok - t0:,} tokens (total {pack.n_tok:,})")
    pack.close()
    size_mb = TRAIN_BIN.stat().st_size / 1e6
    print(f"  wrote {size_mb:.1f} MB u16")
    carve_held_out()
    print("DONE. Next: py -3.13 X:/Ai/train/loop.py --steps 3050")


if __name__ == "__main__":
    main()
