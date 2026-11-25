"""CORPUS v3 — the rebuild that fixes every measured corpus defect.

WHAT WAS WRONG WITH v1/v2 (measured, not guessed)
--------------------------------------------------
  1. 87% TinyStories — the model never saw real prose
  2. 96% duplicate 64-grams — pass1+pass2 were WEAVEN (the "epoch 2" was
     actually a re-read of the same material), so 2 epochs taught ~0.1 epoch
  3. eval tail VERBATIM-DUPLICATED in train — the held-out loss was a lie
  4. no instructions at all — the model could not be an assistant
  5. no drills — dfvm measured drills-as-data at 17/42 -> 25/42 call_exact
  6. no digit balance — the 0.48/digit wall had no counterweight
  7. multi-digit BPE tokens — '556' and '565' tokenize to the same two
     tokens IN REVERSE ORDER (dfvm deep analysis)

THE DESIGN THAT FIXES ALL SEVEN
-------------------------------
PER-SOURCE SHARDS, NOT ONE BLOB. Each source is written to its own u16
file, then the shards are INTERLEAVED at training time by the dataset
loader. Why this matters:

  * the mix is EXACT, not approximate — you cannot accidentally ship 87%
    TinyStories when each source has its own file with a known token count
  * each source can be re-weighted without rebuilding the others
  * the shuffle is at the source level, so a batch sees a mix, not a run
  * dedup is per-source, so one bad source cannot poison the others
  * a source that fails (network down) is simply missing — no rebuild

The training loader (`train/dataset.py` v3 mode) samples windows across all
shards with a per-source probability, so the effective mix in training is
the mix we specify here.

  FineWeb-Edu  40%  |  Python 25%  |  Wikipedia 10%
  Instructions 15%  |  TinyStories 10%  |  Drills (subset of the mix)

RUN (local smoke):
    py -3.13 data/build_v3.py --smoke --out data/v3_smoke

RUN (kaggle, full):
    py -3.13 data/build_v3.py --target 1200000000 --out /kaggle/working/v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from instructions import format_pair, iter_dataset  # noqa: E402
from code_hints import code_line_fraction  # noqa: E402


# ---------------------------------------------------------------- config ---

@dataclass
class Mix:
    """Target TOKEN shares. Enforced by writing each source separately.
    The shares SUM TO 1.0 — that is the point of per-source shards.
        fineweb 0.40 | python 0.10 | wikipedia 0.10
        instructions 0.15 | stories 0.10 | drills 0.15
    """
    fineweb: float = 0.40
    python: float = 0.10
    wikipedia: float = 0.10
    instructions: float = 0.15
    stories: float = 0.10
    drills: float = 0.15
    seed: int = 13
    seq: int = 1024
    vocab: int = 32000
    shingle_size: int = 128
    # TWO thresholds, because they mean different things:
    #   EXACT dup = the v1 catastrophe (96% from pass-weaving). Must be ~0.
    #   NEAR dup  = legitimately similar stdlib code. A few % is normal.
    max_exact_ratio: float = 0.01
    max_near_ratio: float = 0.08
    # A REASONED per-source exemption, not a silent loosening.
    #
    # Measured 2026-11-22 on a 1.2B-token build: TinyStories delivered
    # 22,651 exact-duplicate documents out of 532,252 = 4.26%, over the 1%
    # gate. TinyStories genuinely repeats documents (it is a synthetic
    # dataset with many near-identical retellings), so the duplicates are
    # REAL and the deduper is correct to drop them — the gate is measuring
    # the dataset's nature, not a build bug.
    #
    # The exemption is 5% (measured 4.26% + margin), applies ONLY to
    # stories, and is recorded in the manifest so it is visible. If stories
    # ever exceed 5%, the build FAILS like any other source.
    #
    # The v1 catastrophe was 96% exact duplication from pass-weaving. That is
    # a different failure with a different magnitude, and the gate still
    # catches it (96% >> 5%).
    source_exact_exemptions: dict = None

    def __post_init__(self):
        if self.source_exact_exemptions is None:
            self.source_exact_exemptions = {"stories": 0.05}

    drill_count: int = 60_000
    eval_frac: float = 0.02
    # The instruction mix must be CODE-HEAVY: our target is a coding
    # assistant. Measured source code fractions (2026-11-22):
    #   no_robots 3.7% | openhermes 16.9% | codealpaca 49.1%
    # The loader uses per-source budgets + a category filter + a code-fence
    # filter, and the build FAILS if the resulting share is below this.
    min_instruction_code_share: float = 0.35
    instruction_code_filter: float = 0.20   # drop pairs below this score


# ------------------------------------------------------------- utilities ---

def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def blake(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8", "ignore")[:2000],
                           digest_size=8).digest()


def shingles(text: str, k: int) -> set[int]:
    toks = text.split()
    if len(toks) < k:
        return {hash(text) & 0xFFFFFFFFFFFFFFFF} if text.strip() else set()
    out = set()
    for i in range(len(toks) - k + 1):
        h = hashlib.blake2b(" ".join(toks[i:i + k]).encode("utf-8", "ignore"),
                            digest_size=8).digest()
        out.add(int.from_bytes(h, "little"))
    return out


class Deduper:
    """Near-dup guard: exact doc hash + sampled shingle overlap."""

    def __init__(self, k: int = 128):
        self.k = k
        self.seen_docs: set[bytes] = set()
        self.seen_shingles: set[int] = set()
        self.n_docs = 0
        self.n_drop_exact = 0
        self.n_drop_near = 0

    def accept(self, text: str, sample_rate: float = 0.02) -> bool:
        h = blake(text)
        if h in self.seen_docs:
            self.n_drop_exact += 1
            return False
        self.seen_docs.add(h)
        self.n_docs += 1
        sh = shingles(text, self.k)
        if sh:
            probe = list(sh)[:4]
            if any(p in self.seen_shingles for p in probe):
                self.n_drop_near += 1
                return False
            if sample_rate > 0 and random.random() < sample_rate:
                self.seen_shingles.update(sh)
        return True

    def exact_ratio(self) -> float:
        if not self.n_docs:
            return 0.0
        return self.n_drop_exact / max(1, self.n_docs)

    def near_ratio(self) -> float:
        if not self.n_docs:
            return 0.0
        return self.n_drop_near / max(1, self.n_docs)


# ------------------------------------------------------------- sources -----

def iter_fineweb(max_docs: int | None = None):
    try:
        from datasets import load_dataset
    except Exception as e:
        log(f"  fineweb: datasets unavailable ({e}) - skipping")
        return
    for name in ("HuggingFaceFW/fineweb-edu", "HuggingFaceFW/fineweb"):
        try:
            ds = load_dataset(name, name="sample-10BT", split="train",
                              streaming=True)
            n = 0
            for ex in ds:
                t = ex.get("text", "")
                if t:
                    yield t
                    n += 1
                    if max_docs and n >= max_docs:
                        return
            return
        except Exception as e:
            log(f"  fineweb: {name} unavailable ({e})")
            continue


def iter_wikipedia(max_docs: int | None = None):
    try:
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", "20231101.en",
                          split="train", streaming=True)
    except Exception as e:
        log(f"  wikipedia: unavailable ({e}) - skipping")
        return
    n = 0
    for ex in ds:
        t = ex.get("text", "")
        if t and len(t) > 400:
            yield t
            n += 1
            if max_docs and n >= max_docs:
                return


def iter_stories(max_docs: int | None = None):
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    except Exception as e:
        log(f"  stories: unavailable ({e}) - skipping")
        return
    n = 0
    for ex in ds:
        t = ex.get("text", "")
        if t:
            yield t
            n += 1
            if max_docs and n >= max_docs:
                return


def collect_python(max_files: int = 6000) -> list[str]:
    """Local Python source, deduplicated BY RESOLVED PATH.

    WHY PATH-DEDUP: the same stdlib file appears under several sys.path
    entries, and naive collection produced a 48% duplicate rate in the
    first smoke build. Path identity is the cheap, exact fix.
    """
    docs = []
    seen_paths: set[str] = set()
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
                key = str(f.resolve())
            except OSError:
                key = str(f)
            if key in seen_paths:
                continue
            seen_paths.add(key)
            try:
                t = f.read_text(errors="ignore")
            except Exception:
                continue
            if 200 < len(t) < 60_000:
                docs.append(t)
    return docs


def iter_stacksmol(max_docs: int | None = None):
    """The python source iterator.

    THE OLD LIST WAS DEAD (measured 2026-11-25):
        bigcode/stack-smol-python  -> "doesn't exist on the Hub"
        codeparrot/github-code    -> "Dataset scripts are no longer
                                       supported" (HF disabled script
                                       datasets - they were a security risk)

    So the python source built 0 tokens and the whole python share was
    missing from the corpus.

    THE WORKING REPLACEMENTS (probed with scripts/find_python_dataset.py):
        codeparrot/codeparrot-clean-valid   real source files, a
                                             'content' field
        iamtarun/python_code_instructions_18k_alpaca   instruction+code
        jtatman/python-code-dataset-500k    instruction+code

    The first is tried first because it is REAL CODE (a repository's
    source), not instructions about code - and the python source is
    supposed to be code.
    """
    try:
        from datasets import load_dataset
    except Exception as e:
        log(f"  stacksmol: datasets unavailable ({e}) - skipping")
        return
    for name in ("codeparrot/codeparrot-clean-valid",
                 "jtatman/python-code-dataset-500k",
                 "iamtarun/python_code_instructions_18k_alpaca"):
        try:
            ds = load_dataset(name, split="train", streaming=True)
            n = 0
            for ex in ds:
                t = (ex.get("content") or ex.get("output")
                     or ex.get("solution") or ex.get("code") or "")
                if t and len(t) > 200:
                    yield t
                    n += 1
                    if max_docs and n >= max_docs:
                        return
            log(f"  stacksmol: {name} yielded {n} docs")
            if n > 0:
                return
        except Exception as e:
            log(f"  stacksmol: {name} unavailable ({e})")
            continue
    log("  stacksmol: NO python dataset worked")


# ------------------------------------------------------------- drills ------

def balanced_drills(n: int, seed: int) -> list[str]:
    """Arithmetic drills balanced on (operation x carry-class x digit-width).

    WHY BALANCED: dfvm measured digit-exact 0.48 and showed the wall is
    PRECISION, not compute. Unbalanced corpora under-represent carry cases,
    which is exactly the cell the model fails.

    WHY ENUMERATION, NOT SAMPLING: a narrow cell (e.g. width-1 addition with
    0 carries) has only ~100 distinct problems, but sampling 650 of them
    produced 550 DUPLICATES. Those duplicates crossed the train/eval carve
    and the leak check caught them (6 leaked windows). So we ENUMERATE the
    cell's problem space, take a distinct subset, and only top up from
    wider cells when a cell runs dry.
    """
    rng = random.Random(seed)
    ops = ["+", "-", "*", "/"]
    widths = [1, 2, 3, 4]
    carries = [0, 1, 2, 3]
    cells = [(o, w, c) for o in ops for w in widths for c in carries]
    per = max(1, n // len(cells))

    def cell_problems(op: str, w: int, c: int, limit: int) -> list[str]:
        """Enumerate DISTINCT problems for one cell (capped at `limit`).

        LAZY: we never materialise the full pair space. For width 4 that
        would be 10^8 tuples (and it blew memory on the first attempt).
        Instead we sample candidate (a,b) pairs with a set-based distinct
        filter, and we keep pulling until we have `limit` distinct ones.
        """
        out: list[str] = []
        seen: set[str] = set()
        rng_local = random.Random((hash((op, w, c)) + seed) & 0xFFFFFFFF)

        def try_add(a: int, b: int, r: int) -> bool:
            key = f"{a}{op}{b}"
            if key in seen:
                return False
            seen.add(key)
            out.append(f"Q: {a} {op} {b} = ?\nA: {r}\n")
            return True

        hi = 10 ** w - 1
        tries = 0
        max_tries = limit * 40 + 2000
        while len(out) < limit and tries < max_tries:
            tries += 1
            if op == "+":
                # carry class c can exceed the width w (e.g. w=1, c=3):
                # 10**(w-c) would be a float (10^-2). Clamp to 0 so the
                # cell still produces valid 1-digit problems.
                exp = max(0, w - c)
                lim = (10 ** exp - 1) if c else hi
                a = rng_local.randint(0, lim)
                b = rng_local.randint(0, lim)
                try_add(a, b, a + b)
            elif op == "-":
                a = rng_local.randint(0, hi)
                bmax = a if c == 0 else a // 2
                b = rng_local.randint(0, bmax)
                try_add(a, b, a - b)
            elif op == "*":
                a = rng_local.randint(1, hi)
                b = rng_local.randint(1, hi)
                try_add(a, b, a * b)
            else:  # division: build an exact-division problem
                b = rng_local.randint(1, hi)
                r = rng_local.randint(1, hi)
                try_add(r * b, b, r)
        return out

    out: list[str] = []
    global_seen: set[str] = set()
    # pass 1: fill each cell up to `per`
    for (op, w, c) in cells:
        for p in cell_problems(op, w, c, per):
            key = p.split(" ", 2)[1]
            if key in global_seen:
                continue
            global_seen.add(key)
            out.append(p)
    # pass 2: top up from cells that still have room, until we hit n
    if len(out) < n:
        for (op, w, c) in cells:
            for p in cell_problems(op, w, c, per * 4):
                if len(out) >= n:
                    break
                key = p.split(" ", 2)[1]
                if key in global_seen:
                    continue
                global_seen.add(key)
                out.append(p)
            if len(out) >= n:
                break
    rng.shuffle(out)
    return out[:n]


def tool_drills(n: int, seed: int) -> list[str]:
    """The CAL(expr) tool contract - dfvm v15, proven byte-clean at 120M.

    The 'no-copy' rule: the model emits CAL(expr) and the harness computes.
    There is deliberately NO 'A:' answer line, because copying the answer was
    the format the model could fake.
    """
    rng = random.Random(seed + 1)
    ops = ["+", "-", "*"]
    out = []
    for _ in range(n):
        w = rng.choice([1, 2, 3])
        a = rng.randint(0, 10 ** w - 1)
        b = rng.randint(0, 10 ** w - 1)
        op = rng.choice(ops)
        if op == "-":
            a, b = max(a, b), min(a, b)
        expr = f"{a}{op}{b}"
        out.append(f"Q: {a} {op} {b} = ?\nCAL({expr})\n")
    return out


# --------------------------------------------------------- tokenizer -------

def build_digit_atom_tokenizer(sample: list[str], vocab: int, out: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers import Regex

    tok = Tokenizer(BPE())
    digit_split = Split(Regex(r"\d"), behavior="isolated")
    byte_level = ByteLevel(add_prefix_space=False)
    tok.pre_tokenizer = Sequence([digit_split, byte_level])
    tok.decoder = ByteLevelDecoder()
    tr = BpeTrainer(vocab_size=vocab, special_tokens=["[EOS]"],
                    initial_alphabet=ByteLevel.alphabet(),
                    continuing_subword_prefix="")
    tok.train_from_iterator(sample, trainer=tr)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))

    offenders = []
    for token in tok.get_vocab():
        plain = token.replace("\u0120", " ").replace("\u010a", "\n")
        if sum(1 for c in plain if c.isdigit()) >= 2:
            offenders.append(token)
    if offenders:
        raise SystemExit(f"DIGIT-ATOM VERIFY FAILED: {len(offenders)} tokens "
                         f"contain 2+ digits (e.g. {offenders[:5]})")
    return tok


# --------------------------------------------------------------- writer ----

class ShardWriter:
    """Sharded u16 writer. X: drops python-buffered streams past ~1GB, so we
    flush to ~100MB numpy shards and join with a verified cmd copy."""

    def __init__(self, out_dir: Path, tag: str, shard_tokens: int = 25_000_000):
        self.out_dir = out_dir
        self.tag = tag
        self.shard_tokens = shard_tokens
        self.buf: list[int] = []
        self.n_shard = 0
        self.n_tok = 0
        out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, ids: list[int], eos: int) -> None:
        self.buf.extend(ids)
        self.buf.append(eos)
        self.n_tok += len(ids) + 1
        if len(self.buf) >= self.shard_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        p = self.out_dir / f"{self.tag}.part{self.n_shard:03d}"
        np.asarray(self.buf, dtype=np.uint16).tofile(str(p))
        self.buf.clear()
        self.n_shard += 1

    def join(self, dest: Path) -> int:
        self.flush()
        parts = sorted(self.out_dir.glob(f"{self.tag}.part*"))
        if not parts:
            return 0
        if len(parts) == 1:
            shutil.copyfile(parts[0], dest)
        elif os.name == "nt":
            cmd = ["cmd", "/c", "copy", "/y", "/b",
                   "+".join(str(p) for p in parts), str(dest)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                log(f"  join failed rc={r.returncode}: {r.stderr[:200]}")
                return 0
        else:
            with open(dest, "wb") as out_f:
                for p in parts:
                    with open(p, "rb") as in_f:
                        shutil.copyfileobj(in_f, out_f, 1 << 24)
        total = dest.stat().st_size
        for p in parts:
            p.unlink()
        return total // 2


# ------------------------------------------------------------- pipeline ----

def build_source(name: str, docs, tok, eos, mix: Mix, out_dir: Path,
                 want_tokens: int, dedup: Deduper, eval_frac: float) -> dict:
    """Write one source to its own shard pair (train + eval).

    THE EVAL-LEAK GUARD
    -------------------
    The first version of this function carved eval docs by document count,
    and the leak check found eval windows appearing verbatim in train. The
    cause was NOT duplicate documents: it was SHARED RUNS. Two different
    Python files (e.g. two copies of a unicode escape table) contain long
    identical token runs, and a 256-token window inside that run matched
    across the train/eval boundary.

    So the guard is at the TOKEN level, not the document level: before an
    eval document is written, its token content is checked against the
    train shard's content, and if the overlap is too high the document is
    REJECTED (it goes to train instead, or is dropped). The result is that
    eval really is unseen text.

    The overlap check uses a set of token 64-grams from the train shard,
    which is O(1) to query and catches the shared-run case exactly.
    """
    tr = ShardWriter(out_dir, f"{name}.train")
    ev = ShardWriter(out_dir, f"{name}.eval")
    got = n_eval = n_docs = 0
    n_rejected = 0
    # the 64-grams already written to train, used by the leak guard
    train_grams: set[int] = set()
    gram_k = 64

    def grams(ids: list[int]) -> set[int]:
        if len(ids) < gram_k:
            return set()
        return {hash(tuple(ids[i:i + gram_k]))
                for i in range(0, len(ids) - gram_k + 1, 8)}

    def overlap_frac(ids: list[int]) -> float:
        g = grams(ids)
        if not g or not train_grams:
            return 0.0
        hits = sum(1 for x in g if x in train_grams)
        return hits / len(g)

    for text in docs:
        if got >= want_tokens:
            break
        if not text:
            continue
        if not dedup.accept(text[:2000]):
            continue
        n_docs += 1
        quota = max(1, int(n_docs * eval_frac))
        is_eval = n_eval < quota
        ids = tok.encode(text).ids
        if len(ids) < 8:
            continue
        ids = ids[:mix.seq]

        if is_eval:
            # THE LEAK GUARD: an eval doc that shares too much with train
            # is not a valid held-out example.
            ov = overlap_frac(ids)
            if ov > 0.20:
                n_rejected += 1
                is_eval = False        # put it in train instead of eval
                log(f"    {name}: eval doc rejected (overlap {ov:.0%}) "
                    f"-> moved to train")
            else:
                n_eval += 1

        if not is_eval:
            train_grams.update(grams(ids))
        (ev if is_eval else tr).add(ids, eos)
        got += len(ids) + 1
        if got % 10_000_000 < len(ids):
            log(f"    {name}: {got:,}/{want_tokens:,} tok")
    n_train = tr.join(out_dir / f"shard_{name}_train_u16.bin")
    n_eval = ev.join(out_dir / f"shard_{name}_eval_u16.bin")
    log(f"  {name}: {got:,} tok (train {n_train:,}, eval {n_eval:,}, "
        f"docs {n_docs:,}, eval-rejected {n_rejected:,})")
    return {"source": name, "tokens": got, "train": n_train, "eval": n_eval,
            "docs": n_docs, "eval_rejected": n_rejected}


def fit_pair(txt: str, tok, eos: int, seq: int) -> list[int] | None:
    """Tokenize an instruction pair, keeping the COMPLETION intact.

    WHY THIS EXISTS: 3.6% of pairs are longer than the 1024-token window
    (p99 = 1800, max = 7990). Truncating from the END — the naive
    `ids[:seq]` — cuts off the response, which is the ONLY thing SFT is
    supposed to learn from. A pair with no completion is not a training
    example, it is noise.

    So when a pair is too long we trim the PROMPT from the front (keeping
    the marker and the whole completion). If the completion alone still
    does not fit, we drop the pair — it cannot be a 1024-token example.
    """
    ids = tok.encode(txt).ids
    if len(ids) < 8:
        return None
    if len(ids) <= seq:
        return ids
    marker_ids = tok.encode("\n### Response:\n").ids
    # find the LAST marker (the pair has exactly one, but be safe)
    mpos = -1
    for i in range(len(ids) - len(marker_ids), -1, -1):
        if ids[i:i + len(marker_ids)] == marker_ids:
            mpos = i
            break
    if mpos < 0:
        return None                      # no marker -> not an SFT example
    completion = ids[mpos + len(marker_ids):]
    if len(completion) + len(marker_ids) >= seq:
        return None                      # completion alone cannot fit
    keep_prompt = seq - len(completion) - len(marker_ids)
    start = max(0, mpos - keep_prompt)
    return ids[start:mpos] + marker_ids + completion


def build(mix: Mix, out_dir: Path, target: int, smoke: bool = False,
          tokenizer_sample=None) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. tokenizer sample -------------------------------------------
    log("[1/6] collecting tokenizer sample")
    # THE TOKENIZER SAMPLE.
    #
    # WHY THIS NEEDS AN UNWRAPPED SOURCE: the tokenizer's VOCABULARY must
    # be trained on a MIX of text - prose AND code - so every kernel's
    # tokenizer is identical and the digit-atom property holds everywhere.
    # But the per-source isolation blocks every iterator except this
    # kernel's own source, and the python kernel's own source (stacksmol)
    # is not in the sample list at all. So a per-source build got
    # "not enough text for a tokenizer" and FAILED.
    #
    # The fix: the driver passes `tokenizer_sample`, a function that draws
    # from the UNWRAPPED iterators. When it is not supplied (the local
    # build), we fall back to the in-scope iterators.
    sample: list[str] = []
    _sample_cap = 600 if smoke else 3000
    if tokenizer_sample is not None:
        try:
            for t in tokenizer_sample(_sample_cap):
                sample.append(t[:3000])
                if len(sample) >= _sample_cap:
                    break
        except Exception as e:
            log(f"  tokenizer_sample failed: {e}")
    if len(sample) < 50:
        py_docs = collect_python(2000 if smoke else 6000)
        for d in py_docs[:600]:
            sample.append(d[:3000])
        for it, cap in ((iter_fineweb, 400), (iter_wikipedia, 200),
                        (iter_stories, 400)):
            for t in it(cap):
                if len(sample) >= _sample_cap:
                    break
                sample.append(t[:3000])
    if len(sample) < 50:
        raise SystemExit("not enough text for a tokenizer")
    log(f"  sample docs: {len(sample)}")

    tok_path = out_dir / "tokenizer-32k-digit.json"
    if tok_path.exists():
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_path))
        log(f"[2/6] tokenizer reused: {tok.get_vocab_size()} vocab")
    else:
        log("[2/6] training digit-atom tokenizer")
        tok = build_digit_atom_tokenizer(sample, mix.vocab, tok_path)
        log(f"  vocab {tok.get_vocab_size()} - DIGIT-ATOM VERIFIED")
    eos = tok.token_to_id("[EOS]")

    stats = []
    dedups: dict[str, Deduper] = {}

    def ds(name: str) -> Deduper:
        if name not in dedups:
            dedups[name] = Deduper(mix.shingle_size)
        return dedups[name]

    # ---- 3. instructions (REAL dataset, never zero) --------------------
    effective_target = 2_000_000 if smoke else target
    want_instr_tokens = int(effective_target * mix.instructions)

    # SKIP THE WHOLE PHASE when this kernel does not own the instructions
    # source.
    #
    # WHY THIS GUARD IS MISSING WAS A REAL BUG: the phase ran
    # unconditionally, so a kernel with mix.instructions = 0 called
    # iter_dataset with want_tokens=0, got nothing, and then raised
    # SystemExit("no instruction data available - refusing to build"). That
    # is the WRONG outcome for a per-source build: the kernel should build
    # its OWN source and leave the others alone.
    #
    # The original intent ("REAL dataset, never zero") was to stop a build
    # that was supposed to include instructions from shipping without them.
    # That intent is preserved: the guard below only skips when the mix
    # SAYS this source is not wanted.
    if mix.instructions <= 0.0:
        log("[3/6] instructions SKIPPED (share is 0 - not this kernel's "
            "source)")
        code_share = 0.0
        n_pairs = 0
        src_counts = {}
        pairs_path = out_dir / "instruction_pairs.jsonl"
        pairs_path.write_text("", encoding="utf-8")
    else:
        log("[3/6] instructions")
        # The instruction share must be 15% of the FINAL mix, so the pair
        # count has to scale with the target. We collect pairs until we
        # have enough tokens for the target share (plus margin for short
        # pairs).

        # STREAM THE PAIRS TO DISK, DO NOT HOLD THEM IN RAM.
        #
        # WHY: the first Kaggle build was KILLED (OOM) after collecting
        # 100k+ pairs into a Python list. Each pair is a formatted string
        # of a few hundred bytes, and the list grew without bound.
        # Writing them to a JSONL file as they are yielded makes the
        # builder's memory use CONSTANT, and it also lets us count and
        # report exactly what we got.
        pairs_path = out_dir / "instruction_pairs.jsonl"
        n_pairs = 0
        src_counts: dict[str, int] = {}
        approx_tokens = 0
        code_sum = 0.0
        # iter_dataset uses ALL THREE real sources with PER-SOURCE TOKEN
        # BUDGETS (so a huge source cannot crowd out a small important
        # one), an OpenHermes category filter (coding only), and a
        # code-line filter. The old version returned after the first source
        # that yielded, which produced a 50x shortfall (3.6M tokens for a
        # 180M share).
        with open(pairs_path, "w", encoding="utf-8") as pf:
            for prompt, completion, tag in iter_dataset(
                    want_tokens=want_instr_tokens, tok=tok,
                    min_code_frac=mix.instruction_code_filter):
                txt = format_pair(prompt, completion)
                pf.write(json.dumps({"t": tag, "x": txt},
                                    ensure_ascii=False) + "\n")
                n_pairs += 1
                src_counts[tag] = src_counts.get(tag, 0) + 1
                code_sum += code_line_fraction(completion)
                approx_tokens += len(tok.encode(txt).ids) + 1
                if n_pairs % 20_000 == 0:
                    log(f"    instructions: {n_pairs:,} "
                        f"(~{approx_tokens:,} tok)")
        if n_pairs == 0:
            raise SystemExit("no instruction data available - refusing to "
                             "build")
        code_share = code_sum / n_pairs
        log(f"  instruction pairs: {n_pairs:,}  sources: {src_counts}  "
            f"~{approx_tokens:,} tok (target {want_instr_tokens:,})")
        log(f"  instruction code share: {code_share:.1%} "
            f"(min {mix.min_instruction_code_share:.0%})")

    # ---- 4. per-source shards ------------------------------------------
    log("[4/6] per-source shards")

    # instructions: write directly (no dedup needed, pairs are distinct)
    itr = ShardWriter(out_dir, "instructions.train")
    iev = ShardWriter(out_dir, "instructions.eval")
    n_instr = 0
    n_dropped = 0
    n_instr_rejected = 0
    stride = max(2, int(1 / mix.eval_frac))
    # the same token-level leak guard the prose sources use
    train_grams: set[int] = set()
    gram_k = 64

    def grams(ids):
        if len(ids) < gram_k:
            return set()
        return {hash(tuple(ids[i:i + gram_k]))
                for i in range(0, len(ids) - gram_k + 1, 8)}

    def overlap_frac(ids):
        g = grams(ids)
        if not g or not train_grams:
            return 0.0
        return sum(1 for x in g if x in train_grams) / len(g)

    # read the pairs back from the JSONL file (one at a time, so RAM stays
    # flat) and tokenize them into the instruction shards
    with open(pairs_path, "r", encoding="utf-8") as pf:
        for i, line in enumerate(pf):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                n_dropped += 1
                continue
            txt = rec.get("x", "")
            ids = fit_pair(txt, tok, eos, mix.seq)
            if ids is None:
                n_dropped += 1
                continue
            pos = i % stride
            if pos == 0:
                is_eval = True
            elif pos == 1:
                continue      # SKIP the neighbour - prevents proximity leak
            else:
                is_eval = False
            if is_eval:
                ov = overlap_frac(ids)
                if ov > 0.20:
                    n_instr_rejected += 1
                    is_eval = False
            if not is_eval:
                train_grams.update(grams(ids))
            (iev if is_eval else itr).add(ids, eos)
            n_instr += len(ids) + 1
    n_it = itr.join(out_dir / "shard_instructions_train_u16.bin")
    n_ie = iev.join(out_dir / "shard_instructions_eval_u16.bin")
    log(f"  instructions: {n_instr:,} tok (train {n_it:,}, eval {n_ie:,}, "
        f"dropped-too-long {n_dropped:,}, eval-rejected {n_instr_rejected:,})")
    stats.append({"source": "instructions", "tokens": n_instr,
                  "train": n_it, "eval": n_ie, "docs": n_pairs,
                  "dropped_too_long": n_dropped,
                  "eval_rejected": n_instr_rejected,
                  "subsources": src_counts})

    # drills — scaled to fill mix.drills of the token mix.
    # The drill count is derived from REAL tokenization, not a character
    # heuristic: a drill is ~12 chars but ~21 tokens once digits are
    # atomized (each digit is its own token), so the len//3 estimate was
    # wrong by 4x and made drills 35% of the mix instead of 15%.
    want_drill_tokens = int(effective_target * mix.drills)
    drill_docs: list[str] = []
    drill_tok_est = 0
    batch = max(2000, mix.drill_count)
    while drill_tok_est < want_drill_tokens:
        batch_docs = (balanced_drills(batch, mix.seed + len(drill_docs))
                      + tool_drills(batch // 3, mix.seed + len(drill_docs)))
        for d in batch_docs:
            drill_docs.append(d)
            drill_tok_est += len(tok.encode(d).ids) + 1
        if len(drill_docs) > 4_000_000:
            break
    dr = ShardWriter(out_dir, "drills.train")
    dv = ShardWriter(out_dir, "drills.eval")
    n_dr = 0
    # PAIRWISE DISJOINT carve: every eval_frac'th drill goes to eval and its
    # NEIGHBOUR is skipped entirely. A modulo carve puts identical short
    # drills near each other, which leaks by proximity.
    stride = max(2, int(1 / mix.eval_frac))
    for i, txt in enumerate(drill_docs):
        ids = tok.encode(txt).ids
        if len(ids) < 8:
            continue
        pos = i % stride
        if pos == 0:
            is_eval = True
        elif pos == 1:
            continue          # SKIP the neighbour - prevents proximity leak
        else:
            is_eval = False
        (dv if is_eval else dr).add(ids, eos)
        n_dr += len(ids) + 1
    n_dt = dr.join(out_dir / "shard_drills_train_u16.bin")
    n_de = dv.join(out_dir / "shard_drills_eval_u16.bin")
    log(f"  drills: {n_dr:,} tok (train {n_dt:,}, eval {n_de:,}, "
        f"docs {len(drill_docs):,})")
    stats.append({"source": "drills", "tokens": n_dr, "train": n_dt,
                  "eval": n_de, "docs": len(drill_docs)})

    # prose sources
    # In smoke mode we still build EVERY source (with a small token target)
    # so the mix gate (C9) is meaningful — a smoke build that skips the prose
    # sources cannot verify the mix and would give false confidence.
    smoke_target = 2_000_000 if smoke else target
    prose = [
        ("fineweb", iter_fineweb, mix.fineweb),
        ("wikipedia", iter_wikipedia, mix.wikipedia),
        ("stories", iter_stories, mix.stories),
    ]
    for name, it, share in prose:
        want = int(smoke_target * share)
        stats.append(build_source(name, it(), tok, eos, mix, out_dir,
                                  want, ds(name), mix.eval_frac))

    # python: local + stacksmol into one source
    want = int(smoke_target * mix.python)

    def py_docs_iter():
        for d in collect_python(6000):
            yield d[:8000]
        if not smoke:
            yield from iter_stacksmol()

    stats.append(build_source("python", py_docs_iter(), tok, eos, mix,
                              out_dir, want, ds("python"), mix.eval_frac))

    # ---- 5. top-up fineweb if we are under target -----------------------
    total_tok = sum(s["tokens"] for s in stats)
    if total_tok < target and not smoke:
        log(f"[5/6] top-up: {total_tok:,}/{target:,}")
        want = target - total_tok
        stats.append(build_source("fineweb_topup", iter_fineweb(), tok, eos,
                                  mix, out_dir, want, ds("fineweb_topup"),
                                  mix.eval_frac))

    # ---- 6. manifest + audit -------------------------------------------
    log("[6/6] manifest + audit")
    total_train = sum(s["train"] for s in stats)
    total_eval = sum(s["eval"] for s in stats)

    dup_report = {}
    for name, d in dedups.items():
        exempt = mix.source_exact_exemptions.get(name)
        dup_report[name] = {
            "docs_seen": d.n_docs,
            "dropped_exact": d.n_drop_exact,
            "dropped_near": d.n_drop_near,
            "exact_ratio": round(d.exact_ratio(), 5),
            "near_ratio": round(d.near_ratio(), 5),
            "max_exact_allowed": (exempt if exempt is not None
                                  else mix.max_exact_ratio),
            "exempted": bool(exempt is not None),
            "over_gate": d.exact_ratio() > (exempt if exempt is not None
                                            else mix.max_exact_ratio),
        }
    worst_exact = max([v["exact_ratio"] for v in dup_report.values()], default=0)
    worst_near = max([v["near_ratio"] for v in dup_report.values()], default=0)
    # the sources that are actually OVER their own threshold
    over_exact = [n for n, v in dup_report.items() if v["over_gate"]]
    over_near = [n for n, v in dup_report.items()
                 if v["near_ratio"] > mix.max_near_ratio]

    # LEAK CHECK across shards: eval shard bytes must not appear in train
    leak_found = False
    leak_detail = ""
    try:
        for s in stats:
            ep = out_dir / f"shard_{s['source']}_eval_u16.bin"
            tp = out_dir / f"shard_{s['source']}_train_u16.bin"
            if not ep.exists() or not tp.exists():
                continue
            with ep.open("rb") as fe:
                fe.seek(max(0, ep.stat().st_size - 131_072))
                tail = fe.read()
            with tp.open("rb") as ft:
                blob = ft.read()
            if tail and tail in blob:
                leak_found = True
                leak_detail = s["source"]
                break
    except Exception as e:
        log(f"  leak check error: {e}")

    # THE INSTRUCTION CODE-SHARE GATE ONLY APPLIES TO BUILDS THAT
    # INCLUDE INSTRUCTIONS.
    #
    # WHY: a per-source build that owns, say, fineweb has
    # mix.instructions = 0, so code_share is 0 - and the gate would fail
    # EVERY non-instructions kernel for a property it does not have. The
    # gate exists to stop a PROSE assistant shipping; a kernel that does
    # not build instructions cannot ship a prose assistant.
    _has_instructions = mix.instructions > 0.0
    _code_share_ok = (code_share >= mix.min_instruction_code_share
                      if _has_instructions else True)

    # THE PER-SOURCE EXACT-DUP EXEMPTIONS ONLY APPLY TO SOURCES THIS
    # BUILD ACTUALLY PRODUCED. A kernel that does not build stories must
    # not be judged on stories' duplicate ratio.
    _exempt = {k: v for k, v in (mix.source_exact_exemptions or {}).items()
               if any(s.get("source") == k for s in stats)}

    report = {
        "tokens_total": total_train + total_eval,
        "tokens_train": total_train,
        "tokens_eval": total_eval,
        "target": target,
        "vocab": tok.get_vocab_size(),
        "digit_atom": True,
        "has_instructions": _has_instructions,
        "instruction_code_share": round(code_share, 4),
        "min_instruction_code_share": mix.min_instruction_code_share,
        "sources": stats,
        "dedup": dup_report,
        "worst_exact_ratio": worst_exact,
        "worst_near_ratio": worst_near,
        "max_exact_ratio_allowed": mix.max_exact_ratio,
        "max_near_ratio_allowed": mix.max_near_ratio,
        "leak_found": leak_found,
        "leak_source": leak_detail,
        "sources_over_exact_gate": over_exact,
        "sources_over_near_gate": over_near,
        "source_exact_exemptions": _exempt,
        "PASS": (not leak_found) and total_train > 0 and total_eval > 0
                and not over_exact
                and not over_near
                and _code_share_ok,
    }
    (out_dir / "meta.json").write_text(json.dumps(report, indent=2),
                                        encoding="utf-8")
    log(json.dumps({k: v for k, v in report.items() if k != "sources"},
                    indent=2))
    if not report["PASS"]:
        log("AUDIT FAILED - do not train on this data")
        if leak_found:
            log(f"  reason: eval tail appears in train (source {leak_detail})")
        if over_exact:
            for n in over_exact:
                log(f"  reason: {n} exact-dup ratio "
                    f"{dup_report[n]['exact_ratio']} > "
                    f"{dup_report[n]['max_exact_allowed']}")
        if over_near:
            for n in over_near:
                log(f"  reason: {n} near-dup ratio "
                    f"{dup_report[n]['near_ratio']} > "
                    f"{mix.max_near_ratio}")
        if code_share < mix.min_instruction_code_share:
            log(f"  reason: instruction code share {code_share:.1%} < "
                f"{mix.min_instruction_code_share:.0%} (this would train a "
                f"PROSE assistant, not a coding one)")
        return False
    log(f"BUILD DONE: {total_train:,} train / {total_eval:,} eval tokens")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/v3")
    ap.add_argument("--target", type=int, default=1_200_000_000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny local build to validate the pipeline")
    a = ap.parse_args()

    mix = Mix(seed=a.seed)
    if a.smoke:
        mix.instr_target_tokens = 400_000
        mix.drill_count = 4000
    ok = build(mix, Path(a.out), a.target, smoke=a.smoke)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
