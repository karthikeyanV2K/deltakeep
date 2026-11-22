"""TRAIN dataset v3: per-source shard loader.

WHY THIS EXISTS
---------------
Corpus v3 is built as PER-SOURCE SHARDS (one `shard_<name>_train_u16.bin`
per source) instead of one blob. That makes the mix EXACT and lets a source
be re-weighted without rebuilding the others. But it means the loader has to
do the mixing that the old single-file loader got for free.

HOW THE MIX IS ENFORCED
------------------------
Two mechanisms, and they must agree:

  1. TOKEN SHARE: the loader picks a source with probability proportional to
     its token count in the corpus. So if fineweb is 40% of the tokens, it
     is 40% of the training windows. This is the mix that the corpus gate
     (C9) verifies.

  2. TARGET SHARE: an optional per-source weight overrides (1), so we can
     up-weight the instructions shard for SFT without rebuilding anything.

  The default is (1) — the corpus's own proportions. That is the honest
  choice: the training mix matches the corpus mix, so the validation
  numbers are comparable.

WINDOW SAMPLING
---------------
Each source is a u16 mmap. A window is `seq+1` contiguous tokens, so we can
train on next-token prediction with `x = ids[:-1], y = ids[1:]`.

Sequential vs random: the OLD loader walked sequentially through the file
(`self.pos += seq`), which means it saw the corpus in order. The corpus v3
shards are NOT globally shuffled (each source is in its own file), so
sequential walking would train on one source for a long stretch. We sample
RANDOM offsets within the selected source instead. This is the same
correction v2-SHUFFLE made on the blob.

A random offset can cross a document boundary. That is fine for LM training
(the EOS token teaches the boundary), and it is what makes the per-source
sampling unbiased.

THE EVAL SPLIT
--------------
Eval shards are separate files and are NEVER mixed into training. The
per-source eval stream lets us report per-domain losses, which is the cure
for dfvm v12 (blended loss 0.518 looked great; books were 3.82).

Run:
    py -3.13 train/dataset.py --check X:/Ai/Temp/deltakeep/data/v3_smoke
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

SEQ = 1024
VOCAB_SIZE = 32000

ROOT = os.environ.get("XAI_ROOT", "X:/Ai")
CORPUS_DIR = Path(os.environ.get("XAI_CORPUS", ROOT + "/data/v3"))

# the corpus v3 mix spec (must match data/build_v3.py Mix)
DEFAULT_SHARES = {
    "fineweb": 0.40,
    "python": 0.10,
    "wikipedia": 0.10,
    "instructions": 0.15,
    "stories": 0.10,
    "drills": 0.15,
}


class Source:
    """One shard file, mmap-ed. O(1) memory regardless of file size."""

    def __init__(self, path: Path, seq: int = SEQ):
        self.path = Path(path)
        self.seq = seq
        # shard_<source>_<split>_u16.bin  ->  <source>
        stem = self.path.stem
        if stem.startswith("shard_"):
            stem = stem[len("shard_"):]
        for suffix in ("_train_u16", "_eval_u16"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
        self.name = stem
        self.arr = np.memmap(str(self.path), dtype=np.uint16, mode="r")
        self.n = len(self.arr)

    @property
    def ok(self) -> bool:
        return self.n > self.seq + 1

    def window(self, rng: random.Random) -> np.ndarray:
        s = rng.randrange(0, self.n - self.seq - 1)
        return np.asarray(self.arr[s:s + self.seq + 1], dtype=np.int64)

    def __repr__(self) -> str:
        return f"Source({self.name}, {self.n:,} tok)"


class ShardCorpus:
    """The v3 corpus: many per-source shards, sampled by share."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR,
                 shares: dict | None = None,
                 split: str = "train"):
        self.dir = Path(corpus_dir)
        self.split = split
        self.sources: list[Source] = []
        for p in sorted(self.dir.glob(f"shard_*_{split}_u16.bin")):
            s = Source(p)
            if s.ok:
                self.sources.append(s)

        if not self.sources:
            raise FileNotFoundError(
                f"no shard_*_{split}_u16.bin under {self.dir}")

        # token counts decide the default mix
        self.token_counts = {s.name: s.n for s in self.sources}
        total = sum(self.token_counts.values())

        # explicit shares override; otherwise use the corpus's own proportions
        if shares:
            self.shares = {k: v for k, v in shares.items()
                           if k in self.token_counts}
            # renormalise over the sources we actually have
            ssum = sum(self.shares.values()) or 1.0
            self.shares = {k: v / ssum for k, v in self.shares.items()}
        else:
            self.shares = {k: v / total for k, v in self.token_counts.items()}

        # sampling order: sorted by share desc so the biggest are first
        # (deterministic, and the RNG picks by cumulative weight)
        self._names = sorted(self.shares, key=lambda k: -self.shares[k])
        self._cum = []
        acc = 0.0
        for n in self._names:
            acc += self.shares[n]
            self._cum.append(acc)
        self._by_name = {s.name: s for s in self.sources}

    # ---- the mix report (this is what the corpus gate checks) ----------
    def mix_report(self) -> dict:
        return {
            "corpus_dir": str(self.dir),
            "split": self.split,
            "sources": {n: {"tokens": self.token_counts[n],
                            "share": round(self.shares.get(n, 0.0), 4)}
                        for n in self._names},
            "total_tokens": sum(self.token_counts.values()),
        }

    def _pick(self, rng: random.Random) -> Source:
        r = rng.random()
        for i, c in enumerate(self._cum):
            if r <= c:
                return self._by_name[self._names[i]]
        return self._by_name[self._names[-1]]

    def next_batch(self, batch: int, rng: random.Random | None = None):
        """Returns (x, y) as int64 numpy arrays of shape (batch, seq)."""
        rng = rng or random
        xs = []
        for _ in range(batch):
            src = self._pick(rng)
            xs.append(src.window(rng))
        arr = np.stack(xs)
        return arr[:, :-1], arr[:, 1:]

    def next_mixed(self, batch: int, instruction_frac: float = 0.0,
                   rng: random.Random | None = None):
        """A batch with an explicit instruction fraction (for SFT).

        instruction_frac=0.0 -> the corpus's own mix.
        instruction_frac=0.5 -> half the windows come from the instructions
                                shard, half from the corpus mix (excluding
                                instructions).
        """
        rng = rng or random
        if instruction_frac <= 0:
            return self.next_batch(batch, rng)
        has_instr = "instructions" in self._by_name
        if not has_instr:
            return self.next_batch(batch, rng)
        n_instr = int(batch * instruction_frac)
        n_rest = batch - n_instr
        xs = []
        instr = self._by_name["instructions"]
        for _ in range(n_instr):
            xs.append(instr.window(rng))
        for _ in range(n_rest):
            xs.append(self._pick(rng).window(rng))
        arr = np.stack(xs)
        return arr[:, :-1], arr[:, 1:]


class EvalStream:
    """Held-out eval from the v3 eval shards.

    Per-source so we can report per-domain losses — the cure for dfvm v12
    where a blended number hid a books loss of 3.82 behind a 0.518 average.
    """

    def __init__(self, corpus_dir: Path = CORPUS_DIR, seq: int = SEQ,
                 split: str = "eval"):
        self.dir = Path(corpus_dir)
        self.seq = seq
        self.sources: list[Source] = []
        for p in sorted(self.dir.glob(f"shard_*_{split}_u16.bin")):
            s = Source(p)
            if s.ok:
                self.sources.append(s)
        self._pos = {s.name: 0 for s in self.sources}

    def batches(self, n_batches: int = 5, source: str | None = None):
        """Yield (x, y). If source is given, only that source."""
        pool = [s for s in self.sources
                if source is None or s.name == source]
        if not pool:
            return
        for i in range(n_batches):
            s = pool[i % len(pool)]
            p = self._pos[s.name]
            if p + self.seq + 1 > s.n:
                p = 0
            chunk = np.asarray(s.arr[p:p + self.seq + 1], dtype=np.int64)
            self._pos[s.name] = p + self.seq
            yield chunk[:-1], chunk[1:]

    def per_source_loss(self, model, loss_fn, device, n_batches: int = 3,
                        amp_dtype=None):
        """Per-source held-out loss. The metric that beats blending."""
        import torch
        out = {}
        model.eval()
        for s in self.sources:
            tot, n = 0.0, 0
            for x, y in self.batches(n_batches, source=s.name):
                xt = torch.from_numpy(x).to(device).unsqueeze(0)
                yt = torch.from_numpy(y).to(device).unsqueeze(0)
                with torch.no_grad():
                    if amp_dtype is not None:
                        with torch.autocast(device, amp_dtype):
                            logits = model(xt)
                    else:
                        logits = model(xt)
                    l = loss_fn(logits.reshape(-1, logits.shape[-1]).float(),
                                yt.reshape(-1))
                tot += l.item()
                n += 1
            if n:
                out[s.name] = round(tot / n, 4)
        model.train()
        return out


# --------------------------------------------------------------------------
# LEGACY: the old single-file loader, kept so the v2 corpus still trains
# --------------------------------------------------------------------------

class MmapBatch:
    """Sequential windows from ONE u16 file (the v2 corpus layout)."""

    def __init__(self, path=None, seq=SEQ, batch=2):
        if path is None:
            path = Path(ROOT + "/data/mmap/train_u16.bin")
        self.np = np
        self.arr = (np.memmap(str(path), dtype=np.uint16, mode="r")
                    if Path(path).exists() else None)
        self.seq = seq
        self.batch = batch
        self.pos = 0

    def next(self):
        if self.arr is None:
            import torch
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq),
                              dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        n = len(self.arr)
        if n < self.seq + 1:
            import torch
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq),
                              dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        xs = []
        for _ in range(self.batch):
            s = self.pos % (n - self.seq - 1)
            chunk = self.np.array(self.arr[s:s + self.seq + 1],
                                  dtype=self.np.int64)
            xs.append(chunk)
            self.pos += self.seq
            if self.pos >= n - self.seq - 1:
                self.pos = 0
        import torch
        arr = torch.tensor(self.np.stack(xs), dtype=torch.long)
        return arr[:, :-1], arr[:, 1:]


# --------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------

def _self_check(corpus_dir: Path) -> None:
    c = ShardCorpus(corpus_dir)
    print(json.dumps(c.mix_report(), indent=2))
    import random as _r
    rng = _r.Random(0)
    x, y = c.next_batch(4, rng)
    print(f"batch x={x.shape} y={y.shape} dtype={x.dtype}")
    assert x.shape == (4, SEQ)
    assert y.shape == (4, SEQ)
    assert (y[:, :-1] == x[:, 1:]).all(), "y must be x shifted by 1"
    print("shift check: OK (y == x shifted by 1)")

    ev = EvalStream(corpus_dir)
    print(f"eval sources: {[s.name for s in ev.sources]}")
    got = list(ev.batches(3))
    print(f"eval batches: {len(got)}  first x={got[0][0].shape}")

    # the mix must match the corpus's own token proportions
    total = sum(c.token_counts.values())
    for name, cnt in c.token_counts.items():
        actual = cnt / total
        stated = c.shares[name]
        assert abs(actual - stated) < 1e-6, f"{name}: {actual} vs {stated}"
    print("mix check: OK (shares == token proportions)")

    # sampling must respect the shares over many draws
    counts = {}
    rng2 = _r.Random(1)
    for _ in range(4000):
        s = c._pick(rng2)
        counts[s.name] = counts.get(s.name, 0) + 1
    print("sampled mix:", {k: round(v / 4000, 4) for k, v in sorted(counts.items())})
    print("declared mix:", {k: round(v, 4) for k, v in sorted(c.shares.items())})


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        d = sys.argv[sys.argv.index("--check") + 1]
        _self_check(Path(d))
    else:
        _self_check(CORPUS_DIR)
