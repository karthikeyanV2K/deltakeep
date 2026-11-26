"""The mix-preserving token budget.

THE PROBLEM
-----------
A corpus is 1.28B tokens. One arm in one 30h GPU account sees 178M. So
the corpus is 7.2x too big to consume in one pass.

The corpus's value is its MIX, not its length. A 178M-token sample drawn
per-source to the exact same shares has the same per-domain learning
signal as the 1.28B blob, at 1/7 the cost.

THE RULE
--------
For each source, take a budget of tokens equal to its spec share of the
total. If a source cannot fill its share, redistribute the shortfall to
the others - CAPPED, because an uncapped redistribution changes the mix
(which is the thing we are trying to preserve).

THE CAP MATTERS
---------------
The uncapped version pushed fineweb to 46.8% against a 40% spec when the
drills source was starved. That is a mix change dressed up as a fix. So
no source may exceed its spec share by more than REDIST_TOL (25%
relative).
"""
from __future__ import annotations

import random
from typing import Mapping

SEQ = 1024
TOK_PER_STEP = 32_768

# the DeltaKeep OMEGA mix
MIX_SPEC: dict[str, float] = {
    "fineweb": 0.40,
    "python": 0.10,
    "wikipedia": 0.10,
    "instructions": 0.15,
    "stories": 0.10,
    "drills": 0.15,
}

# how much extra a source may absorb when another is short
REDIST_TOL = 0.25


def redistribute_shortfall(available: Mapping[str, int],
                           spec: Mapping[str, float] | None = None,
                           total_tokens: int | None = None,
                           tol: float = REDIST_TOL) -> dict[str, int]:
    """The per-source budget, preserving the mix as far as possible.

    available: the tokens each source actually has
    spec:      the target shares (defaults to MIX_SPEC)
    total_tokens: the budget to place (defaults to everything available)

    Returns: the token budget per source.
    """
    spec = dict(spec or MIX_SPEC)
    names = [n for n in spec if n in available]
    if not names:
        return {}

    if total_tokens is None:
        total_tokens = min(int(available[n] for n in names),
                           int(sum(spec[n] for n in names) *
                               max(available[n] / max(1, sum(available.values()))
                                   for n in names)))
    # the total we can actually place
    total_tokens = min(total_tokens, sum(available[n] for n in names))

    target_seqs = total_tokens // SEQ
    alloc = {n: 0 for n in names}
    room = {n: available[n] // SEQ for n in names}
    cap = {n: int(target_seqs * spec[n] * (1 + tol)) for n in names}

    # step 1: each source's proportional share, clamped to availability
    for n in names:
        alloc[n] = min(int(target_seqs * spec[n]), room[n])
        room[n] -= alloc[n]
    leftover = target_seqs - sum(alloc.values())

    # step 2: redistribute the leftover, capped
    for _ in range(12):
        if leftover <= 0:
            break
        elig = {n for n in names if room[n] > 0 and cap[n] - alloc[n] > 0}
        if not elig:
            break
        wsum = sum(spec[n] for n in elig) or 1.0
        placed = 0
        give = {}
        for n in elig:
            want = int(leftover * spec[n] / wsum)
            take = min(want, room[n], cap[n] - alloc[n])
            give[n] = take
            placed += take
        if placed == 0:
            break
        for n, take in give.items():
            alloc[n] += take
            room[n] -= take
        leftover -= placed

    return {n: alloc[n] * SEQ for n in names}


def mix_preserving_budget(available: Mapping[str, int],
                          total_tokens: int = 178_416_000,
                          spec: Mapping[str, float] | None = None,
                          tol: float = REDIST_TOL) -> dict:
    """The budget plan, with everything reported.

    Returns a dict with the per-source budgets, the achieved mix, and
    whether the mix stayed inside the tolerance.
    """
    spec = dict(spec or MIX_SPEC)
    budget = redistribute_shortfall(available, spec, total_tokens, tol)
    placed = sum(budget.values())
    out = {"budget": budget, "placed": placed,
           "requested": total_tokens,
           "shortfall": max(0, total_tokens - placed)}
    mix = {}
    for n, t in budget.items():
        mix[n] = t / placed if placed else 0.0
    out["mix"] = mix
    out["mix_ok"] = all(
        abs(mix[n] - spec[n]) <= tol * spec[n] + 1e-9
        for n in mix)
    out["steps"] = placed // TOK_PER_STEP
    return out


class BudgetedCorpus:
    """A loader that draws from the mix, with a per-source random offset.

    Each source contributes a CONTIGUOUS PREFIX of its shard, starting at
    a per-source random OFFSET - so different seeds see DIFFERENT bytes.
    (If they saw identical bytes, the seed comparison would measure
    nothing.)

    Within a source, windows advance sequentially, so the model sees
    coherent stretches of prose / code rather than scattered fragments.
    """

    def __init__(self, corpus_dir, plan: Mapping[str, int], seed: int,
                 seq: int = SEQ):
        import numpy as np
        from pathlib import Path
        self.dir = Path(corpus_dir)
        self.seq = seq
        self.rng = random.Random(seed)
        self.shares: dict[str, int] = {}
        self.arrs: dict[str, object] = {}
        self.starts: dict[str, int] = {}
        self.pos: dict[str, int] = {}
        for name, n_tok in plan.items():
            p = self.dir / f"shard_{name}_train_u16.bin"
            if not p.exists():
                continue
            arr = np.memmap(str(p), dtype=np.uint16, mode="r")
            n_seq = n_tok // seq
            if n_seq <= 0:
                continue
            max_start = max(0, len(arr) - n_seq * seq)
            start = self.rng.randrange(0, max_start + 1) if max_start else 0
            self.arrs[name] = arr
            self.starts[name] = start
            self.pos[name] = 0
            self.shares[name] = n_tok
        total = sum(self.shares.values()) or 1
        self.probs = {k: v / total for k, v in self.shares.items()}
        self.names = sorted(self.shares, key=lambda k: -self.shares[k])
        self._cum = []
        acc = 0.0
        for n in self.names:
            acc += self.probs[n]
            self._cum.append(acc)

    def _pick(self) -> str:
        r = self.rng.random()
        for i, c in enumerate(self._cum):
            if r <= c:
                return self.names[i]
        return self.names[-1]

    def next_batch(self, batch: int):
        """Returns (x, y) int64 arrays of shape (batch, seq)."""
        import numpy as np
        xs = []
        for _ in range(batch):
            name = self._pick()
            arr = self.arrs[name]
            n_seq = self.shares[name] // self.seq
            p = self.pos[name]
            if p >= n_seq:
                p = 0
            s = self.starts[name] + p * self.seq
            chunk = np.asarray(arr[s:s + self.seq + 1], dtype=np.int64)
            self.pos[name] = p + 1
            if len(chunk) < self.seq + 1:
                chunk = np.concatenate([
                    chunk, np.asarray(arr[:self.seq + 1 - len(chunk)],
                                      dtype=np.int64)])
            xs.append(chunk)
        arr = np.stack(xs)
        return arr[:, :-1], arr[:, 1:]
