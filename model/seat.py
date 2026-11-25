"""SEAT ADDRESS — the learned position-of-digit fix, ported from dfvm v17b.

WHAT IT IS
----------
Every digit in a multi-digit number needs to know WHICH PLACE it occupies.
'556' and '565' are the same three characters in different orders; a model
that sees only '5','5','6' cannot tell them apart without a positional
signal. So we give each digit token a learned SEAT VECTOR that encodes its
index inside its contiguous digit run:

    '556'  ->  seat 0, seat 1, seat 2
    '565'  ->  seat 0, seat 1, seat 2   (SAME seats, different digits)

The seat vector is added to the token embedding. A single learnable scale
(`seat_scale`, init 1.0) gates the whole thing, so the model can learn to
turn the feature OFF if it does not help.

WHY THIS IS IN THE PLAN
-----------------------
dfvm v17b MEASURED this working:
  - seat_scale learned to 0.9910 (the model KEPT the seat vectors)
  - the STRUCTURE class healed: 0 -> 1-2/42 on the arithmetic exam
  - non-digit emission 45% -> 10% -> 3.6% (the model stopped emitting
    non-digits where digits were expected)
And dfvm v17a measured digit atomization alone doubling digit identity
(31.1% -> 53.1%).

We already have the digit-atom tokenizer. This adds the seat.

THE KILL SWITCH
---------------
`seat_scale = 0` must make the model bit-identical to the pre-seat model.
That is asserted by `verify_off_parity()`. Same discipline as dfvm's
`load_gate`: the feature must be able to be switched OFF, and it must be
possible to PROVE it is off.

WHAT IT DOES NOT FIX
--------------------
dfvm v17b also measured that seats give CONFIDENCE, not CORRECTNESS:
    digit-exact 0.48 ^ 4 chained decisions ^ open-loop collapse
    = ~5% per 4-digit number
So seats alone will NOT make the model do arithmetic. They fix the
STRUCTURE (which digits go where). The arithmetic competence comes from
the balanced drill corpus (dfvm A2: 17/42 -> 25/42) and, later, the tool
contract.

Arm 4 of the plan measures this module in OUR code, at no extra wall clock.

Run:
    py -3.13 model/seat.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

# the maximum number of seats we model (a 10-digit number)
MAX_SEATS = 12


class SeatAddress(nn.Module):
    """Learned seat vectors for digit tokens.

    The seat is the index of a digit inside its contiguous digit-run. We
    compute it from the TOKEN IDS at the batch level (the tokenizer's digit
    atoms are single characters, so a digit-run is a run of digit tokens),
    and add a learned vector per seat to the embedding.

    IMPORTANT: the seat must be computed from the INPUT IDS, not from the
    embeddings, because the embedding is exactly what we are modifying.
    """

    def __init__(self, d_model: int, n_seats: int = MAX_SEATS):
        super().__init__()
        self.n_seats = n_seats
        self.seats = nn.Embedding(n_seats, d_model)
        nn.init.normal_(self.seats.weight, std=0.02)
        # the single global gate: init 1.0, learnable
        self.seat_scale = nn.Parameter(torch.ones(1))
        # which token ids are digits? The digit-atom tokenizer makes single
        # digit characters their own tokens, so we can detect them from the
        # vocab. This is set by set_digit_ids().
        self.register_buffer("digit_mask", torch.zeros(0, dtype=torch.bool),
                             persistent=False)

    def set_digit_ids(self, ids: list[int], vocab_size: int | None = None) -> None:
        """Tell the module which token ids are single digits.

        The mask MUST cover the whole vocabulary, not just up to the highest
        digit id: the lookup `digit_mask[ids]` is done with EVERY token id
        in the batch, and a mask sized to `max(digit_id)+1` goes out of
        bounds on any token above that. (This was the first thing the
        verifier caught.)

        THE MASK MUST BE ON THE SAME DEVICE AS THE MODULE. Assigning a
        plain CPU tensor to a registered buffer REPLACES it on the CPU,
        so after `.cuda()` the seat module's parameters are on the GPU
        and its buffer is on the CPU. DataParallel then refuses:
            RuntimeError: module must have its parameters and buffers on
            device cuda:0 (device_ids[0]) but found one of them on
            device: cpu
        That is what killed ARM 4 on its first run.
        """
        if vocab_size is None:
            vocab_size = max(ids) + 1 if ids else 1
        m = torch.zeros(vocab_size, dtype=torch.bool)
        for i in ids:
            if i < vocab_size:
                m[i] = True
        # put it on whatever device the module's parameters are on
        dev = self.seats.weight.device
        self.digit_mask = m.to(dev)

    def _digit_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Which positions are digits? Safe against any token id.

        The mask is sized to the vocab the tokenizer produced, but a caller
        can pass ids from a DIFFERENT tokenizer (the smoke corpus has 24,020
        tokens while the model expects 32,000). Clamping the index keeps the
        lookup safe; an out-of-range id simply is not a digit.
        """
        dm = self.digit_mask.to(ids.device)
        if dm.numel() == 0:
            return torch.zeros_like(ids, dtype=torch.bool)
        safe = ids.clamp(max=dm.numel() - 1)
        return dm[safe]

    def seat_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """For each position, the seat index inside its digit run.

        A digit that follows a non-digit starts a new run (seat 0).
        A digit that follows a digit continues the run (seat + 1).
        A non-digit gets seat 0 (the seat vector is masked out for it).

        ids: (B, T) int64 -> seats (B, T) int64
        """
        B, T = ids.shape
        is_digit = self._digit_lookup(ids)              # (B, T) bool
        # a digit continues the previous run if the PREVIOUS token was a digit
        prev_digit = torch.zeros_like(is_digit)
        prev_digit[:, 1:] = is_digit[:, :-1]
        # seat = cumulative count of consecutive digits ending at this position
        seats = torch.zeros_like(ids)
        run = torch.zeros(B, dtype=torch.long, device=ids.device)
        for t in range(T):
            d = is_digit[:, t]
            cont = prev_digit[:, t]
            run = torch.where(cont, run + 1, torch.zeros_like(run))
            seats[:, t] = torch.where(d, run, torch.zeros_like(run))
        # clamp to the seat table size
        return seats.clamp(max=self.n_seats - 1)

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Add the seat signal to the embeddings.

        emb: (B, T, D) token embeddings
        ids: (B, T) the SAME token ids that produced emb
        -> (B, T, D)

        THE DEVICE: under DataParallel, `ids` may be on cuda:1 while the
        seat table is on cuda:0 (or the reverse). The seat lookup MUST
        use the seat table's device, or the embedding lookup crashes:
            RuntimeError: Expected all tensors to be on the same device,
            but got index is on cuda:1, different from other tensors on
            cuda:0
        So we move the seat indices to the seat table's device, and the
        result back to the embedding's device.
        """
        if self.digit_mask.numel() == 0:
            return emb
        # the seat table's device - NOT the ids' device
        w_dev = self.seats.weight.device
        emb_dev = emb.device
        seats = self.seat_ids(ids)                       # (B, T)
        dm = self._digit_lookup(ids)                     # (B, T) bool
        seat_emb = self.seats(seats.to(w_dev))           # (B, T, D)
        # only digits get the seat signal
        add = seat_emb * dm.unsqueeze(-1).to(seat_emb.dtype).to(w_dev)
        add = add * self.seat_scale.to(w_dev)
        return emb + add.to(emb_dev)


def digits_in_vocab(tokenizer) -> list[int]:
    """Which token ids are single digits?

    With the digit-atom tokenizer, each digit character is its own token,
    so a token whose text is exactly one digit character is a digit atom.
    """
    out = []
    for token, tid in tokenizer.get_vocab().items():
        plain = token.replace("\u0120", " ").replace("\u010a", "\n")
        if len(plain) == 1 and plain.isdigit():
            out.append(tid)
    return sorted(out)


def verify_off_parity(model, ids: torch.Tensor) -> dict:
    """The kill switch: seat_scale = 0 must be bit-identical to no-seat.

    We compare the model's logits with the seat module enabled at
    seat_scale = 0 against the same model with the seat contribution
    removed entirely. They must match to the last bit.
    """
    seat = getattr(model, "seat", None)
    if seat is None:
        return {"PASS": False, "reason": "model has no seat module"}
    was = seat.seat_scale.item()
    with torch.no_grad():
        seat.seat_scale.zero_()
        a = model(ids)[0]
        # the reference: no seat contribution at all
        orig = seat.forward
        seat.forward = lambda emb, _ids: emb
        b = model(ids)[0]
        seat.forward = orig
        seat.seat_scale.fill_(was)
    d = (a - b).abs().max().item()
    return {"PASS": d == 0.0, "max_diff": d,
            "note": "seat_scale=0 must be bit-identical to no-seat"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="verify the kill switch on a real model")
    ap.add_argument("--model", default="", help="XAI_MODEL config (305m etc)")
    ap.add_argument("--tokenizer", default="data/v3_smoke/tokenizer-32k-digit.json")
    a = ap.parse_args()

    if a.model:
        os.environ["XAI_MODEL"] = a.model
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))

    if not a.verify:
        print(__doc__)
        return

    from model import DeltaKeepHybrid
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)
    d_ids = digits_in_vocab(tok)
    print(f"digit atoms in vocab: {len(d_ids)} -> {d_ids}")
    if not d_ids:
        raise SystemExit("no digit atoms in the vocab - the digit-atom "
                         "tokenizer is not in use, so seats would be a no-op")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = DeltaKeepHybrid(seat=True).to(dev).eval()
    m.seat.set_digit_ids(d_ids, vocab_size=tok.get_vocab_size())

    ids = torch.randint(0, 32000, (2, 256), device=dev)
    # force a real digit run into the batch so the seat path is exercised
    run = (d_ids * 8)[:64]
    ids[0, :64] = torch.tensor(run, device=ids.device)

    with torch.no_grad():
        seats = m.seat.seat_ids(ids)
    row0 = seats[0, :24].tolist()
    print(f"seat ids for a digit run: {row0}")
    print(f"  (a digit run increments: 0,1,2,...; non-digits get 0)")

    # the seat must actually change the logits when enabled
    with torch.no_grad():
        on = m(ids)[0]
        m.seat.seat_scale.zero_()
        off = m(ids)[0]
        m.seat.seat_scale.fill_(1.0)
    d_on_off = (on - off).abs().max().item()
    print(f"  logits differ with seat on vs off: {d_on_off:.6f}")
    if d_on_off == 0.0:
        raise SystemExit("SEAT HAS NO EFFECT - the module is not wired in")

    r = verify_off_parity(m, ids)
    print(json.dumps(r, indent=2))
    if not r["PASS"]:
        raise SystemExit("KILL SWITCH FAILED: seat_scale=0 is not identical "
                         "to no-seat. The feature cannot be safely disabled.")
    print("KILL SWITCH PASS: seat_scale=0 is bit-identical to no-seat")


if __name__ == "__main__":
    main()
