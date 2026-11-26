"""SEAT ADDRESS - the learned position-of-digit signal, with its kill switch.

WHAT IT IS
----------
Every digit in a multi-digit number needs to know WHICH PLACE it occupies.
'556' and '565' are the same three characters in a different order, and
without a positional signal the model cannot tell them apart.

So each digit token gets a learned SEAT VECTOR that encodes its index
inside its contiguous digit run:

    '556'  ->  seat 0, seat 1, seat 2
    '565'  ->  seat 0, seat 1, seat 2   (SAME seats, different digits)

The seat vector is added to the token embedding. A single learnable scale
(`seat_scale`, init 1.0) gates the whole thing, so the model can learn to
turn the feature OFF if it does not help.

MEASURED (dfvm v17b)
--------------------
  seat_scale learned to 0.9910 - the model KEPT the seat vectors
  the STRUCTURE class healed: 0 -> 1-2/42 on the arithmetic exam
  non-digit emission 45% -> 10% -> 3.6%

AND WHAT IT DOES NOT FIX
------------------------
dfvm v17b also measured that seats give CONFIDENCE, not CORRECTNESS:
    digit-exact 0.48 ^ 4 chained decisions ^ open-loop collapse
    = ~5% per 4-digit number
So seats alone will NOT make the model do arithmetic. They fix the
STRUCTURE (which digits go where). Arithmetic competence comes from the
balanced drill corpus and, later, the tool contract.

THE KILL SWITCH
---------------
`seat_scale = 0` must make the module bit-identical to having no seat at
all. `seat_kill_switch()` asserts exactly that.

TWO DEVICE NOTES (both learned the hard way)
--------------------------------------------
1. The `digit_mask` is a REGISTERED BUFFER. Assigning a plain CPU tensor
   to it replaces it on the CPU, so after `.cuda()` the module has GPU
   parameters and a CPU buffer - and DataParallel refuses to run it:
       RuntimeError: module must have its parameters and buffers on
       device cuda:0 (device_ids[0]) but found one of them on device: cpu
   So `set_digit_ids` puts the mask on the module's device.

2. Under DataParallel the batch splits across GPUs, so the ids arrive on
   cuda:1 while the seat table lives on cuda:0. The seat lookup must use
   the SEAT TABLE's device:
       RuntimeError: Expected all tensors to be on the same device, but
       got index is on cuda:1, different from other tensors on cuda:0
"""
from __future__ import annotations

import torch
import torch.nn as nn

MAX_SEATS = 12


class SeatAddress(nn.Module):
    """Learned seat vectors for digit tokens."""

    def __init__(self, d_model: int, n_seats: int = MAX_SEATS):
        super().__init__()
        self.n_seats = n_seats
        self.seats = nn.Embedding(n_seats, d_model)
        nn.init.normal_(self.seats.weight, std=0.02)
        # the single global gate: init 1.0, learnable
        self.seat_scale = nn.Parameter(torch.ones(1))
        self.register_buffer("digit_mask", torch.zeros(0, dtype=torch.bool),
                             persistent=False)

    def set_digit_ids(self, ids: list[int], vocab_size: int | None = None) -> None:
        """Tell the module which token ids are single digits.

        The mask MUST cover the whole vocabulary, not just up to the
        highest digit id - the lookup `digit_mask[ids]` is done with EVERY
        token id in the batch, and a mask sized to `max(digit_id)+1` goes
        out of bounds on any token above that.

        The mask must also be on the MODULE's device (see the module
        docstring).
        """
        if vocab_size is None:
            vocab_size = max(ids) + 1 if ids else 1
        m = torch.zeros(vocab_size, dtype=torch.bool)
        for i in ids:
            if i < vocab_size:
                m[i] = True
        self.digit_mask = m.to(self.seats.weight.device)

    def _digit_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """Which positions are digits? Safe against any token id."""
        dm = self.digit_mask.to(ids.device)
        if dm.numel() == 0:
            return torch.zeros_like(ids, dtype=torch.bool)
        return dm[ids.clamp(max=dm.numel() - 1)]

    def seat_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """For each position, the seat index inside its digit run.

        A digit that follows a non-digit starts a new run (seat 0).
        A digit that follows a digit continues the run (seat + 1).
        A non-digit gets seat 0 (the seat vector is masked out for it).
        """
        B, T = ids.shape
        is_digit = self._digit_lookup(ids)
        prev_digit = torch.zeros_like(is_digit)
        prev_digit[:, 1:] = is_digit[:, :-1]
        seats = torch.zeros_like(ids)
        run = torch.zeros(B, dtype=torch.long, device=ids.device)
        for t in range(T):
            run = torch.where(prev_digit[:, t], run + 1, torch.zeros_like(run))
            seats[:, t] = torch.where(is_digit[:, t], run,
                                      torch.zeros_like(run))
        return seats.clamp(max=self.n_seats - 1)

    def forward(self, emb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Add the seat signal to the embeddings.

        emb: (B, T, D) token embeddings
        ids: (B, T) the SAME token ids that produced emb
        -> (B, T, D)
        """
        if self.digit_mask.numel() == 0:
            return emb
        # the seat table's device - NOT the ids' device (DataParallel)
        w_dev = self.seats.weight.device
        emb_dev = emb.device
        seats = self.seat_ids(ids)
        dm = self._digit_lookup(ids)
        seat_emb = self.seats(seats.to(w_dev))
        add = seat_emb * dm.unsqueeze(-1).to(seat_emb.dtype).to(w_dev)
        add = add * self.seat_scale.to(w_dev)
        return emb + add.to(emb_dev)


def seat_kill_switch(seat: SeatAddress, emb: torch.Tensor,
                     ids: torch.Tensor) -> dict:
    """The kill switch: seat_scale = 0 must be BIT-IDENTICAL to no-seat.

    We compare the module's output with seat_scale = 0 against the same
    module with the seat contribution removed entirely. They must match
    to the last bit.
    """
    was = seat.seat_scale.item()
    with torch.no_grad():
        seat.seat_scale.zero_()
        a = seat(emb, ids)
        orig = seat.forward
        seat.forward = lambda e, _i: e
        b = seat(emb, ids)
        seat.forward = orig
        seat.seat_scale.fill_(was)
    d = (a - b).abs().max().item()
    return {"PASS": d == 0.0, "max_diff": d,
            "note": "seat_scale=0 must be bit-identical to no-seat"}


def digits_in_vocab(tokenizer) -> list[int]:
    """Which token ids are single digits?"""
    out = []
    for token, tid in tokenizer.get_vocab().items():
        plain = token.replace("▁", " ").replace("Ċ", "\n")
        if len(plain) == 1 and plain.isdigit():
            out.append(tid)
    return sorted(out)
