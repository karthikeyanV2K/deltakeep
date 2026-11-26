"""deltakeep - a small, honest Python package for the DeltaKeep OMEGA stack.

WHAT THIS PACKAGE IS
---------------------
The pieces of DeltaKeep OMEGA that are worth having OUTSIDE this repo:

  - the digit-atom tokenizer rules (why every digit is its own token, and
    how to build one)
  - the seat-address module (the learned position-of-digit signal, with
    its kill switch)
  - the mix-preserving token budget (how to sample a corpus without
    destroying its mix)
  - the completion-only SFT mask (the thing that makes SFT teach
    ANSWERS instead of more instructions)
  - the 7-gate numerical validator (the pre-flight check)

WHAT IT IS NOT
--------------
It is not the training loop (that needs 2xT4 and lives in train/), and it
does not download anything. It is the library layer.

INSTALL
-------
    pip install git+https://github.com/karthikeyanV2K/deltakeep.git

Or, for Google Colab:
    !pip install git+https://github.com/karthikeyanV2K/deltakeep.git

QUICK START
-----------
    from deltakeep import (digit_atom_tokenizer, SeatAddress,
                            mix_preserving_budget, completion_mask,
                            validate_model)

    # a tokenizer where every digit is its own token
    tok = digit_atom_tokenizer(["the year 1962 was important",
                                "x = 556 + 565",
                                "12 + 34 = 46"])

    # the seat-address module, with its kill switch
    import torch
    seat = SeatAddress(d_model=256)
    seat.set_digit_ids(digit_atom_ids(tok), vocab_size=tok.get_vocab_size())
    emb = torch.randn(1, 8, 256)
    ids = tok.encode("556 + 565").ids
    out = seat(emb, torch.tensor([ids]))
    assert (out == emb).all()          # seat_scale = 0 -> identical
    seat.seat_scale.data.fill_(1.0)
    out = seat(emb, torch.tensor([ids]))
    assert not (out == emb).all()      # the seat DOES something

LICENSE
-------
MIT. See LICENSE.
"""
from __future__ import annotations

__version__ = "0.1.0"
__author__ = "karthikeyanV2K"

from .tokenizer import (digit_atom_tokenizer, digit_atom_ids,
                        is_digit_atom)
from .seat import SeatAddress, seat_kill_switch
from .budget import (mix_preserving_budget, MIX_SPEC, redistribute_shortfall)
from .masking import completion_mask, find_marker
from .validate import validate_model, GateResult

__all__ = [
    "__version__",
    "digit_atom_tokenizer",
    "digit_atom_ids",
    "is_digit_atom",
    "SeatAddress",
    "seat_kill_switch",
    "mix_preserving_budget",
    "MIX_SPEC",
    "redistribute_shortfall",
    "completion_mask",
    "find_marker",
    "validate_model",
    "GateResult",
]
