"""G1 — the instruction-follow measurement. Did the life stage work?

WHAT THIS MEASURES
------------------
Three numbers, and all three are needed:

  1. INSTRUCTION-FOLLOW PASS RATE
     Does the model answer a question it was asked? Measured on held-out
     instruction pairs (the eval shard, never trained on), by generating
     from the prompt and checking the response.

  2. SFT COMPLETION LOSS
     The SFT objective itself, on held-out pairs. If this does not go DOWN,
     SFT did not work, no matter what the pass rate says.

  3. GENERIC HELD-OUT LOSS (per source)
     The forgetting check. The kill condition from MASTER_PLAN.md 2.2:
     if the generic held-out loss rises more than +0.15 nats over the base
     model, the replay was insufficient. Never ship a model that traded
     knowledge for behaviour.

WHY PER-SOURCE AND NOT BLENDED
-------------------------------
dfvm v12 measured a blended loss of 0.518 that looked excellent, while the
books domain was actually at 3.82. A blended number hides the domain that
broke. This reports every source separately.

WHY GENERATION, NOT JUST LOSS
------------------------------
Loss is necessary but not sufficient. A model can have low loss on the
completion and still produce garbage when asked a question, because the
loss is teacher-forced. The pass rate requires actual generation.

THE PROMPT FORMAT
-----------------
The corpus uses:
    ### Instruction:\n{prompt}\n### Response:\n{completion}
So the model must be given the prompt with the response marker, and we
generate from there. The marker is the turn boundary.

Run:
    py -3.13 eval/v3_instruct.py --ckpt ckpt.pt --corpus data/v3 \
        --base ckpt_base.pt --out runs/v3_instruct.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("XAI_ROOT", "X:/Ai")
sys.path.insert(0, ROOT + "/model")
sys.path.insert(0, ROOT + "/train")

from model import DeltaKeepHybrid, VOCAB  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.float16 if os.environ.get("XAI_AMP") == "fp16" else torch.bfloat16
MARKER = "\n### Response:\n"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# --------------------------------------------------------------------------
# LOADING
# --------------------------------------------------------------------------

def load_model(ckpt_path: str, model_name: str = "305m"):
    """Load a checkpoint. The config is inferred from the checkpoint itself."""
    os.environ["XAI_MODEL"] = model_name
    c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DeltaKeepHybrid().to(DEVICE).eval()
    missing, unexpected = model.load_state_dict(c["model"], strict=False)
    if missing:
        raise SystemExit(f"checkpoint does not fit: missing {list(missing)[:5]}")
    return model, c


@torch.no_grad()
def per_source_loss(model, corpus_dir: Path, n_batches: int = 3) -> dict:
    """Generic held-out loss, per source. The forgetting check."""
    from dataset import EvalStream
    ev = EvalStream(corpus_dir)
    out = {}
    for s in ev.sources:
        tot, n = 0.0, 0
        for x, y in ev.batches(n_batches, source=s.name):
            xt = torch.from_numpy(x).to(DEVICE).unsqueeze(0)
            yt = torch.from_numpy(y).to(DEVICE).unsqueeze(0)
            with torch.autocast(DEVICE, AMP_DTYPE):
                logits = model(xt)
            l = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), yt.reshape(-1))
            tot += l.item()
            n += 1
        if n:
            out[s.name] = round(tot / n, 4)
    return out


@torch.no_grad()
def completion_loss(model, corpus_dir: Path, tok, n_batches: int = 20) -> float | None:
    """Teacher-forced loss on COMPLETION tokens only (held-out pairs)."""
    from dataset import EvalStream
    from sft_masking import build_masks
    marker = tok.encode(MARKER).ids
    ev = EvalStream(corpus_dir)
    if not any(s.name == "instructions" for s in ev.sources):
        return None
    tot, n = 0.0, 0
    for x, y in ev.batches(n_batches, source="instructions"):
        # build_masks expects a 2D batch (B, seq)
        labels, _ = build_masks(x[None, :], marker)
        labels = labels[0]
        if (labels != -100).sum() == 0:
            continue
        xt = torch.from_numpy(x).to(DEVICE).unsqueeze(0)
        yt = torch.from_numpy(labels).to(DEVICE).unsqueeze(0)
        with torch.autocast(DEVICE, AMP_DTYPE):
            logits = model(xt)
        l = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            yt.reshape(-1), ignore_index=-100)
        tot += l.item()
        n += 1
    return round(tot / n, 4) if n else None


# --------------------------------------------------------------------------
# GENERATION
# --------------------------------------------------------------------------

@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int = 160,
             temp: float = 0.0, stop: str = "### Instruction:") -> str:
    """Generate a completion from a prompt, using the model's own sampler.

    Uses the model's step_token path (the O(1) recurrent one) so the
    measurement exercises the SAME code path that inference will.
    """
    ids = tok.encode(prompt).ids
    if not ids:
        return ""
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out_ids: list[int] = []
    state = acache = None
    pos = 0
    try:
        logits, state, acache, pos = model.prefill(x)
    except TypeError:
        # older signature
        logits, state, acache = model.prefill(x)
        pos = len(ids)
    for _ in range(max_new):
        nxt = int(logits[0, -1].argmax().item())
        if nxt == tok.token_to_id("[EOS]"):
            break
        out_ids.append(nxt)
        if stop:
            txt = tok.decode(out_ids)
            if stop in txt:
                break
        step = torch.tensor([[nxt]], dtype=torch.long, device=DEVICE)
        logits, state, acache = model.step_token(step, state, acache, pos)
        pos += 1
    return tok.decode(out_ids)


# --------------------------------------------------------------------------
# THE PASS RATE
# --------------------------------------------------------------------------

def build_eval_prompts(corpus_dir: Path, tok, n: int = 200) -> list[dict]:
    """Pull held-out instruction pairs and split them into prompt/response."""
    from dataset import EvalStream
    ev = EvalStream(corpus_dir)
    instr = [s for s in ev.sources if s.name == "instructions"]
    if not instr:
        return []
    arr = instr[0].arr
    marker = tok.encode(MARKER).ids
    m = len(marker)
    pairs: list[dict] = []
    # walk the eval shard, split on the marker
    from sft_masking import find_marker
    chunk = 4096
    start = 0
    limit = len(arr)
    while start < limit and len(pairs) < n:
        seg = np.asarray(arr[start:start + chunk], dtype=np.int64)
        pos = find_marker(seg, marker)
        for i, p in enumerate(pos):
            if len(pairs) >= n:
                break
            # the prompt runs back to the previous marker (or the shard start)
            prev = pos[i - 1] + m if i > 0 else 0
            prompt_ids = seg[prev:p].tolist()
            end = pos[i + 1] if i + 1 < len(pos) else len(seg)
            resp_ids = seg[p + m:end].tolist()
            if len(prompt_ids) < 8 or len(resp_ids) < 8:
                continue
            prompt = tok.decode(prompt_ids)
            resp = tok.decode(resp_ids).strip()
            if not prompt.strip().endswith("### Response:"):
                prompt = prompt.rsplit("### Response:", 1)[0] + "### Response:\n"
            pairs.append({"prompt": prompt, "response": resp})
        start += chunk
    return pairs


def score_response(gen: str, gold: str) -> dict:
    """How well does the generated response match the reference?

    We use three signals, because exact match is too strict for free-form
    text and substring match is too loose:
      - exact: the generated text equals the reference (trimmed)
      - contains: a substantial part of the reference appears in the output
      - nonempty: the model said SOMETHING (the weakest bar)
    """
    g = gen.strip()
    r = gold.strip()
    if not g:
        return {"exact": False, "contains": False, "nonempty": False,
                "len": 0}
    exact = g.lower() == r.lower()
    # take the first sentence of the reference as the containment probe
    probe = r.split("\n")[0][:80].strip().lower()
    contains = bool(probe) and probe in g.lower()
    return {"exact": exact, "contains": contains, "nonempty": True,
            "len": len(g)}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="the model to evaluate")
    ap.add_argument("--base", default="", help="the BASE model (for the "
                                               "forgetting delta)")
    ap.add_argument("--corpus", default=os.environ.get(
        "XAI_CORPUS", ROOT + "/data/v3"))
    ap.add_argument("--model", default="305m")
    ap.add_argument("--n", type=int, default=100, help="prompts to test")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    corpus_dir = Path(a.corpus)
    from tokenizers import Tokenizer
    tok_path = corpus_dir / "tokenizer-32k-digit.json"
    if not tok_path.exists():
        raise SystemExit(f"tokenizer not found: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))

    # ---- the SFT model -------------------------------------------------
    log(f"evaluating {a.ckpt}")
    model, ck = load_model(a.ckpt, a.model)
    log(f"  ckpt step={ck.get('step')} loss={ck.get('loss')} "
        f"stage={ck.get('stage', 'pretrain')}")

    res = {
        "ckpt": a.ckpt,
        "model": a.model,
        "step": ck.get("step"),
        "stage": ck.get("stage", "pretrain"),
        "corpus": str(corpus_dir),
    }

    # 1. SFT completion loss (held-out pairs)
    res["sft_completion_loss"] = completion_loss(model, corpus_dir, tok)
    log(f"  SFT completion loss: {res['sft_completion_loss']}")

    # 2. generic per-source loss (the forgetting check)
    res["per_source_loss"] = per_source_loss(model, corpus_dir)
    log(f"  per-source loss: {json.dumps(res['per_source_loss'])}")

    # 3. instruction-follow pass rate (real generation)
    pairs = build_eval_prompts(corpus_dir, tok, a.n)
    log(f"  {len(pairs)} held-out prompts")
    rows = []
    t0 = time.time()
    for i, p in enumerate(pairs):
        gen = generate(model, tok, p["prompt"], max_new=a.max_new)
        sc = score_response(gen, p["response"])
        rows.append({"prompt": p["prompt"][-200:], "gold": p["response"][:200],
                     "gen": gen[:300], **sc})
        if (i + 1) % 20 == 0:
            log(f"    generated {i+1}/{len(pairs)} "
                f"({(time.time()-t0)/(i+1):.2f}s each)")
    if rows:
        res["instruction_follow"] = {
            "n": len(rows),
            "nonempty_rate": round(sum(r["nonempty"] for r in rows) / len(rows), 4),
            "contains_rate": round(sum(r["contains"] for r in rows) / len(rows), 4),
            "exact_rate": round(sum(r["exact"] for r in rows) / len(rows), 4),
            "mean_gen_len": round(sum(r["len"] for r in rows) / len(rows), 1),
        }
        log(f"  INSTRUCTION FOLLOW: {json.dumps(res['instruction_follow'])}")
        res["samples"] = rows[:10]

    # ---- the base model, for the forgetting delta ----------------------
    if a.base:
        log(f"evaluating BASE {a.base} for the forgetting delta")
        base_model, bck = load_model(a.base, a.model)
        res["base"] = {
            "ckpt": a.base,
            "step": bck.get("step"),
            "sft_completion_loss": completion_loss(base_model, corpus_dir, tok),
            "per_source_loss": per_source_loss(base_model, corpus_dir),
        }
        log(f"  base sft_completion_loss: "
            f"{res['base']['sft_completion_loss']}")
        log(f"  base per-source loss: {json.dumps(res['base']['per_source_loss'])}")
        bpairs = build_eval_prompts(corpus_dir, tok, a.n)
        brows = []
        for p in bpairs:
            gen = generate(base_model, tok, p["prompt"], max_new=a.max_new)
            brows.append(score_response(gen, p["response"]))
        if brows:
            res["base"]["instruction_follow"] = {
                "n": len(brows),
                "nonempty_rate": round(sum(r["nonempty"] for r in brows) / len(brows), 4),
                "contains_rate": round(sum(r["contains"] for r in brows) / len(brows), 4),
                "exact_rate": round(sum(r["exact"] for r in brows) / len(brows), 4),
            }
            log(f"  BASE INSTRUCTION FOLLOW: "
                f"{json.dumps(res['base']['instruction_follow'])}")

        # the G1 VERDICT
        v = {}
        f = res.get("instruction_follow", {})
        bf = res["base"].get("instruction_follow", {})
        if f and bf:
            delta = f["contains_rate"] - bf["contains_rate"]
            v["follow_delta_pts"] = round(delta * 100, 2)
            v["follow_bar_pass"] = delta * 100 >= 10.0
        # the forgetting check: the worst per-source delta
        ps = res.get("per_source_loss", {})
        bps = res["base"].get("per_source_loss", {})
        deltas = {k: round(ps[k] - bps[k], 4) for k in ps if k in bps}
        if deltas:
            worst = max(deltas, key=lambda k: deltas[k])
            v["per_source_loss_delta"] = deltas
            v["worst_source"] = worst
            v["worst_delta"] = deltas[worst]
            v["forgetting_bar_pass"] = deltas[worst] <= 0.15
        sl = res.get("sft_completion_loss")
        bsl = res["base"].get("sft_completion_loss")
        if sl is not None and bsl is not None:
            v["completion_loss_delta"] = round(sl - bsl, 4)
            v["completion_loss_improved"] = sl < bsl
        v["G1_PASS"] = bool(v.get("follow_bar_pass")
                           and v.get("forgetting_bar_pass")
                           and v.get("completion_loss_improved"))
        res["verdict"] = v
        log(f"  G1 VERDICT: {json.dumps(v, indent=2)}")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        log(f"wrote {out}")

    # append to the run ledger
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from ledger import record
        v = res.get("verdict", {})
        follow = res.get("instruction_follow", {})
        record(arm=f"{res.get('stage','pretrain')}-{res.get('step')}",
               metric="instruction_follow_contains",
               value=follow.get("contains_rate"),
               domain="instructions",
               control=a.base,
               on_domain=True,
               steps=res.get("step"),
               note=f"G1 follow_delta={v.get('follow_delta_pts')}pts "
                    f"forget_worst={v.get('worst_delta')} "
                    f"G1_PASS={v.get('G1_PASS')}")
    except Exception as e:
        log(f"  ledger append skipped: {e}")


if __name__ == "__main__":
    main()
