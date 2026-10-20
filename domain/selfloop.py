"""STAGE 2B: pytest-gated self-loop (from selfloop_spec.py, v0).

LOOP: generate solutions -> verify with asserts -> keep only passing -> retrain.
Spec: expect 5-15% pass at this scale; STOP rule if <5% two rounds; replay 5%.

Run:
  py -3.13 -u X:/Ai/domain/selfloop.py --gate-check      # verifier self-test
  py -3.13 -u X:/Ai/domain/selfloop.py --harvest         # generate + filter
  py -3.13 -u X:/Ai/domain/selfloop.py --retrain         # train on passing only
  py -3.13 -u X:/Ai/domain/selfloop.py --eval            # greedy pass-rate
"""
import sys, os, time, argparse, tempfile, subprocess, json
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
sys.path.insert(0, "X:/Ai/domain")
import math
from pathlib import Path
import logging
import numpy as np
import torch
import torch.nn as nn
from model import DeltaKeepHybrid, VOCAB
from dataset import DEVICE
import thermal
from thermal import Pacer
from dapt import LoRALinear, loraize, log

BASE_CKPT = "X:/Ai/train/ckpts/step_3050.pt"
import tokenizers as _tk
TOKENIZER = _tk.Tokenizer.from_file("X:/Ai/data/mmap/tokenizer-32k.json")
ADAPT_CKPT = Path("X:/Ai/domain/ckpts/dapt_1200.pt")
SELF_CKPT = Path("X:/Ai/domain/ckpts/selfloop.pt")
HARVEST = Path("X:/Ai/domain/data/harvest.jsonl")
LOGF = Path("X:/Ai/domain/logs/selfloop.log")
GEN_BIN = Path("X:/Ai/data/mmap/train_u16.bin")
EOS = 0  # verified: token_to_id('[EOS]') == 0
MAX_NEW = 96
SAMPLES = 10
RP = 0.05

TASKS = [
    ("add", "a, b", "Return the sum of a and b.", "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0"),
    ("is_palindrome", "s", "Return True if string s reads the same forwards and backwards, else False.", "assert is_palindrome('aba') == True\nassert is_palindrome('abc') == False\nassert is_palindrome('') == True"),
    ("fib", "n", "Return the nth Fibonacci number (fib(0)=0, fib(1)=1).", "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(7) == 13"),
    ("count_vowels", "s", "Return the number of vowels (a e i o u) in string s.", "assert count_vowels('abc') == 1\nassert count_vowels('xyz') == 0\nassert count_vowels('hello') == 2"),
    ("maxnum", "a, b, c", "Return the largest of the three numbers a, b, c.", "assert maxnum(1, 2, 3) == 3\nassert maxnum(5, 2, 3) == 5\nassert maxnum(-1, -2, -3) == -1"),
    ("last", "xs", "Return the last element of list xs.", "assert last([1, 2, 3]) == 3\nassert last([1]) == 1\nassert last(['a', 'b']) == 'b'"),
    ("double", "xs", "Return a new list where every element of xs is multiplied by 2.", "assert double([1, 2]) == [2, 4]\nassert double([]) == []\nassert double([0]) == [0]"),
    ("joinit", "xs, sep", "Return a string of items in xs joined by sep.", "assert joinit(['a', 'b'], '-') == 'a-b'\nassert joinit([], '-') == ''\nassert joinit([1], '-') == '1'"),
    ("countit", "s, ch", "Return how many times character ch appears in string s.", "assert countit('aba', 'a') == 2\nassert countit('xyz', 'a') == 0\nassert countit('', 'a') == 0"),
    ("make_range", "n", "Return a list [0, 1, ..., n-1].", "assert make_range(0) == []\nassert make_range(3) == [0, 1, 2]\nassert make_range(1) == [0]"),
    ("swap_case", "s", "Return string s with upper-case letters lowercase and lowercase upper-case.", "assert swap_case('AbC') == 'aBc'\nassert swap_case('') == ''\nassert swap_case('xy') == 'XY'"),
    ("first_half", "s", "Return the first half of string s (round length down).", "assert first_half('abcd') == 'ab'\nassert first_half('abcde') == 'ab'\nassert first_half('') == ''"),
]


def task_prompt(name, args, desc, scaffold=True):
    """NOTE: scaffold ends at 'return' with NO trailing space - ByteLevel BPE
    never emits standalone space tokens, so a trailing-space prompt boundary
    is out-of-distribution and silently kills conditional generation."""
    p = f"def {name}({args}):\n    \"\"\"{desc[0].upper() + desc[1:]}\"\"\"\n"
    return p + "    return" if scaffold else p


# Few-shot pattern pool: completed helpers of mixed return shapes (number,
# string, list). The target scaffold appends after these -> pattern copy.
FEWSHOT = '''import builtins


def larger(one, two):
    """Return the larger of one and two."""
    if one > two:
        return one
    return two


def ws_count(ws):
    """Return the number of items in list ws."""
    n = 0
    for w in ws:
        n += 1
    return n


def cat(one, two):
    """Return one + two concatenated."""
    return one + two


def it_sum(xs):
    """Return the sum of the numbers in xs."""
    total = 0
    for x in xs:
        total += x
    return total


def rep(s, times):
    """Return string s repeated times times."""
    return s * times


def last_char(s):
    """Return the last character of string s."""
    return s[-1]
'''


def gate(source, test):
    """Run source+test in a sandboxed subprocess with wall timeout."""
    code = source + "\n" + test + "\nprint('GATE-OK')\n"
    try:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "cand.py"
            f.write_text(code, encoding="utf-8")
            r = subprocess.run(["py", "-c", f"exec(open(r'{f}', encoding='utf-8').read())"],
                               capture_output=True, text=True, timeout=10)
            return "GATE-OK" in r.stdout
    except Exception:
        return False


@torch.no_grad()
def make_sampler():
    model = DeltaKeepHybrid()
    c = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    loraize(model)
    if SELF_CKPT.exists():
        a = torch.load(SELF_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(a["model"])
        log(f"  selfloop adapter @ step {a['step']}")
    elif ADAPT_CKPT.exists():
        a = torch.load(ADAPT_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(a["model"])
        log(f"  adapter {ADAPT_CKPT.name} @ step {a['step']}")
    else:
        log("  WARNING: no adapter found, sampling with base weights")
    model.to(DEVICE).eval()
    return model


def generate_expr(model, tok, prompt, temp=1.0, topk=25, max_new=14,
                  primer_ids=None, force_min=2):
    """Expression-level completion: prompt ends with '    return ' and we sample
    the single line. EOS banned for a few tokens; stop at newline."""
    body = tok.encode(prompt).ids
    pre_ids = list(primer_ids) if primer_ids is not None else []
    ids = pre_ids + body
    lg, states, attn, pos = model.prefill(torch.tensor([ids], device=DEVICE))
    out = []
    for i in range(max_new):
        lgf = lg[-1].float()
        if i < force_min:
            lgf[EOS] = float("-inf")
        if temp <= 0:
            nxt = int(lgf.argmax())
        else:
            k = min(topk, lgf.shape[-1])
            tv, ti = torch.topk(lgf / temp, k)
            p = torch.softmax(tv, -1)
            nxt = int(ti[int(torch.multinomial(p, 1))])
        piece = tok.decode([nxt])
        out.append(nxt)
        if nxt == EOS or "\n" in piece or "```" in piece:
            # cut trailing newline token text
            text_so = tok.decode(out)
            nl = text_so.find("\n")
            if nl != -1:
                return text_so[:nl].rstrip()
            return text_so.rstrip()
        lg, states, attn = model.step_token(torch.tensor([[nxt]], device=DEVICE),
                                            states=states, attn_cache=attn, pos=pos + 1 + i)
    return tok.decode(out).rstrip()


def generate(model, tok, prompt, temp=1.05, topk=60, max_new=MAX_NEW,
             primer_ids=None, force_min=24):
    body = tok.encode(prompt).ids
    pre_ids = list(primer_ids) if primer_ids is not None else []
    ids = pre_ids + body
    lg, states, attn, pos = model.prefill(torch.tensor([ids], device=DEVICE))
    out = []
    stop_tail = ""
    for i in range(max_new):
        lgf = lg[-1].float()
        if i < force_min:
            lgf[EOS] = float("-inf")   # no instant-EOS: first tokens are mandatory
        if temp <= 0:
            nxt = int(lgf.argmax())
        else:
            k = min(topk, lgf.shape[-1])
            tv, ti = torch.topk(lgf / temp, k)
            p = torch.softmax(tv, -1)
            nxt = int(ti[int(torch.multinomial(p, 1))])
        out.append(nxt)
        if nxt == EOS:
            break
        piece = tok.decode([nxt])
        stop_tail = (stop_tail + piece)[-6:]
        if "```" in stop_tail:
            break
        lg, states, attn = model.step_token(torch.tensor([[nxt]], device=DEVICE),
                                            states=states, attn_cache=attn, pos=pos + 1 + i)
    text = tok.decode(out).rstrip()
    for a, b in (("```python", ""), ("```", "")):
        text = text.replace(a, b)
    return (prompt + text).rstrip()


def harvest(sampler=None, samples=SAMPLES, temp=1.05):
    tok = TOKENIZER
    model = sampler or make_sampler()
    py = np.memmap(str(Path("X:/Ai/domain/data/python_u16.bin")), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(7)
    req = samples * len(TASKS)
    done = passed = 0
    scores = {}
    t0 = time.time()
    HARVEST.write_text("", encoding="utf-8")
    for name, args, desc, test in TASKS:
        ok = 0
        tp = task_prompt(name, args, desc)
        for i in range(samples):
            s = int(rng.integers(0, len(py) - 769))
            primer = [int(v) for v in py[s:s + 768]]
            cand_e = generate_expr(model, tok, tp, temp=temp, primer_ids=primer)
            cand = tp + " " + cand_e.strip() + "\n"
            r = gate(cand, test)
            done += 1
            if r:
                ok += 1
                passed += 1
                rec = {"task": name, "prompt": tp, "solution": " " + cand_e.strip(), "test": test}
                with open(HARVEST, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
        scores[name] = f"{ok}/{samples}"
        log(f"  {name:14s} {ok}/{samples} pass")
    log(f"HARVEST: {passed}/{done} pass ({passed / done * 100:.0f}%) "
        f"in {(time.time() - t0) / 60:.0f} min | {json.dumps(scores)}")
    return passed / max(1, done)


def eval_passrate(model=None, samples=3):
    """Expression-level greedy pass-rate. PRIMER-FREE by design: harvest
    records are trained without any python context primer, so eval must
    match that state boundary (primer mismatch collapses pass rate to 0)."""
    model = model or make_sampler()
    tok = TOKENIZER
    ok = tot = 0
    for name, args, desc, test in TASKS:
        tp = task_prompt(name, args, desc)
        for i in range(samples):
            cand_e = generate_expr(model, tok, tp, temp=0.0)
            tot += 1
            if gate(tp + " " + cand_e.strip() + "\n", test):
                ok += 1
    log(f"EVAL: {ok}/{tot} greedy pass ({ok / tot * 100:.0f}%)")
    return ok / tot


def retrain(records=None, steps=140, lr=8e-5, smoke=False):
    assert HARVEST.exists() and HARVEST.stat().st_size > 0, "no harvest data"
    recs = [json.loads(l) for l in HARVEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    log(f"RETRAIN on {len(recs)} verified records")
    model = DeltaKeepHybrid()
    c = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    loraize(model)
    a = torch.load(ADAPT_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(a["model"])
    model.to(DEVICE).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    logging.getLogger("torch").setLevel(logging.ERROR)
    gen = np.memmap(str(GEN_BIN), dtype=np.uint16, mode="r")
    gpos, tpos, rng = 0, 0, np.random.default_rng(13)
    tok = TOKENIZER
    pacer = thermal.Pacer()
    for st in range(1, steps + 1):
        opt.zero_grad()
        xs = []
        for b in range(3):
            rec = recs[(tpos + b) % len(recs)]
            nl = len(tok.encode(rec["prompt"]).ids)
            joined = tok.encode(rec["prompt"] + " " + rec["solution"].strip()).ids
            tx = list(joined) + [EOS]
            # logits[t] predicts token t+1 -> shift targets; train only the
            # prediction made at/near the scaffold boundary (j >= nl-1)
            ty = [-100] * len(tx)
            for k in range(nl - 1, len(tx) - 1):
                ty[k] = tx[k + 1]
            xs.append((tx[:2048], ty[:2048]))
        if rng.random() < RP:
            s = int(rng.integers(0, len(gen) - 1025))
            w = [int(gv) for gv in gen[s:s + 1024]]
            xs.append((w, w[1:] + [EOS]))
        L = max(len(x) for x, _ in xs)
        padv = 11
        X = torch.full((len(xs), L), EOS, dtype=torch.long)
        Y = torch.full((len(xs), L), -100, dtype=torch.long)
        for i, (x, yv) in enumerate(xs):
            X[i, :len(x)] = torch.tensor(x)
            Y[i, :len(yv)] = torch.tensor(yv)
        X, Y = X.to(DEVICE), Y.to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = model(X)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB).float(), Y.reshape(-1),
                ignore_index=-100)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        tpos += 3
        if st % 20 == 0 or smoke:
            log(f"  selfloop step {st}/{steps} loss {loss.item():.3f}")
            pacer.rest(log=None)
        if st == 3 and smoke:
            log("  retrain smoke PASS")
            break
    blob = {"step": steps, "model": model.state_dict()}
    torch.save(blob, str(SELF_CKPT))
    log(f"  saved {SELF_CKPT}")


def gate_check():
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    return a - b\n"
    t = "assert add(2, 3) == 5"
    log(f"gate_check: good={gate(good, t)} (want True) bad={gate(bad, t)} (want False)")
    assert gate(good, t) and not gate(bad, t)
    log("GATE OK")


if __name__ == "__main__":
    import logging, tokenizers as _tk
    TOKENIZER = _tk.Tokenizer.from_file("X:/Ai/data/mmap/tokenizer-32k.json")
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-check", action="store_true")
    ap.add_argument("--harvest", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--steps", type=int, default=140)
    a = ap.parse_args()
    if a.gate_check:
        gate_check()
    if a.harvest:
        harvest(samples=a.samples)
    if a.all:
        r1 = harvest(samples=a.samples)
        if r1 >= 0.05:
            retrain(steps=a.steps)
            eval_passrate()
        else:
            log(f"pass rate {r1:.3f} < 0.05 - spec STOP rule, no retrain")
    if a.retrain and not a.all:
        retrain(steps=a.steps)
    if a.eval and not a.all:
        eval_passrate()


