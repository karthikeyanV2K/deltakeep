"""DELTAKEEP infer - talk to your 96M hybrid. O(1) context: feed whole files.
Commands: /file <path> | /reset | /gen <n> | /temp <t> | /topk <k> | /stats | /exit
Run: py -3.13 X:/Ai/infer.py [--ckpt path] [--temp 0.8] [--topk 40]
"""
import sys, time, argparse, os
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
import torch
from model import DeltaKeepHybrid
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="X:/Ai/train/ckpts/latest.pt")
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--topk", type=int, default=40)
a = ap.parse_args()

tok = Tokenizer.from_file("X:/Ai/data/mmap/tokenizer-32k.json")
m = DeltaKeepHybrid().cuda().eval()
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
m.load_state_dict(c["model"])
print(f"DELTAKEEP loaded: {a.ckpt} (step {c['step']})")
print("O(1) context - feed files, ask, generate. /help for commands.")

S = {"state": None, "acache": None, "pos": 0, "temp": a.temp, "topk": a.topk}


@torch.no_grad()
def ingest(ids):
    t0 = time.time()
    lg, S["state"], S["acache"], p = m.prefill(ids, S["state"], S["acache"])
    S["pos"] += p                                  # prefill returns THIS-call count only
    torch.cuda.synchronize()
    dt = time.time() - t0
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"  [context] +{len(ids[0])} tok -> total {S['pos']:,} tok in memory | "
          f"{dt:.2f}s | VRAM {vram:.2f}GB (state stays O(1))")
    return lg


@torch.no_grad()
def generate(n):
    out_ids = []
    t0 = time.time()
    cur = int(lg_last[0].argmax())
    for _ in range(n):
        lg, S["state"], S["acache"] = m.step_token(cur, S["state"], S["acache"], S["pos"])
        S["pos"] += 1
        if S["temp"] <= 0.01:
            cur = int(lg[0].argmax())
        else:
            probs = torch.softmax(lg[0] / S["temp"], -1)
            if S["topk"] > 0 and S["topk"] < probs.shape[0]:
                tk = torch.topk(probs, S["topk"])
                mask = torch.zeros_like(probs)
                mask[tk.indices] = tk.values
                probs = mask / mask.sum()
            cur = int(torch.multinomial(probs, 1))
        out_ids.append(cur)
        if cur == tok.token_to_id("[EOS]"):
            break
        piece = tok.decode([cur])
        print(piece, end="", flush=True)
        if cur == 198 or piece.endswith("\n"):   # newline -> new line
            pass
    torch.cuda.synchronize()
    dt = time.time() - t0
    print(f"\n  [gen] {len(out_ids)} tok in {dt:.1f}s = {len(out_ids) / max(dt, 1e-9):.1f} tok/s")
    return out_ids


lg_last = None
HELP = """  /file <path>  ingest a file into memory (any size, O(1))
  /gen <n>      generate n tokens from current context
  <text>        adds text to context, then generates
  /temp <t>     sampling temperature (0 = greedy)
  /topk <k>     top-k sampling (0 = off)
  /reset        wipe context (state back to zero)
  /stats        context size + VRAM
  /exit         quit"""

while True:
    try:
        line = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not line:
        continue
    if line == "/exit":
        break
    elif line == "/help":
        print(HELP)
    elif line.startswith("/file"):
        p = line.split(None, 1)[1].strip().strip('"')
        if not os.path.exists(p):
            print(f"  no such file: {p}")
            continue
        txt = open(p, encoding="utf-8", errors="ignore").read()
        ids = torch.tensor([tok.encode(txt).ids], device="cuda")
        lg_last = ingest(ids)
    elif line == "/reset":
        S.update(state=None, acache=None, pos=0)
        print("  context wiped")
    elif line.startswith("/gen"):
        n = int(line.split()[1]) if len(line.split()) > 1 else 100
        if lg_last is None:
            print("  nothing in context - type something or /file first")
            continue
        generate(n)
    elif line.startswith("/temp"):
        S["temp"] = float(line.split()[1])
        print(f"  temp={S['temp']}")
    elif line.startswith("/topk"):
        S["topk"] = int(line.split()[1])
        print(f"  topk={S['topk']}")
    elif line == "/stats":
        vram = torch.cuda.memory_allocated() / 1e9
        st_mb = sum(t.numel() * t.element_size() for t in S["state"] if t is not None) / 1e6
        print(f"  context {S['pos']:,} tok | retention state {st_mb:.2f}MB FIXED | "
              f"VRAM {vram:.2f}GB | temp {S['temp']} topk {S['topk']}")
    else:
        ids = torch.tensor([tok.encode(line + "\n").ids], device="cuda")
        lg_last = ingest(ids)
        generate(80)
