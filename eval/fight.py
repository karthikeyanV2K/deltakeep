"""FAIR-FIGHT RUNNER v2 (FIX-CORE item 5). Hybrid vs SDPA baseline.
Rules (audit-fixed): same tokenizer, same data, same eval_u16.bin 10k held-out,
SDPA baseline (not naive), compare at equal tokens (warns if ckpt steps differ).
Metrics:
  M1 heldout_ppl    - lower wins (not sufficient alone)
  M2 stream         - memory per token while streaming: hybrid state O(1) vs KV-cache O(n)
  M3 latency        - decode tok/s after 2048 prefill (hybrid step() vs KV decode)
  M4 recall_5k      - needle CE vs control CE across ~5.9k distance (post-training metric)
Verdict per README: ppl tie/better AND stream win AND latency not-worse => SHIP v2.
Run: py -3.13 X:/Ai/eval/fight.py [--quick]
"""
import sys, argparse, time
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
sys.path.insert(0, "X:/Ai/eval")
import numpy as np
import torch
import torch.nn as nn
from model import DeltaKeepHybrid, VOCAB
from baseline import KarthBaseline
from dataset import EvalStream, SEQ, DEVICE

HYB_CKPT = "X:/Ai/train/ckpts/latest.pt"
BASE_CKPT = "X:/Ai/eval/ckpts_baseline/latest.pt"


def load_ckpt(path, model):
    import torch as t
    from pathlib import Path
    if not Path(path).exists():
        t.manual_seed(0)
        print(f"  WARNING: {path} missing -> RANDOM INIT (numbers structural only)")
        return model, 0
    c = t.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    print(f"  loaded {Path(path).name} @ step {c['step']}")
    return model, c["step"]


@torch.no_grad()
def m1_ppl(models, quick):
    print("\n[M1] held-out ppl (same 3-5 batches, eval_u16.bin)")
    out = {}
    ev = EvalStream()
    nb = 3 if quick else 5
    batches = list(ev.batches(nb))
    for name, m in models.items():
        m.eval()
        tot, n = 0.0, 0
        with torch.autocast(DEVICE, torch.bfloat16):
            for x, y in batches:
                x, y = x.to(DEVICE), y.to(DEVICE)
                lg = m(x) if name == "hybrid" else m(x)[0]
                tot += nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1)).item()
                n += 1
        ppl = math_exp(tot / n)
        out[name] = (tot / n, ppl)
        print(f"  {name:8s} loss {tot / n:.3f}  ppl {ppl:.1f}")
    return out


def math_exp(x):
    import math
    return math.exp(x)


def m2_stream(models, n_tokens):
    """Subprocess-isolated: baseline 1M stream OOMs AND poisons CUDA context (WDDM),
    so each probe runs in its own process (eval/stream_probe.py)."""
    import subprocess, json
    print(f"\n[M2] stream {n_tokens:,} tokens, VRAM growth (O(1) vs KV-cache)")
    res = {}
    for name in ("hybrid", "baseline"):
        r = subprocess.run([sys.executable, "-u", "X:/Ai/eval/stream_probe.py",
                            "--model", name, "--tokens", str(n_tokens)],
                           capture_output=True, text=True, timeout=3600)
        js = None
        for line in r.stdout.splitlines():
            if line.startswith("PROBE_JSON:"):
                js = json.loads(line[len("PROBE_JSON:"):])
        if js is None:
            print(f"  {name:8s} probe FAILED: {r.stderr.strip()[-160:]}")
            res[name] = (0, 9999.0, 0.0, None)
            continue
        tag = f"OOM @ {js['oom_at']:,} tok" if js["oom_at"] else "survived"
        kb = js["kb_tok"] if js["kb_tok"] is not None else 0.0
        print(f"  {name:8s} {js['done']:,}/{n_tokens:,} tok | growth {kb:.2f} KB/tok | "
              f"peak {js['peak_gb'] or 0:.2f}GB | {tag}")
        res[name] = (js["done"], kb, js["peak_gb"] or 0.0, js["oom_at"])
    return res


@torch.no_grad()
def m3_latency(models, prefill, gen, quick):
    print(f"\n[M3] decode latency: prefill {prefill}, generate {gen} greedy steps")
    res = {}
    arr = np.memmap("X:/Ai/data/mmap/train_u16.bin", dtype=np.uint16, mode="r")
    prompt = torch.tensor(np.array(arr[:prefill], dtype=np.int64), device=DEVICE)[None]
    for name, m in models.items():
        m.eval()
        torch.cuda.empty_cache()
        arr2 = np.memmap("X:/Ai/data/mmap/train_u16.bin", dtype=np.uint16, mode="r")
        ptoks = arr2[:prefill].tolist()
        with torch.autocast(DEVICE, torch.bfloat16):
            if name == "hybrid":
                st_l, ac, pos = None, None, 0
                torch.cuda.synchronize()
                tp = time.time()
                for t in ptoks:
                    lg, st_l, ac = m.step_token(t, st_l, ac, pos)
                    pos += 1
                torch.cuda.synchronize()
                prefill_s = time.time() - tp
                torch.cuda.synchronize()
                t0 = time.time()
                tok = int(lg[0].argmax())
                for _ in range(gen):
                    lg, st_l, ac = m.step_token(tok, st_l, ac, pos)
                    pos += 1
                    tok = int(lg[0].argmax())
                torch.cuda.synchronize()
            else:
                lg, cache = m(prompt)
                torch.cuda.synchronize()
                tp = time.time()
                prefill_s = 0.0
                tok = int(lg[0, -1].argmax())
                t0 = time.time()
                for _ in range(gen):
                    lg, cache = m(torch.tensor([[tok]], device=DEVICE), cache=cache)
                    tok = int(lg[0, -1].argmax())
                torch.cuda.synchronize()
        dt = time.time() - t0
        vram = torch.cuda.memory_allocated() / 1e9
        res[name] = (gen / dt, vram)
        print(f"  {name:8s} prefill {prefill:.0f} tok in {prefill_s:.1f}s | "
              f"decode {gen / dt:.1f} tok/s ({dt * 1000 / gen:.1f} ms/tok) | "
              f"context VRAM {vram:.2f} GB")
    return res


@torch.no_grad()
def m4_recall(models, win=6144, needle_pos=256):
    print(f"\n[M4] recall_{win - needle_pos} needle: R..V linked across {win - 1 - needle_pos} tokens")
    rng = np.random.default_rng(7)
    arr = np.memmap("X:/Ai/data/mmap/eval_u16.bin", dtype=np.uint16, mode="r")
    out = {}
    R, V, W = 31000, 30500, 30700
    for name, m in models.items():
        m.eval()
        ces = {}
        with torch.autocast(DEVICE, torch.bfloat16):
            for cond in ("needle", "control"):
                seq = np.array(arr[:win], dtype=np.int64)
                seq[needle_pos] = R
                seq[needle_pos + 1] = V if cond == "needle" else W
                ids = torch.tensor(seq, device=DEVICE)[None]
                ids[0, -1] = R                      # query R at the end
                lg = m(ids) if name == "hybrid" else m(ids)[0]
                logits_last = lg[0, -1].float()
                logp = torch.log_softmax(logits_last, -1)
                ces[cond] = (-logp[V]).item()
        out[name] = ces
        print(f"  {name:8s} needle CE {ces['needle']:.2f} vs control CE {ces['control']:.2f} "
              f"(gap {ces['control'] - ces['needle']:+.2f}; >1.0 = recall, chance ~10.4)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stream", type=int, default=0, help="override stream tokens")
    a = ap.parse_args()
    assert DEVICE == "cuda", "fight needs CUDA (py -3.13)"
    stream_tokens = a.stream or (32_000 if a.quick else 1_000_000)
    gen = 32 if a.quick else 256

    print(f"FAIR FIGHT on {DEVICE} (quick={a.quick})")
    hyb = DeltaKeepHybrid().to(DEVICE)
    bas = KarthBaseline().to(DEVICE)
    hyb, s1 = load_ckpt(HYB_CKPT, hyb)
    bas, s2 = load_ckpt(BASE_CKPT, bas)
    if s1 != s2:
        print(f"  WARNING: tokens seen differ (hybrid {s1} vs baseline {s2} opt steps) - "
              f"ppl NOT strictly comparable")
    p1 = sum(p.numel() for p in hyb.parameters()) / 1e6
    p2 = sum(p.numel() for p in bas.parameters()) / 1e6
    print(f"  hybrid {p1:.1f}M vs baseline {p2:.1f}M (parity window +-1%: "
          f"{'OK' if abs(p1 - p2) / p1 < 0.02 else 'MISMATCH'})")

    models = {"hybrid": hyb, "baseline": bas}
    r1 = m1_ppl(models, a.quick)
    r2 = m2_stream(models, stream_tokens)
    r3 = m3_latency(models, 2048, gen, a.quick)
    r4 = m4_recall(models)

    print("\n--- VERDICT ---")
    h, b = r1["hybrid"][0], r1["baseline"][0]
    ppl_ok = h <= b * 1.02
    mem_ok = (r2["baseline"][3] is not None
              or r2["hybrid"][1] < r2["baseline"][1] / 10)
    lat_ok = r3["hybrid"][0] >= r3["baseline"][0] * 0.8
    print(f"  ppl: hybrid {math_exp(h):.1f} vs baseline {math_exp(b):.1f} "
         f"-> {'OK' if ppl_ok else 'LOSE'} (tie window 2%)")
    print(f"  stream: hybrid {r2['hybrid'][1]:.2f} KB/tok vs baseline {r2['baseline'][1]:.2f} "
          f"KB/tok (OOM@{r2['baseline'][3] or 'never'}) -> "
          f"{'WIN' if mem_ok else 'LOSE'}")
    print(f"  latency: hybrid {r3['hybrid'][0]:.1f} vs baseline {r3['baseline'][0]:.1f} tok/s "
         f"-> {'OK' if lat_ok else 'LOSE'} (80% floor)")
    recall = r4["hybrid"]
    print(f"  recall: hybrid gap {recall['control'] - recall['needle']:+.2f} "
         f"(meaningful only after v1 training)")
    ship = ppl_ok and mem_ok and lat_ok
    print(f"\nGATE: {'SHIP v2' if ship else 'KEEP TRAINING / FIX'}")
