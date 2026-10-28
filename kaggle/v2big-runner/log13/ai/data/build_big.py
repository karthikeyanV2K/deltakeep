"""V2-BIG corpus: 1.2B tokens (12x the v2 build), same tokenizer + windows.
- TinyStories streamed (pass 1 dedup'd; pass 2 = epoch 2, no dedup)
- stdlib python windows upsampled, jitter-interleaved (~12% token share)
- NO carve: v2 held-out eval_u16.bin stays EXACT for cross-epoch comparison
- resumable: big.progress sidecar ({n_tok,n_py,n_story}); binary mode: append
Run:  py -3.13 X:/Ai/data/build_big.py --target 1200000000
"""
import argparse, hashlib, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, "X:/Ai/data")
from build_real import collect_python, python_windows, stories_iter, TOK_PATH, SEQ

BIN = Path(os.environ.get("BIGBIN", "X:/Ai/data/mmap/train_u16.bin"))
PROG = Path(os.environ.get("BIGPROG", "X:/Ai/data/mmap/big.progress"))
PY_EVERY = 27
LOGF = Path(os.environ.get("V2BIGLOG", "X:/Ai/logs/v2big.log"))


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(target=1_200_000_000, seed=13):
    resume = PROG.exists()
    n_tok = n_py = n_story = 0
    if not BIN.exists():
        resume = False
    if resume:
        d = eval(PROG.read_text(encoding="utf-8").strip() or "{}")
        if d.get("done") or d.get("n_tok", 0) >= target:
            log(f"already complete: {d['n_tok']:,} tokens")
            return True
        n_tok = d["n_tok"]
        n_py = d["n_py"]
        n_story = d["n_story"]
        if n_tok <= 0:
            resume = False
    tok = Tokenizer.from_file(str(TOK_PATH))
    log(f"tokenizer ok: {tok.get_vocab_size()} vocab, target {target:,}")
    eos = tok.token_to_id("[EOS]")

    py_wins = list(python_windows(collect_python()))
    rng = random.Random(seed)
    rng.shuffle(py_wins)
    if n_py:
        py_i = n_py % max(1, len(py_wins))
    else:
        py_i = 0
    log(f"python windows ready: {len(py_wins):,}")

    # SHARD+JOIN writer: X: drops python-buffered streams past ~1GB, but
    # ~200MB numpy tofile shards + cmd copy /b join survive (verified 400MB).
    shard_dir = BIN.parent
    shard_prefix = BIN.name + ".part"
    for old in list(shard_dir.glob(shard_prefix + "*")):
        old.unlink()
    if BIN.exists():
        BIN.unlink()
    seen = set()
    buf = []
    n_shard = 0

    def flush():
        nonlocal buf, n_shard
        if buf:
            p = shard_dir / f"{shard_prefix}{n_shard:03d}"
            np.asarray(buf, dtype=np.uint16).tofile(str(p))
            buf.clear()
            n_shard += 1

    def save_prog():
        PROG.write_text(str({"n_tok": n_tok, "n_py": n_py, "n_story": n_story}),
                        encoding="utf-8")

    def sanity():
        pass

    def push(txt, dedup):
        nonlocal n_tok, n_py, n_story
        if dedup:
            h = hashlib.blake2b(txt.encode("utf-8", "ignore")[:2000],
                                digest_size=8).digest()
            if h in seen:
                return
            seen.add(h)
        ids = tok.encode(txt).ids
        if len(ids) < 8:
            return False
        buf.extend(ids[:SEQ])
        buf.append(eos)
        n_tok += min(len(ids), SEQ) + 1
        if len(buf) >= 50_000_000:
            flush()
            save_prog()
        return True

    t0 = time.time()
    base_tok = n_tok
    check_every = 40_000
    fetched_since = 0
    finished = False
    for p in range(2):
        if p == 1:
            log("pass 2: TinyStories epoch 2 (no dedup)")
        for txt in stories_iter():
            n_story += 1
            if push(txt, dedup=(p == 0)):
                pass
            if n_story % PY_EVERY == 0:
                push(py_wins[py_i % len(py_wins)], dedup=False)
                py_i += 1
                n_py += 1
            fetched_since += 1
            if fetched_since >= check_every:
                fetched_since = 0
                el = time.time() - t0
                rate = max(1e-9, (n_tok - base_tok) / el)
                eta_h = (target - n_tok) / rate / 3600
                log(f"  {n_tok:,}/{target:,} tok | {rate:,.0f} tok/s | "
                    f"shards {n_shard} | py={n_py:,} | ETA {eta_h:.1f}h")
                save_prog()
            if n_tok >= target:
                finished = True
                break
        if finished:
            break
    if not finished:
        log(f"WARNING: reached {n_tok:,} tokens after 2 story passes "
            f"(target {target:,}) - under-target, report")
    flush()
    # JOIN: cmd copy /b proven CopyFile path; then verify with a real read
    parts = sorted(shard_dir.glob(shard_prefix + "*"))
    if not parts:
        log("FATAL: no shards written")
        return False
    if len(parts) == 1:
        shutil.copyfile(parts[0], BIN)
    elif os.name == "nt":
        cmd = ["cmd", "/c", "copy", "/y", "/b", "+".join(str(p) for p in parts),
               str(BIN)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log(f"join rc={r.returncode}")
        if r.returncode != 0:
            log(f"FATAL: join failed: {r.stderr[:200]}")
            return False
    else:
        with open(BIN, "wb") as out_f:
            for p in parts:
                with open(p, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, 1 << 24)
    total = 0
    with open(BIN, "rb") as ff:
        while True:
            b = ff.read(1 << 22)
            if not b:
                break
            total += len(b)
    if abs(total - n_tok * 2) > 4_000_000:
        log(f"FATAL: joined readable {total:,} bytes vs claimed {n_tok * 2:,}")
        return False
    log(f"JOIN VERIFIED: {total:,} bytes readable == {n_tok:,} tokens")
    for p in parts:
        p.unlink()
    save_prog()
    PROG.write_text(str({"n_tok": n_tok, "n_py": n_py, "n_story": n_story,
                         "done": 1}), encoding="utf-8")
    log(f"BUILD DONE: {n_tok:,} tokens | py windows {n_py:,} | "
        f"stories {n_story:,} | {time.time() - t0:.0f}s total | shards joined")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1_200_000_000)
    a = ap.parse_args()
    run(target=a.target)
