"""TRAIN part 1 v2 (FIX-CORE): config + loaders. Run with py -3.13 (CUDA).
S1: WARMUP computed in loop from max_steps (was hardcoded 2000 > run length).
"""
from pathlib import Path
import os
import torch

LR = float(os.environ.get("XAI_LR", "3e-4"))
LR_MIN = float(os.environ.get("XAI_LR_MIN", "3e-5"))
SEQ = 1024
BATCH = 2
GRAD_ACCUM = 16
CLIP = 1.0
CKPT_EVERY = 500
VAL_EVERY = 200
ROOT = os.environ.get("XAI_ROOT", "X:/Ai")   # portable: kaggle sets /kaggle/working/ai
CKPT_DIR = Path(ROOT + "/train/ckpts")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_BIN = Path(ROOT + "/data/mmap/train_u16.bin")
EVAL_BIN = Path(ROOT + "/data/mmap/eval_u16.bin")
VOCAB_SIZE = 32000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MmapBatch:
    """Sequential non-overlapping windows from u16 mmap. Smoke fallback: random ids."""

    def __init__(self, path=TRAIN_BIN, seq=SEQ, batch=BATCH):
        import numpy as np
        self.np = np
        self.arr = np.memmap(str(path), dtype=np.uint16, mode="r") if Path(path).exists() else None
        self.seq = seq
        self.batch = batch
        self.pos = 0

    def next(self):
        if self.arr is None:
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq), dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        n = len(self.arr)
        if n < self.seq + 1:
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq), dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        xs = []
        for _ in range(self.batch):
            s = self.pos % (n - self.seq - 1)
            chunk = self.np.array(self.arr[s:s + self.seq + 1], dtype=self.np.int64)
            xs.append(chunk)
            self.pos += self.seq
            if self.pos >= n - self.seq - 1:
                self.pos = 0
        arr = torch.tensor(self.np.stack(xs), dtype=torch.long)
        return arr[:, :-1], arr[:, 1:]


class EvalStream:
    """Held-out eval batches from eval_u16.bin (F3 fix: carved at build, never in train)."""

    def __init__(self, path=EVAL_BIN, seq=SEQ):
        import numpy as np
        self.np = np
        self.arr = np.memmap(str(path), dtype=np.uint16, mode="r") if Path(path).exists() else None
        self.seq = seq
        self.pos = 0

    def batches(self, n_batches=5):
        if self.arr is None or len(self.arr) < self.seq + 1:
            return
        for _ in range(n_batches):
            s = self.pos
            if s + self.seq + 1 > len(self.arr):
                s = 0
                self.pos = 0
            chunk = self.np.array(self.arr[s:s + self.seq + 1], dtype=self.np.int64)
            self.pos += self.seq
            arr = torch.tensor(chunk, dtype=torch.long)[None]
            yield arr[:, :-1], arr[:, 1:]
