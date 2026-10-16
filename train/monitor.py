"""Monitor: poll training log + VRAM, print progress. Run: py -3.13 X:/Ai/train/monitor.py"""
import time
from pathlib import Path
import subprocess

LOG = Path("X:/Ai/train/logs/smoke.log")
CKPT = Path("X:/Ai/train/ckpts")

def vram():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated()/1e9
    except Exception:
        pass
    return -1

if __name__ == "__main__":
    print(f"[monitor] watching {LOG}, ckpts in {CKPT}")
    last_size = 0
    for i in range(60):  # 60 x 10s = 10 min
        if LOG.exists():
            sz = LOG.stat().st_size
            if sz != last_size:
                txt = LOG.read_text(errors="ignore").splitlines()[-5:]
                print(f"--- log +{sz-last_size}B ---")
                for line in txt:
                    print(f"  {line}")
                last_size = sz
        ckpts = sorted(CKPT.glob("step_*.pt")) if CKPT.exists() else []
        if ckpts:
            print(f"[ckpt] {len(ckpts)} found, latest {ckpts[-1].name}")
        try:
            import torch
            if torch.cuda.is_available():
                # nvidia-smi for real VRAM (torch in new proc = 0)
                r = subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu","--format=csv,noheader"], capture_output=True, text=True, timeout=5)
                print(f"[gpu] {r.stdout.strip()}")
        except Exception as e:
            print(f"[gpu] {e}")
        time.sleep(10)
