"""Thermal governor for laptop 3050 (66W, throttle ceiling ~87C).
Pauses training when hot, resumes when cool. In-process = no ckpt loss, no crash.
Zero impact when cool: one nvidia-smi query per optimizer step.
Usage: from thermal import guard; guard(log)  # inside opt-step block
"""
import os, subprocess, time

THERM_PAUSE = 82.0
THERM_RESUME = 70.0
POLL = 20


def temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def guard(log=print, pause=THERM_PAUSE, resume=THERM_RESUME):
    t = temp()
    if t is None or t < pause:
        return t
    log(f"  THERMAL: {t:.0f}C >= {pause:.0f}C - cooling (auto-resume at {resume:.0f}C)")
    while True:
        time.sleep(POLL)
        t = temp()
        if t is None or t <= resume:
            log(f"  THERMAL: {t:.0f}C - resumed")
            return t


class Pacer:
    """Adaptive thermal pacing: holds a steady target temp by micro-idling
    between optimizer steps. Self-tunes sleep from temp error. Smooth burn
    instead of sprint/rest cycles (higher duty, lower peak, no ckpt risk)."""

    def __init__(self, target=78.0, pace=0.0, adj=0.04, min_pace=0.0, max_pace=3.0):
        self.target = target
        self.pace = pace
        self.adj = adj
        self.min_pace = min_pace
        self.max_pace = max_pace

    def rest(self, log=print):
        if os.environ.get("XAI_PACER", "").lower() in ("off", "0", "no"):
            return
        t = temp()
        if t is None:
            time.sleep(self.pace)
            return
        if t > self.target + 2:
            self.pace = min(self.max_pace, self.pace + self.adj)
        elif t < self.target - 2:
            self.pace = max(self.min_pace, self.pace - self.adj)
        if self.pace > 0.01:
            time.sleep(self.pace)
        if t >= 86:                       # hard safety net (should not trigger)
            guard(log=log, pause=86, resume=74)
