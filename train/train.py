# Stage Q1: TRAIN — BF16 only on Ampere 3050 (NO FP8, fixed per audit F4)
# Fixes: crash/thermal (69C idle -> throttle), Valorant kill, 8-bit noise
# F4 FIX: 3050 = Ampere = no FP8. MLP stays BF16. FP8 only for future Hopper.

PRECISION = "bf16"  # weights + grads + acts, autocast
MLP_PRECISION = "bf16"  # F4 FIX: was fp8-e4m3, impossible on Ampere
OPTIMIZER = "adamw-fused"
ADAM_8BIT_AFTER = 2000  # NOT step 0 (fixes noise), switch on after warmup
LR = 3e-4
WARMUP = 2000
SEQ = 1024  # v1
BATCH = 2
GRAD_ACCUM = 16  # effective 32
GRAD_CKPT = True  # saves 60% VRAM, recompute on backward
CLIP = 1.0

# VRAM 150M: 300+300+300+2000 = 2.9GB = FITS 6GB batch 4
# Knock 20% throughput for thermal throttle: 4 days -> 5-6 days v2

CKPT_EVERY = 500  # mandatory, auto-resume
RESUME_AUTO = True  # Windows Update / WDDM / Valorant launch = dead run without this
CLOSE_GAMES = True  # while training, PC is appliance, no gaming
DATA_STREAM = "mmap"  # CPU 16GB streams, GPU cooks 1 batch

# MTP ablate at 100M tokens (fixes overpromise):
# Run WITH (0.6*L1+0.3*L2+0.1*L3) vs WITHOUT (L1 only), same data
# Keep MTP only if held-out eval wins. Realistic gain 1.5-2x, not 2.5x.
# Heads 2-3 may learn punctuation only = zero gain, drop them.
MTP_ABLATE_AT = 100_000_000
MTP_WEIGHTS = [0.6, 0.3, 0.1]

# v1: 100M tokens TinyStories+code, 1 week, THEN decide v2
# v2: 1.2B tokens, 4-6 days (thermal-adjusted), Chinchilla-optimal for 148M is ~3B (we underfeed, toy expected)
