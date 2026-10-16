# Stage 0: DATA — u16 ids + dedup + mmap (CPU 16GB, never load all)
# Fixes: garbage vocab (no xml), time killer (clean once)

VOCAB_SIZE = 32000
ID_DTYPE = "u16"  # 50% save vs u32, vocab 32k fits
DEDUP_HASH = "blake2b-64"  # skip duplicate docs, don't train twice
MMAP_DIR = "X:\\Ai\\data\\mmap"  # stream to GPU, CPU RAM stays <10GB
MAX_LEN = 1024  # v1 milestone, 2048 for v2
STREAM_BATCH_TOKENS = 2048  # 2 x 1024 per GPU batch

# Sources v1 (100M tokens, 1 week):
# - TinyStories 80M (clean, short, proves fluency)
# - Python small 20M (code mix, proves code)
# NO enwik XML. NO medical. NO www/bgcolor garbage.

# Sources v2 (1.2B tokens, 4-5 days):
# - FineWeb-edu 600M + Python+Repos 300M + Math 200M + notes 100M
# - 5% generic replay kept for domain stage

HELD_OUT_TOKENS = 10000  # fixed 10k, same for retention vs SDPA fight
TOKENIZER_SAME_BOTH = True  # fair fight rule: same tokenizer, same data
