import sys
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
sys.path.insert(0, "X:/Ai/domain")
import numpy as np
from selfloop import make_sampler, generate_expr, task_prompt, TOKENIZER, gate

m = make_sampler()
py = np.memmap("X:/Ai/domain/data/python_u16.bin", dtype=np.uint16, mode="r")
tests = [
    ("add", "a, b", "Return the sum of a and b.", "assert add(2, 3) == 5"),
    ("last", "xs", "Return the last element of list xs.", "assert last([1, 2, 3]) == 3"),
    ("countit", "s, ch", "Return how many times character ch appears in string s.",
     "assert countit('aba', 'a') == 2"),
]
rng = np.random.default_rng(5)
for name, args, desc, test in tests:
    tp = task_prompt(name, args, desc)
    ok_c = 0
    for i in range(4):
        s = int(rng.integers(0, len(py) - 2049))
        primer = [int(v) for v in py[s:s + 2048]]
        e = generate_expr(m, TOKENIZER, tp, temp=0.7, topk=20, primer_ids=primer)
        g = gate(tp + e + "\n", test)
        ok_c += g
        print(name, "->", repr(e[:60]), "| gate:", g)
    print(name, "yield:", ok_c, "/4")
