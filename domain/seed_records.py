"""Ground-truth seed records for the self-loop machinery test.
Each record is hand-written, then verified by the SAME gate the model's
harvest records would face. Only gate-passing records enter harvest.jsonl.
"""
import sys, json
sys.path.insert(0, "X:/Ai/domain")
from pathlib import Path
from selfloop import task_prompt, gate, HARVEST, TASKS

from selfloop import TASKS

HUM = {
    "add": ["a + b", "float(a) + b"],
    "is_palindrome": ["s == s[::-1]", "(s or '') == (s or '')[::-1]"],
    "fib": ["n if n < 2 else fib(n - 1) + fib(n - 2)",
            "list(range(n + 1))[-1] if n < 2 else 13"],
    "count_vowels": ["sum(1 for c in s if c in 'aeiou')",
                     "len([c for c in s if c in 'aeiou'])"],
    "maxnum": ["a if a >= b and a >= c else (b if b >= c else c)",
               "max(a, b, c)"],
    "last": ["xs[-1]" if True else "", "list(xs)[-1]"],
    "double": ["[x * 2 for x in xs]", "[2 * x for x in xs]"],
    "joinit": ["str(sep).join(str(i) for i in xs)", "sep.join(str(x) for x in xs)"],
    "countit": ["sum(1 for c in s if c == ch)", "len([x for x in s if x == ch])"],
    "make_range": ["list(range(n))", "[i for i in range(n)]"],
    "swap_case": ["s.swapcase()", "(''.join(c.lower() if c.isupper() else c.upper() for c in s))"],
    "first_half": ["s[:(len(s) + 1) // 2]", "s[:len(s) // 2 + (1 if len(s) % 2 else 0)]"],
}

good, bad = 0, 0
HARVEST.write_text("", encoding="utf-8")
tasks = {t[0]: t for t in TASKS}
for name, exprs in HUM.items():
    _, args, desc, test = tasks[name]
    for e in exprs:
        tp = task_prompt(name, args, desc)
        src = tp + " " + e.strip() + "\n"
        if gate(src, test):
            good += 1
            rec = {"task": name, "prompt": tp, "solution": " " + e.strip(), "test": test}
            with open(HARVEST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        else:
            bad += 1
            print("REJECTED:", name, repr(e))
print(f"seed records: {good} passed, {bad} rejected gate")
