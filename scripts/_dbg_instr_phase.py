"""Does iter_dataset with want_tokens=0 return immediately?

THE QUESTION
------------
The kernel's instructions phase does:
    want_instr_tokens = int(effective_target * mix.instructions)
which is 0 for a non-instructions kernel (mix.instructions = 0.0).
Then:
    for prompt, completion, tag in iter_dataset(
            want_tokens=want_instr_tokens, tok=tok, ...):

If iter_dataset with want_tokens=0 returns immediately, the loop is empty
and the build raises "no instruction data available - refusing to build".
That is the CORRECT behaviour for a non-instructions kernel... but it means
the fineweb kernel FAILS instead of building fineweb!

So the real question is: does the instructions phase SKIP when the budget
is 0, or does it fail? It must SKIP.

Let me check the actual code path.
"""
import ast
from pathlib import Path

src = Path("data/build_v3.py").read_text(encoding="utf-8")
tree = ast.parse(src)

# find the build() function and the instructions phase
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "build":
        body = ast.get_source_segment(src, node) or ""
        # find the instructions block
        i = body.find("want_instr_tokens")
        print("THE INSTRUCTIONS PHASE IN build():")
        print("-" * 66)
        print(body[i - 400:i + 1400])
        break
