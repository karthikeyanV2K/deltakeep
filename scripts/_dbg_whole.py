"""Test: exec the whole module vs. statement-by-statement."""
import ast
import traceback
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")

print("--- whole module, __name__='__not_main__' ---")
ns = {"__name__": "__not_main__", "__file__": "kernel.py"}
try:
    exec(compile(src, "kernel.py", "exec"), ns)
    print("  OK")
except Exception as e:
    print(f"  FAILED {type(e).__name__}: {e}")
    traceback.print_exc()

print()
print("--- same but with __name__ set AFTER compile ---")
code = compile(src, "kernel.py", "exec")
ns2 = {"__name__": "__not_main__", "__file__": "kernel.py"}
try:
    exec(code, ns2)
    print("  OK")
except Exception as e:
    print(f"  FAILED {type(e).__name__}: {e}")

print()
print("--- does the file have a __main__ guard? ---")
tree = ast.parse(src)
for node in tree.body:
    if isinstance(node, ast.If):
        print("  IF at line", node.lineno, ":",
              ast.unparse(node.test)[:60])
