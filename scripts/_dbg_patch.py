"""Check whether the patch_network patch actually takes effect."""
import ast
import re
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)
guard_line = 0
for node in tree.body:
    if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
        guard_line = max(guard_line, node.lineno)
lines = src.splitlines(keepends=True)
pre_src = "".join(lines[:guard_line - 1])

ns = {"__name__": "__x__", "__file__": "kernel.py"}
exec(compile(pre_src, "kernel.py", "exec"), ns)

print("names present:", [n for n in
                         ("iter_dataset", "iter_fineweb", "iter_wikipedia",
                          "iter_stories", "iter_stacksmol", "collect_python",
                          "main", "build", "Mix")
                         if n in ns])

print()
print("iter_dataset signature:")
import inspect
try:
    print(" ", inspect.signature(ns["iter_dataset"]))
except Exception as e:
    print("  ", e)

print()
print("which main is defined?")
m = ns["main"]
try:
    print(" ", inspect.getsource(m)[:300])
except Exception as e:
    print("  (no source)", e)

print()
print("is the LAST main the driver?")
mains = [n for n in tree.body
         if isinstance(n, ast.FunctionDef) and n.name == "main"]
for i, n in enumerate(mains):
    body = ast.get_source_segment(src, n) or ""
    print(f"  main #{i} at line {n.lineno}: "
          f"has_isolation={'setattr(mix, _k, 0.0)' in body} "
          f"has_build={'build(mix, OUT, TARGET' in body}")
print(f"  the module's main() resolves to the LAST one: "
      f"{mains[-1].lineno}")
