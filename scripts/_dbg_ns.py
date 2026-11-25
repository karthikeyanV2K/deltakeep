"""Reproduce the exact failure: exec the Mix class with the kernel's namespace."""
import ast
import traceback
from dataclasses import dataclass
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)
mix_node = None
for node in tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "Mix":
        mix_node = node
        break

# exec the module-level code UP TO the Mix class, so we have the same
# namespace the kernel has
ns = {"__name__": "__x__", "__file__": "kernel.py"}
pre = ast.Module(body=[n for n in tree.body
                       if not (isinstance(n, ast.ClassDef)
                               and n.name == "Mix")][:60],
                 type_ignores=[])
ast.fix_missing_locations(pre)
try:
    exec(compile(pre, "kernel.py", "exec"), ns)
    print("module prefix exec OK")
except Exception as e:
    print("module prefix exec FAILED:", type(e).__name__, e)
    traceback.print_exc()

print()
print("is 'dict' shadowed in the namespace?", "dict" in ns,
      type(ns.get("dict")).__name__)
print("ns keys that could shadow:", [k for k in ns if k in
      ("dict", "list", "set", "tuple", "str", "int", "float", "bool")])

# now exec the Mix class alone in THAT namespace
mod = ast.Module(body=[mix_node], type_ignores=[])
ast.fix_missing_locations(mod)
try:
    exec(compile(mod, "kernel.py", "exec"), ns)
    print("Mix exec OK:", ns["Mix"]())
except Exception as e:
    print("Mix exec FAILED:", type(e).__name__, e)
    traceback.print_exc()
