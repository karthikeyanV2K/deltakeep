"""Find WHICH Mix field breaks the dataclass."""
import ast
import re
from dataclasses import dataclass
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)
mix_node = None
for node in tree.body:
    if isinstance(node, ast.ClassDef) and node.name == "Mix":
        mix_node = node
        break

print("Mix fields (from the AST):")
for stmt in mix_node.body:
    if isinstance(stmt, ast.AnnAssign) and stmt.target is not None:
        name = stmt.target.id
        ann = ast.unparse(stmt.annotation)
        default = (ast.unparse(stmt.value) if stmt.value else "<required>")
        print(f"  {name:32s} {ann:40s} = {default}")

# now try each field alone
print()
print("testing each annotation alone:")
ns = {"dataclass": dataclass}
for stmt in mix_node.body:
    if isinstance(stmt, ast.AnnAssign) and stmt.target is not None:
        ann = ast.unparse(stmt.annotation)
        code = (f"from dataclasses import dataclass\n"
                f"@dataclass\nclass T:\n    f: {ann} = None\n")
        try:
            exec(code, dict(ns))
            ok = "ok"
        except Exception as e:
            ok = f"FAILED {type(e).__name__}: {e}"
        if ok != "ok":
            print(f"  {stmt.target.id:32s} {ann:40s} {ok}")
