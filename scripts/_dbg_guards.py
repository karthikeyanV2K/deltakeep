"""Which main() does the __main__ guard call - and is the ISOLATION print there?"""
import ast
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)

print("top-level If statements (the guards):")
for node in tree.body:
    if isinstance(node, ast.If):
        body = ast.get_source_segment(src, node) or ""
        print(f"  line {node.lineno}: {ast.unparse(node.test)[:50]}")
        print(f"      body: {body.strip()[:120]}")
        print()

print("main definitions:")
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "main":
        body = ast.get_source_segment(src, node) or ""
        print(f"  line {node.lineno}: len={len(body)} "
              f"has_ISOLATION_print={'ISOLATION SRC=' in body} "
              f"has_isolation={'setattr(mix, _k, 0.0)' in body}")

print()
print("The LAST main definition wins for the name lookup.")
print("But a guard that appears BEFORE the last def will call the OLD one!")
