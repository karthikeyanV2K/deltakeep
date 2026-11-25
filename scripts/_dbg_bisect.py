"""Bisect: exec the module statement-by-statement to find the failure point."""
import ast
import traceback
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)
ns = {"__name__": "__x__", "__file__": "kernel.py"}

for i, node in enumerate(tree.body):
    mod = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(mod)
    try:
        exec(compile(mod, "kernel.py", "exec"), ns)
    except Exception as e:
        print(f"FAILED at statement {i} (line {node.lineno}): "
              f"{type(node).__name__}")
        print(f"  {type(e).__name__}: {e}")
        try:
            print("  source:", ast.unparse(node)[:200])
        except Exception:
            print("  source: <unparseable>")
        traceback.print_exc()
        break
else:
    print("all statements exec OK")
