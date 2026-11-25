"""Is the iter_dataset wrapper actually applied in the generated kernel?"""
import ast
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
tree = ast.parse(src)

# find the wrapper block
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "_ITER_FOR_SOURCE":
                print("_ITER_FOR_SOURCE:")
                for k, v in zip(node.value.keys, node.value.values):
                    print(f"   {ast.unparse(k):16s} -> {ast.unparse(v)}")

print()
# is there a loop that wraps iter_dataset?
for node in tree.body:
    if isinstance(node, ast.For):
        body = ast.get_source_segment(src, node) or ""
        if "iter_" in body and "globals()" in body:
            print("the wrapping loop:")
            print(body[:900])
            break

print()
# exec and check
ns = {"__name__": "__x__", "__file__": "k"}
guard = 0
for n in tree.body:
    if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test):
        guard = max(guard, n.lineno)
lines = src.splitlines(keepends=True)
exec(compile("".join(lines[:guard - 1]), "k", "exec"), ns)

print("after exec, with SRC='fineweb':")
for name in ("iter_fineweb", "iter_wikipedia", "iter_stories",
             "iter_stacksmol", "iter_dataset"):
    fn = ns.get(name)
    if fn is None:
        print(f"   {name:20s} MISSING")
        continue
    # call it with a tiny cap and see if it yields anything
    try:
        got = list(fn(1))
    except Exception as e:
        got = f"<{type(e).__name__}>"
    print(f"   {name:20s} yields {len(got) if isinstance(got, list) else got}")
