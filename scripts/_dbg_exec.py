"""Get the FULL traceback of the kernel exec failure."""
import re
import sys
import traceback
from pathlib import Path

src = Path("kaggle/v3-fineweb/kernel.py").read_text(encoding="utf-8")
src = src.replace('OUT = Path("/kaggle/working/v3")',
                  'OUT = Path(r"C:/Temp/dkrun")')
src = src.replace('stage = Path("/kaggle/working/dataset")',
                  'stage = Path(r"C:/Temp/dkrun/ds")')
src = re.sub(r"^TARGET = \d+", "TARGET = 2000", src, flags=re.MULTILINE)

ns = {"__name__": "__not_main__", "__file__": "kernel.py"}
try:
    exec(compile(src, "kernel.py", "exec"), ns)
    print("module exec OK")
except Exception:
    traceback.print_exc()
