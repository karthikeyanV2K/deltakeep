"""Print the authoritative final corpus table, from the pipeline runner's own
verification lines.

The runner reads each dataset's meta.json **from Kaggle** and compares it
against the dataset's own claim; it also verifies visibility, the digit-atom
property and the leak detector. These are not local files.

Read-only.
"""
import re
import pathlib

LOG = pathlib.Path(__file__).resolve().parents[1] / "runs" / "pipeline.log"
text = LOG.read_text(encoding="utf-8", errors="replace")

rows = {}
for m in re.finditer(
        r"(?P<src>[a-z]+):\s+OK\s+(?P<tok>[\d,]+)\s+tokens on Kaggle,\s*"
        r"meta claims (?P<claim>[\d,]+),\s*(?P<vis>[A-Z ]+?),\s*digit_atom,\s*"
        r"no leak \((?P<probes>\d+) probes\)", text):
    rows[m.group("src")] = (int(m.group("tok").replace(",", "")),
                            int(m.group("claim").replace(",", "")),
                            m.group("vis").strip(),
                            int(m.group("probes")))

order = ["fineweb", "wikipedia", "stories", "python", "drills", "instructions"]
total = sum(rows[s][0] for s in order if s in rows)
print(f"{'source':14s} {'tokens':>14s}  {'share':>7s}  {'visible':8s} "
      f"{'probes':>7s}  claim matches")
for s in order:
    if s not in rows:
        print(f"{s:14s} (not yet in the log)")
        continue
    tok, claim, vis, probes = rows[s]
    print(f"{s:14s} {tok:>14,}  {tok/total*100:6.2f}%  {vis:8s} "
          f"{probes:>7d}  {tok == claim}")
print(f"{'TOTAL':14s} {total:>14,}")
