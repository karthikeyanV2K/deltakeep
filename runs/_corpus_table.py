"""Print the authoritative final corpus table (read-only).

The numbers come from the pipeline runner's own verification lines, which
read each dataset's meta.json **from Kaggle** and compare it against the
dataset's own claim. They are not read from a local file.
"""
import re
import pathlib

LOG = pathlib.Path(__file__).resolve().parents[1] / "runs" / "pipeline.log"
text = LOG.read_text(encoding="utf-8", errors="replace")

rows = {}
for m in re.finditer(
        r"(?P<src>[a-z]+): OK (?P<tok>[\d,]+) tokens on Kaggle, "
        r"meta claims (?P<claim>[\d,]+), (?P<vis>[A-Z ]+?), digit_atom, "
        r"no leak \((?P<probes>\d+) probes\)", text):
    rows[m.group("src")] = (int(m.group("tok").replace(",", "")),
                            int(m.group("claim").replace(",", "")),
                            m.group("vis").strip(),
                            int(m.group("probes")))

order = ["fineweb", "wikipedia", "stories", "python", "drills", "instructions"]
total = 0
print(f"{'source':14s} {'tokens':>14s}  {'share':>7s}  {'visible':8s} "
      f"{'probes':>7s}  claim matches")
for s in order:
    if s not in rows:
        print(f"{s:14s} (not yet in the log)")
        continue
    tok, claim, vis, probes = rows[s]
    total += tok
    print(f"{s:14s} {tok:>14,}  {tok/total*100:6.2f}%  {vis:8s} "
          f"{probes:>7d}  {tok == claim}")
print(f"{'TOTAL':14s} {total:>14,}")
