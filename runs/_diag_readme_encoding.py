"""Diagnose the README's mojibake without printing anything secret."""
import pathlib

p = pathlib.Path(__file__).resolve().parents[1] / "README.md"
raw = p.read_bytes()
print(f"bytes: {len(raw)}")
print(f"first 4 bytes: {raw[:4]!r}")
print(f"has BOM      : {raw[:3] == b'\\xef\\xbb\\xbf'}")
try:
    s = raw.decode("utf-8")
    print("decodes as utf-8: True")
except UnicodeDecodeError as e:
    print(f"decodes as utf-8: False -> {e}")
    s = raw.decode("cp1252", errors="replace")

bad = [(i, ch) for i, ch in enumerate(s) if ch == "\ufffd"]
print(f"U+FFFD replacement chars: {len(bad)}")
for i, _ in bad[:8]:
    print(f"   at char {i}: ...{s[max(0,i-35):i+25]!r}...")
if bad:
    print()
    print("A U+FFFD means bytes were decoded with the WRONG codec and the")
    print("information is already lost in the FILE - re-encoding cannot")
    print("recover it. The fix is to rewrite those characters from context.")
