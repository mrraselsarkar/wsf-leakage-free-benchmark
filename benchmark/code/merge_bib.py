"""Build ref-revised.bib: entries from the verified new files override old ones with the same key.

Usage: python -I merge_bib.py <old.bib> <out.bib> <new1.bib> [new2.bib ...]
Keeps every old entry (BibTeX includes cited keys only), replaces any key that a new file defines,
and drops old keys listed in DROP (duplicates of verified entries under another key).
"""
import re, sys
from pathlib import Path

DROP = set()
# verified entries stored under a new key that duplicate an old key: keep the verified fields, old key name
RENAME = {"wang2021dnnreview": "wang2021review", "dragomiretskiy2014vmd": "vmd"}


def entries(text):
    out = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        start = m.start()
        depth, i = 0, text.index("{", start)
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out[m.group(2)] = text[start:i + 1]
    return out


old = entries(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))
new = {}
for f in sys.argv[3:]:
    if Path(f).exists():
        new.update(entries(Path(f).read_text(encoding="utf-8")))
for a, b in RENAME.items():
    if a in new:
        new[b] = re.sub(r"(@\w+\s*\{\s*)" + re.escape(a) + r"\s*,", r"\g<1>" + b + ",", new.pop(a), count=1)
merged = {k: v for k, v in old.items() if k not in DROP}
replaced = sorted(k for k in new if k in merged)
merged.update({k: v for k, v in new.items() if k not in DROP})
Path(sys.argv[2]).write_text("\n\n".join(merged[k] for k in merged) + "\n", encoding="utf-8")
print(f"old {len(old)}, new {len(new)}, merged {len(merged)}; replaced old keys: {replaced}")
