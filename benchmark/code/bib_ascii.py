"""Replace non-ASCII characters in BibTeX files by LaTeX escapes (in place).
Usage: python -I bib_ascii.py file.bib [...]"""
import sys, unicodedata
from pathlib import Path

MAP = {"ñ": r"{\~n}", "Ø": r"{\O}", "ø": r"{\o}", "Å": r"{\AA}", "å": r"{\aa}", "æ": r"{\ae}", "Æ": r"{\AE}",
       "ß": r"{\ss}", "ł": r"{\l}", "Ł": r"{\L}", "–": "--", "—": "---", "’": "'", "‘": "`", "“": "``", "”": "''",
       " ": "~"}
ACC = {"́": "'", "̀": "`", "̈": '"', "̂": "^", "̃": "~", "̧": "c ", "̌": "v ",
       "̆": "u ", "̊": "r "}


def esc(ch):
    if ch in MAP:
        return MAP[ch]
    d = unicodedata.normalize("NFD", ch)
    if len(d) == 2 and d[1] in ACC:
        base = "\\i" if d[0] == "i" else d[0]
        return "{\\" + ACC[d[1]] + base + "}" if not ACC[d[1]].endswith(" ") else "{\\" + ACC[d[1]] + base + "}"
    return ch


for f in sys.argv[1:]:
    p = Path(f)
    t = "".join(esc(c) if ord(c) > 127 else c for c in p.read_text(encoding="utf-8"))
    p.write_text(t, encoding="utf-8")
    print(f, "remaining non-ASCII:", sorted({c for c in t if ord(c) > 127}))
