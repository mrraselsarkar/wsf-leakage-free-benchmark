"""Check manuscript prose against the authors' style rules.

Usage: python -I check_style.py <file.tex>
Reports banned words, sentences with more than two commas, parenthesised Table/Fig references,
and abbreviations defined more than once. LaTeX comments, math, citations and table bodies with
numeric content are stripped before checking.
"""
import re, sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
src = re.sub(r"(?<!\\)%.*", "", src)                                     # comments
body = src.split("\\begin{document}", 1)[-1]
body = re.sub(r"\\begin\{(tabular\*?|tabularx|tikzpicture|equation\*?|align\*?)\}.*?\\end\{\1\}", " ", body, flags=re.S)
body = re.sub(r"\$[^$]*\$", " MATH ", body)
body = re.sub(r"\\(cite|ref|eqref|label|includegraphics|input|url|bibliography|bibliographystyle)(\[[^\]]*\])?\{[^}]*\}", " X ", body)
body = re.sub(r"\\[a-zA-Z]+\*?", " ", body)
body = re.sub(r"[{}~]", " ", body)
body = re.sub(r"\s+", " ", body)

banned = re.compile(r"\b(only|therefore|we|I|they|do not|did not|don't|didn't)\b", re.I)
problems = 0
for m in banned.finditer(body):
    w = m.group(0)
    if w == "I" or w.lower() != "i":
        ctx = body[max(0, m.start() - 60): m.end() + 60]
        if w.lower() == "i" and w != "I":
            continue
        print(f"BANNED '{w}': ...{ctx}...")
        problems += 1

sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", body)
for s in sentences:
    s_clean = re.sub(r"\d,\d{3}", "", s)
    if s_clean.count(",") > 2:
        print(f"COMMAS {s_clean.count(',')}: {s.strip()[:220]}")
        problems += 1

for m in re.finditer(r"\((Table|Fig\.|Figure)[^)]*\)", src):
    print(f"PAREN-REF: {m.group(0)}")
    problems += 1

defs = re.findall(r"\(([A-Z][A-Za-z0-9\-]*[A-Z][A-Za-z0-9\-]*)\)", body)
seen = {}
for d in defs:
    seen[d] = seen.get(d, 0) + 1
for d, c in seen.items():
    if c > 1:
        print(f"ABBREV defined {c}x: ({d})")
        problems += 1
print(f"\n{problems} issue(s)")
