"""Write the two screening workbooks for independent title-and-abstract screening by two authors.

Both workbooks hold the same records in the same order and nothing about any earlier screening decision,
so each reviewer judges every record alone. The abstracts come from the search records and from the cache of
abstracts filled from Semantic Scholar and Crossref. Many abstracts are copyrighted: keep the workbooks among
the authors and out of the public release.

Usage: python -I prisma_human_sheets.py <abstracts_extra.json> [out_dir]
       (default out_dir: Screening_Two_Authors/ in the project root; needs openpyxl)
"""
import json, re, sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "bib_sources"
extra = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "Screening_Two_Authors"

DECISIONS = ["Include", "Exclude", "Unsure"]
REASONS = ["Not a study", "Other forecast target", "No forecast ahead in time"]
KINDS = ["Primary study", "Review"]
NO_ABSTRACT = "[No abstract available. Judge on the title.]"

HEAD = ["No.", "Record ID", "Year", "Document type", "Venue", "Publisher library", "DOI", "Title", "Abstract",
        "Decision", "Exclusion reason", "Study kind", "Note"]
WIDTH = [6, 13, 6, 14, 24, 16, 14, 50, 90, 11, 22, 13, 25]

INSTRUCTIONS = [
    ("Screening workbook of reviewer {who}", True),
    ("", False),
    ("Purpose: independent title-and-abstract screening of the systematic search of the wind speed forecasting review.", False),
    ("Records: {n:,} records left after the removal of ineligible document types, non-English records and duplicates.", False),
    ("", False),
    ("How to screen", True),
    ("1. Work alone. Do not look at the workbook of the other reviewer until both are complete.", False),
    ("2. Read the title and the abstract on the sheet Records. Judge the record against the sheet Criteria.", False),
    ("3. Pick the Decision from the list: Include, Exclude or Unsure.", False),
    ("4. For Exclude, pick the first Exclusion reason that applies (order as on the sheet Criteria).", False),
    ("5. For Include, pick the Study kind: Primary study or Review.", False),
    ("6. Records without an abstract are judged on the title. Use Unsure when the title is not enough.", False),
    ("7. Unsure records and disagreements go to a consensus meeting of both reviewers.", False),
    ("8. Leave the other columns and the order of the rows unchanged. Save the file under its own name.", False),
    ("", False),
    ("Progress", True),
]


XML_BAD = re.compile("[^\u0009\u000a\u000d -퟿-�\U00010000-\U0010ffff]")


def clean(s):
    """Drop characters that XML 1.0 forbids (control characters, lone surrogates, U+FFFE and U+FFFF)."""
    return XML_BAD.sub("", ILLEGAL_CHARACTERS_RE.sub("", s or ""))


def criteria_rows():
    return [
        ("Include a record when both conditions hold", True),
        ("1. It reports a study: original research, a conference paper, a book chapter, a preprint or a review.", False),
        ("2. It forecasts wind speed (wind velocity, gusts, or speed and direction) of the near-surface or boundary-layer atmosphere ahead in time.", False),
        ("   Any horizon counts, from seconds to a season, at a point, turbine, wind farm, station, region or grid.", False),
        ("   Any application counts: wind energy, power systems, aviation at airports, shipping, railways, bridges, agriculture or meteorology.", False),
        ("   This covers statistical, machine learning, deep learning, hybrid and decomposition models.", False),
        ("   It covers numerical weather prediction, ensembles and machine learning weather models with their post-processing, correction, downscaling or verification of wind speed forecasts.", False),
        ("   It covers studies that forecast wind speed as a step toward wind power.", False),
        ("   It covers measure-correlate-predict and long-term wind resource prediction at a site, as well as seasonal and sub-seasonal forecasts.", False),
        ("When a record is ambiguous but most likely reports a wind speed forecast, include it.", False),
        ("", False),
        ("Exclude a record otherwise, with the first reason that applies", True),
        ("Not a study: editorial, news, call for papers, proceedings front matter, a bare abstract with no study, a table of contents, a data descriptor with no forecasting.", False),
        ("Other forecast target: the predicted quantity is not near-surface or boundary-layer wind speed. Examples: solar wind speed, tropical cyclone intensity or track, wind waves, storm surge, wind loads or structural responses, fire spread, pollution, evaporation, solar or PV power, wind power without a wind speed forecast, upper-air winds for flight routes, wind direction alone, wind tunnel or CFD flow fields.", False),
        ("No forecast ahead in time: spatial interpolation or mapping, gap filling, estimation of wind speed from satellite, radar, power output or other variables at the same time, reanalysis evaluation without forecasts, extreme-value or design wind speeds and return periods, climate projections of wind over decades, trend analysis of past winds.", False),
        ("", False),
        ("Study kind of an included record", True),
        ("Review: a review, survey or overview article. Primary study: every other included record.", False),
    ]


def text_sheet(ws, rows, width=150):
    ws.column_dimensions["A"].width = width
    for i, (txt, bold) in enumerate(rows, start=1):
        c = ws.cell(row=i, column=1, value=txt)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if bold:
            c.font = Font(bold=True, size=12)


def build(who, recs):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    rows = [(t.format(who=who, n=len(recs)), b) for t, b in INSTRUCTIONS]
    text_sheet(ins, rows)
    last = len(recs) + 1
    r = len(rows) + 1
    ins.cell(row=r, column=1, value=f'=COUNTA(Records!J2:J{last})&" of {len(recs):,} records have a decision"')
    ins.cell(row=r + 1, column=1, value=f'=COUNTIF(Records!J2:J{last},"Include")&" included, "&COUNTIF(Records!J2:J{last},"Exclude")&" excluded, "&COUNTIF(Records!J2:J{last},"Unsure")&" unsure"')

    cri = wb.create_sheet("Criteria")
    text_sheet(cri, criteria_rows())

    ws = wb.create_sheet("Records")
    ws.append(HEAD)
    fill = PatternFill("solid", fgColor="DDE7F2")
    for j, w in enumerate(WIDTH, start=1):
        col = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[col].width = w
        ws.cell(row=1, column=j).font = Font(bold=True)
        ws.cell(row=1, column=j).fill = fill
    for i, rec in enumerate(recs, start=1):
        ws.append([i, rec["rid"], rec["year"], rec["type"], clean(rec["venue"]), rec["library"],
                   rec["doi"], clean(rec["title"]), clean(rec["abstract"]), None, None, None, None])
        row = i + 1
        if rec["doi"]:
            ws.cell(row=row, column=7).hyperlink = "https://doi.org/" + rec["doi"]
            ws.cell(row=row, column=7).font = Font(color="1F4E99", underline="single")
        for j in (5, 8, 9, 13):
            ws.cell(row=row, column=j).alignment = Alignment(wrap_text=True, vertical="top")
        for j in (1, 2, 3, 4, 6, 7, 10, 11, 12):
            ws.cell(row=row, column=j).alignment = Alignment(vertical="top")
    for col, items in (("J", DECISIONS), ("K", REASONS), ("L", KINDS)):
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Pick from the list",
                            error="Choose one entry of the drop-down list.")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")
    ws.freeze_panes = "J2"
    ws.auto_filter.ref = f"A1:M{last}"
    wb.active = wb.index(ws)
    return wb


def main():
    inp = json.loads((SRC / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]
    recs = []
    for r in inp:
        ab = r.get("abstract") or (extra.get(r["id"]) or {}).get("abstract") or ""
        recs.append({"rid": r["id"].rsplit("/", 1)[-1], "year": r["year"], "type": r["type"],
                     "venue": r.get("venue") or "", "library": r["library"],
                     "doi": clean(r.get("doi") or "").replace("https://doi.org/", ""),
                     "title": r["title"] or "", "abstract": ab.strip() or NO_ABSTRACT})
    OUT.mkdir(parents=True, exist_ok=True)
    for who in ("A", "B"):
        p = OUT / f"Screening_Reviewer_{who}.xlsx"
        if p.exists():
            sys.exit(f"{p} exists already; move it away first so a filled workbook is never overwritten.")
    for who in ("A", "B"):
        p = OUT / f"Screening_Reviewer_{who}.xlsx"
        build(who, recs).save(p)
        print("written", p)
    n_abs = sum(r["abstract"] != NO_ABSTRACT for r in recs)
    print(f"{len(recs)} records, {n_abs} with an abstract, {len(recs) - n_abs} title alone")


if __name__ == "__main__":
    main()
