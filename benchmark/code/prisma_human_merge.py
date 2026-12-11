"""Merge the two independent screening workbooks, measure agreement and settle disagreements by consensus.

Step 1  python -I prisma_human_merge.py A.xlsx B.xlsx
        Checks that both workbooks are complete, reports the agreement and Cohen's kappa, and writes
        Screening_Consensus.xlsx with every record that needs a joint decision: a disagreement on inclusion,
        an Unsure, or a disagreement on the exclusion reason or the study kind.
Step 2  python -I prisma_human_merge.py A.xlsx B.xlsx --consensus Screening_Consensus.xlsx
        After both reviewers have filled the Final columns of the consensus workbook, writes
          bib_sources/prisma_human_decisions.json      final decision, reason and kind of every record
          benchmark/results/prisma_human_screening.json agreement, kappa and every count of the flow diagram
Options --out DIR writes every output to DIR instead (for tests); --interim reports agreement on the rows
        that both reviewers have finished and writes nothing.
Needs openpyxl.
"""
import argparse, collections, json, sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
REASON = {"Not a study": "not_study", "Other forecast target": "other_target",
          "No forecast ahead in time": "not_forecast"}
KIND = {"Primary study": "primary", "Review": "review"}
DECISIONS = {"Include", "Exclude", "Unsure"}


def read_sheet(path):
    ws = load_workbook(path, read_only=True, data_only=True)["Records"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    col = {h: head.index(h) for h in head if h}
    out = collections.OrderedDict()
    for r in rows:
        if r[col["Record ID"]] is None:
            continue
        d = (r[col["Decision"]] or "").strip() or None
        out[str(r[col["Record ID"]])] = {
            "no": r[col["No."]], "title": r[col["Title"]], "abstract": r[col["Abstract"]], "doi": r[col["DOI"]],
            "decision": d, "reason": (r[col["Exclusion reason"]] or "").strip() or None,
            "kind": (r[col["Study kind"]] or "").strip() or None, "note": r[col["Note"]] or ""}
    return out


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def problems(name, recs):
    bad = []
    for rid, r in recs.items():
        if r["decision"] not in DECISIONS:
            bad.append(f"{name} No. {r['no']}: decision missing or not in the list")
        elif r["decision"] == "Exclude" and r["reason"] not in REASON:
            bad.append(f"{name} No. {r['no']}: exclusion without a reason")
    return bad


def needs_consensus(a, b):
    if "Unsure" in (a["decision"], b["decision"]) or a["decision"] != b["decision"]:
        return "decision"
    if a["decision"] == "Exclude" and a["reason"] != b["reason"]:
        return "reason"
    if a["decision"] == "Include" and a["kind"] != b["kind"]:
        return "kind"
    return None


def write_consensus(path, A, B, todo):
    wb = Workbook()
    ws = wb.active
    ws.title = "Consensus"
    head = ["No.", "Record ID", "Issue", "Title", "Abstract", "DOI", "Decision A", "Reason A", "Kind A",
            "Decision B", "Reason B", "Kind B", "Final decision", "Final reason", "Final kind", "Note"]
    widths = [6, 13, 9, 45, 80, 14, 10, 20, 12, 10, 20, 12, 12, 22, 13, 25]
    ws.append(head)
    for j, w in enumerate(widths, start=1):
        c = ws.cell(row=1, column=j)
        ws.column_dimensions[c.column_letter].width = w
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDE7F2")
    for rid, issue in todo:
        a, b = A[rid], B[rid]
        pre_d = a["decision"] if issue != "decision" else None  # decision agreed: prefill it
        ws.append([a["no"], rid, issue, a["title"], a["abstract"], a["doi"], a["decision"], a["reason"], a["kind"],
                   b["decision"], b["reason"], b["kind"], pre_d, None, None, ""])
        for j in (4, 5):
            ws.cell(row=ws.max_row, column=j).alignment = Alignment(wrap_text=True, vertical="top")
    last = ws.max_row
    for col, items in (("M", ["Include", "Exclude"]), ("N", list(REASON)), ("O", list(KIND))):
        dv = DataValidation(type="list", formula1='"' + ",".join(items) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{max(last, 2)}")
    ws.freeze_panes = "M2"
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--consensus"); ap.add_argument("--out"); ap.add_argument("--interim", action="store_true")
    args = ap.parse_args()
    A, B = read_sheet(args.a), read_sheet(args.b)
    if list(A) != list(B):
        sys.exit("The two workbooks hold different records or a different order of rows.")

    if args.interim:
        ids = [i for i in A if A[i]["decision"] in DECISIONS and B[i]["decision"] in DECISIONS]
        if not ids:
            sys.exit("No record has a decision from both reviewers yet.")
        da = ["Exclude" if A[i]["decision"] == "Exclude" else "Include" for i in ids]
        db = ["Exclude" if B[i]["decision"] == "Exclude" else "Include" for i in ids]
        agree = sum(x == y for x, y in zip(da, db))
        print(f"interim: {len(ids)} records by both, agreement {agree}/{len(ids)}, kappa {kappa(da, db):.2f}")
        return

    bad = problems("A", A) + problems("B", B)
    if bad:
        print(f"{len(bad)} rows need attention before the merge:")
        print("\n".join(bad[:40]))
        sys.exit(1)

    ids = list(A)
    # agreement on inclusion; Unsure counts as Include, because ambiguous records are kept by the criteria
    da = ["Exclude" if A[i]["decision"] == "Exclude" else "Include" for i in ids]
    db = ["Exclude" if B[i]["decision"] == "Exclude" else "Include" for i in ids]
    agree = sum(x == y for x, y in zip(da, db))
    k = kappa(da, db)
    todo = [(i, needs_consensus(A[i], B[i])) for i in ids]
    todo = [(i, t) for i, t in todo if t]
    print(f"{len(ids)} records; agreement on inclusion {agree}/{len(ids)} ({100 * agree / len(ids):.1f}%), "
          f"Cohen's kappa {k:.2f}; {len(todo)} records need a joint decision "
          f"({collections.Counter(t for _, t in todo)})")

    out = Path(args.out) if args.out else None
    cpath = Path(args.consensus) if args.consensus else (out or Path(args.a).parent) / "Screening_Consensus.xlsx"
    if not args.consensus:
        if cpath.exists():
            sys.exit(f"{cpath} exists already; pass it with --consensus or move it away.")
        write_consensus(cpath, A, B, todo)
        print("written", cpath, "- fill the Final columns together, then rerun with --consensus")
        return

    ws = load_workbook(cpath, read_only=True, data_only=True)["Consensus"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    col = {h: head.index(h) for h in head if h}
    final = {}
    for r in rows:
        if r[col["Record ID"]] is None:
            continue
        final[str(r[col["Record ID"]])] = (r[col["Final decision"]], r[col["Final reason"]], r[col["Final kind"]])
    missing = [i for i, _ in todo if i not in final]
    unsettled = [i for i, _ in todo if i in final and (final[i][0] not in ("Include", "Exclude")
                 or (final[i][0] == "Exclude" and final[i][1] not in REASON))]
    if missing or unsettled:
        sys.exit(f"Consensus workbook incomplete: {len(missing)} records missing, {len(unsettled)} without a final "
                 "decision or exclusion reason.")

    rows_out = []
    for i in ids:
        if i in final:
            d, rs, kd = final[i]
            agreed = False
        else:
            d, rs, kd, agreed = A[i]["decision"], A[i]["reason"], A[i]["kind"], True
        rows_out.append({"id": i, "decision": d.lower(), "reason": REASON.get(rs) if d == "Exclude" else None,
                         "kind": KIND.get(kd) if d == "Include" else None, "agreed_without_meeting": agreed})

    inc = [r for r in rows_out if r["decision"] == "include"]
    exc = [r for r in rows_out if r["decision"] == "exclude"]
    summary = {
        "screened": len(rows_out),
        "agreement_inclusion": agree, "kappa_inclusion": round(k, 3),
        "unsure_a": sum(A[i]["decision"] == "Unsure" for i in ids),
        "unsure_b": sum(B[i]["decision"] == "Unsure" for i in ids),
        "settled_by_consensus": len(todo),
        "settled_by_consensus_by_issue": dict(collections.Counter(t for _, t in todo)),
        "excluded": len(exc), "excluded_by_reason": dict(collections.Counter(r["reason"] for r in exc)),
        "included": len(inc), "included_primary": sum(r["kind"] == "primary" for r in inc),
        "included_reviews": sum(r["kind"] == "review" for r in inc),
        "included_kind_missing": sum(r["kind"] is None for r in inc),
    }
    llm_path = ROOT / "bib_sources" / "prisma_screening_decisions.json"
    if llm_path.exists():  # how the earlier automated screen compares with the final human decisions
        llm = {r["id"].rsplit("/", 1)[-1]: r["decision"] for r in json.loads(llm_path.read_text(encoding="utf-8"))}
        both = [r for r in rows_out if r["id"] in llm]
        summary["automated_screen_agreement"] = sum(llm[r["id"]] == r["decision"] for r in both)
        summary["included_by_authors_not_automated"] = [r["id"] for r in both if r["decision"] == "include" and llm[r["id"]] == "exclude"]
        summary["excluded_by_authors_not_automated"] = [r["id"] for r in both if r["decision"] == "exclude" and llm[r["id"]] == "include"]
    dec_path = (out or ROOT / "bib_sources") / "prisma_human_decisions.json"
    sum_path = (out or ROOT / "benchmark" / "results") / "prisma_human_screening.json"
    dec_path.write_text(json.dumps(rows_out, ensure_ascii=False, indent=1), encoding="utf-8")
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("written", dec_path, "and", sum_path)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, list)}, indent=1))
    for k_ in ("included_by_authors_not_automated", "excluded_by_authors_not_automated"):
        if k_ in summary:
            print(k_, len(summary[k_]))


if __name__ == "__main__":
    main()
