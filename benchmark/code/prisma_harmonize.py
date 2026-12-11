"""Flag horizon codes that may rest on a data resolution alone.

The screening agents received a clarification midway: a data resolution ("hourly data", "daily wind speed")
without a stated lead time or number of steps is not a lead time. This script lists every record coded
horizon "time" whose title and abstract contain no explicit lead-time phrase, and every record that mentions
multi-step forecasts without being coded "steps" or "time". The flagged records are then re-coded under the
clarified rule (see prisma_analyse.py, which applies bib_sources/prisma_horizon_recheck.json).

Usage: python -I prisma_harmonize.py <screen_out dir> <abstracts.json> <out list.txt>
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNIT = r"(?:s|sec|secs|seconds?|min|mins|minutes?|h|hr|hrs|hours?|d|days?|weeks?|months?|years?)"
LEAD = re.compile("|".join([
    rf"\d+(?:\.\d+)?\s*(?:-|–|to|and|,|or)?\s*(?:\d+(?:\.\d+)?\s*)?{UNIT}\b\s*(?:-|\s)?(?:ahead|in advance|horizon|lead|later|into the future|forecast horizon)",
    r"(?:second|minute|hour|day|week|month|year)s?[- ]ahead",
    r"(?:lead|forecast|prediction|forecasting)[- ](?:time|horizon)s?",
    r"\bhorizons? (?:of|from|up to|ranging|between)",
    r"next\s+(?:\d+|one|two|three|four|five|six|twelve|twenty-four|several|few)?\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)",
    r"\b(?:intraday|intra-day|day-ahead|hour-ahead|week-ahead|month-ahead|seasonal|sub-?seasonal)\b",
    r"\bt\s*\+\s*\d",
    rf"up to \d+\s*{UNIT}\b",
    rf"\d+\s*{UNIT}\b\s*(?:-|\s)?(?:ahead|later)",
    r"\d+\s*(?:-|\s)?steps?(?:[- ]ahead)?",
    r"(?:one|two|three|four|five|six|single)[- ]steps?",
]), re.I)
MULTI = re.compile(r"multi-?step|multiple[- ]step|multi-?horizon", re.I)


def load(out_dir, pattern):
    rows = {}
    for f in sorted(Path(out_dir).glob(pattern)):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                d = json.loads(ln)
                rows[d["id"].strip()] = d
    return rows


def main():
    out_dir, abs_path, out_list = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    recs = {r["id"].rsplit("/", 1)[-1]: r for r in json.loads(
        (ROOT / "bib_sources" / "prisma_screening_input.json").read_text(encoding="utf-8"))["records"]}
    extra = json.loads(abs_path.read_text(encoding="utf-8"))
    flagged = {}
    for tag, pattern in (("main", "b??_p??.jsonl"), ("validation", "v_p??.jsonl")):
        for i, d in load(out_dir, pattern).items():
            if d["decision"] != "include":
                continue
            r = recs[i]
            text = (r["title"] or "") + " " + (r["abstract"] or (extra.get(r["id"]) or {}).get("abstract") or "")
            if d["horizon"] == "time" and not LEAD.search(text):
                flagged.setdefault(tag, []).append(i)
            elif d["horizon"] in ("none", "label") and MULTI.search(text):
                flagged.setdefault(tag, []).append(i)
    out_list.write_text(json.dumps(flagged, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in flagged.items()})


if __name__ == "__main__":
    main()
