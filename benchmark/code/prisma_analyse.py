"""Merge the screening decisions, code method families and count everything for the PRISMA flow diagram.

Inputs
  bib_sources/prisma_screening_input.json   records left for screening (prisma_prepare.py)
  <screen_out>/b??_p??.jsonl                decisions of the eight screening agents (PROTOCOL in the code release)
  <screen_out>/v_p??.jsonl                  blind second screening of a random sample of 300 records
  <abstracts.json>                          abstracts filled from Semantic Scholar and Crossref (not released)
Outputs
  bib_sources/prisma_screening_decisions.json  one row per screened record, with decision, reason and codes
  results/prisma_summary.json                   every count used in Fig. 1, Section 3 and Table 2

Usage: python -I prisma_analyse.py <screen_out dir> <abstracts.json>
"""
import collections, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC, RES = ROOT / "bib_sources", ROOT / "benchmark" / "results"
out_dir, abs_path = Path(sys.argv[1]), Path(sys.argv[2])

FAMILY_RX = {  # keyword rules on title and abstract; a record can match several
    "ml_weather": r"graphcast|pangu|fourcastnet|\baifs\b|gencast|fuxi|fengwu|aurora|machine[- ]learning weather|ai weather|data-driven weather",
    "foundation": r"foundation model|large language model|\bllms?\b|\bgpt|chronos|timesfm|moirai|lag-llama|timegpt|zero-shot",
    "nwp": r"\bnwp\b|numerical weather|\bwrf\b|mesoscale model|ecmwf|\bgfs\b|ensemble prediction system|model output statistics|\bmos\b|post-?process|downscal|harmonie|cosmo|\bicon\b|weather research and forecasting",
    "decomposition": r"\bc?eemdan\b|iceemdan|\beemd\b|\bemd\b|\bvmd\b|\bsvmd\b|wavelet|empirical mode|variational mode|singular spectrum|decompos",
    "deep": r"\blstm|\bgru\b|bigru|\bcnn|convolutional|\btcn\b|temporal convolution|transformer|informer|autoformer|deep learning|deep neural|recurrent neural|\brnn\b|autoencoder|deep belief|graph neural|\bgnn\b|\bgcn\b|n-beats|attention mechanism|self-attention",
    "ml": r"support vector|\bsvr\b|\bsvm\b|random forest|gradient boost|xgboost|lightgbm|catboost|extreme learning|\belm\b|neural network|\bann\b|\bmlp\b|multilayer perceptron|k-nearest|\bknn\b|gaussian process|regression tree|anfis|neuro-fuzzy|fuzzy|machine learning|back ?propagation|\bbpnn\b|radial basis",
    "statistical": r"\barima\b|\barma\b|sarima|\barimax\b|autoregress|kalman|markov|exponential smoothing|holt|garch|copula|bayesian|state space|linear regression|time series model|box-jenkins",
    "metaheuristic": r"metaheuristic|meta-heuristic|swarm|genetic algorithm|grey wolf|gray wolf|whale optimi|sparrow|dragonfly|\bpso\b|\bgwo\b|\bwoa\b|bat algorithm|firefly|cuckoo|harris hawk|dung beetle|salp|chimp|sine cosine|differential evolution|marine predator|slime mould|arithmetic optimi|aquila|crow search|moth|optimi[sz]ation algorithm|evolutionary algorithm|bio-inspired|nature-inspired",
    "probabilistic": r"probabilistic|prediction interval|quantile|density forecast|uncertainty quantif|interval forecast|conformal|\bcrps\b|ensemble forecast",
    "persistence": r"persistence|\bnaive\b(?![\s-]+bayes)|naïve(?![\s-]+bayes)",  # "naive Bayes" is a classifier
    "spatial": r"spatio-?temporal|spatial|multi-?site|neighbo|graph|upstream",
}
FAMILY_RX = {k: re.compile(v, re.I) for k, v in FAMILY_RX.items()}
# main family: the first match in this order
MAIN_ORDER = [("ml_weather", "ML weather model"), ("foundation", "Foundation model or LLM"),
              ("nwp", "NWP and post-processing"), ("decomposition", "Decomposition hybrid"),
              ("deep", "Deep learning"), ("ml", "Machine learning"), ("statistical", "Statistical")]


def load_decisions(pattern):
    rows = {}
    for f in sorted(out_dir.glob(pattern)):
        for ln in f.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                d = json.loads(ln)
                rows["https://openalex.org/" + d["id"].strip()] = d
    return rows


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    inp = json.loads((SRC / "prisma_screening_input.json").read_text(encoding="utf-8"))
    recs, summ = inp["records"], inp["summary"]
    extra = json.loads(abs_path.read_text(encoding="utf-8"))
    dec = load_decisions("b??_p??.jsonl")
    # horizon codes re-checked under the final rule (prisma_harmonize.py lists the records)
    recheck_main = load_decisions("r_main_p??.jsonl")
    changed = 0
    for i, r in recheck_main.items():
        assert dec[i]["decision"] == "include", i
        changed += (dec[i]["horizon"], sorted(dec[i]["classes"])) != (r["horizon"], sorted(r["classes"]))
        dec[i] = {**dec[i], "horizon": r["horizon"], "classes": r["classes"], "horizon_rechecked": True}
    ids = {r["id"] for r in recs}
    missing, unknown = ids - set(dec), set(dec) - ids
    if missing or unknown:
        sys.exit(f"decisions missing for {len(missing)} records, unknown ids {len(unknown)}: "
                 f"{sorted(missing)[:5]} {sorted(unknown)[:5]}")
    rows = []
    for r in recs:
        d = dec[r["id"]]
        assert d["decision"] in ("include", "exclude"), d
        if d["decision"] == "exclude":
            assert d["reason"] in ("not_study", "other_target", "not_forecast"), d
        else:
            assert d["kind"] in ("primary", "review") and d["horizon"] in ("time", "steps", "label", "none"), d
            assert set(d["classes"]) <= {"VST", "ST", "MT", "LT"}, d
        ab = r["abstract"] or (extra.get(r["id"]) or {}).get("abstract") or ""
        src = "openalex" if r["abstract"] else ((extra.get(r["id"]) or {}).get("source") or "none")
        text = (r["title"] or "") + " " + ab
        fam = {k: bool(rx.search(text)) for k, rx in FAMILY_RX.items()}
        main = next((lab for k, lab in MAIN_ORDER if fam[k]), "Not named")
        rows.append({**{k: r[k] for k in ("id", "doi", "title", "year", "type", "library", "venue", "cited_by")},
                     "abstract_source": src, "decision": d["decision"], "reason": d["reason"],
                     "kind": d["kind"], "horizon": d["horizon"], "classes": d["classes"],
                     "note": d.get("note", ""), "horizon_rechecked": d.get("horizon_rechecked", False),
                     "families": fam, "main_family": main})
    (SRC / "prisma_screening_decisions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    inc = [x for x in rows if x["decision"] == "include"]
    prim = [x for x in inc if x["kind"] == "primary"]
    S = dict(summ)
    S["abstract_source"] = dict(collections.Counter(x["abstract_source"] for x in rows))
    S["excluded"] = len(rows) - len(inc)
    S["excluded_by_reason"] = dict(collections.Counter(x["reason"] for x in rows if x["decision"] == "exclude"))
    S["included"] = len(inc)
    S["included_primary"] = len(prim)
    S["included_reviews"] = len(inc) - len(prim)
    S["included_by_library"] = dict(collections.Counter(x["library"] for x in inc).most_common())
    S["primary_horizon_statement"] = dict(collections.Counter(x["horizon"] for x in prim))
    S["primary_with_abstract_horizon_statement"] = dict(collections.Counter(
        x["horizon"] for x in prim if x["abstract_source"] != "none"))
    S["primary_with_abstract"] = sum(1 for x in prim if x["abstract_source"] != "none")
    S["primary_classes"] = dict(collections.Counter(c for x in prim for c in x["classes"]))
    S["primary_main_family"] = dict(collections.Counter(x["main_family"] for x in prim).most_common())
    S["primary_family_flags"] = {k: sum(x["families"][k] for x in prim) for k in FAMILY_RX}
    # main family by horizon class among primary studies WITH an abstract (a study with several classes
    # counts in each); records screened on the title alone rarely state a horizon there
    tab = collections.defaultdict(collections.Counter)
    for x in prim:
        if x["abstract_source"] == "none":
            continue
        if x["horizon"] == "time":
            assert x["classes"], ("time without classes", x["id"])
            keys = x["classes"]
        else:
            assert not x["classes"], ("classes without time", x["id"])
            keys = [x["horizon"]]
        for k in keys:
            tab[k][x["main_family"]] += 1
            tab[k]["_studies"] += 1
    S["family_by_horizon"] = {k: dict(v) for k, v in tab.items()}
    S["primary_timed_by_family_with_abstract"] = dict(collections.Counter(
        x["main_family"] for x in prim if x["abstract_source"] != "none" and x["horizon"] == "time"))
    # per year
    years = collections.defaultdict(collections.Counter)
    for x in prim:
        y = years[x["year"]]
        y["n"] += 1
        y["main:" + x["main_family"]] += 1
        y["horizon:" + x["horizon"]] += 1
        for k, v in x["families"].items():
            y["flag:" + k] += v
    S["primary_by_year"] = {str(k): dict(v) for k, v in sorted(years.items())}
    # the same counts for primary studies with an abstract, where keyword flags are comparable across years
    ya = collections.defaultdict(collections.Counter)
    for x in prim:
        if x["abstract_source"] == "none":
            continue
        y = ya[x["year"]]
        y["n"] += 1
        y["horizon:" + x["horizon"]] += 1
        for k, v in x["families"].items():
            y["flag:" + k] += v
    S["primary_with_abstract_by_year"] = {str(k): dict(v) for k, v in sorted(ya.items())}
    S["primary_with_abstract_family_flags"] = {
        k: sum(x["families"][k] for x in prim if x["abstract_source"] != "none") for k in FAMILY_RX}
    S["primary_from_2023"] = sum(1 for x in prim if (x["year"] or 0) >= 2023)

    # blind second screening of the validation sample
    val = load_decisions("v_p??.jsonl")
    for i, r in load_decisions("r_val_p??.jsonl").items():
        val[i] = {**val[i], "horizon": r["horizon"], "classes": r["classes"]}
    S["horizon_rechecked"] = {"main": len(recheck_main), "main_changed": changed}
    a, b, ha, hb = [], [], [], []
    for i, v in val.items():
        if i in dec:
            a.append(dec[i]["decision"]); b.append(v["decision"])
            if dec[i]["decision"] == v["decision"] == "include":
                ha.append(dec[i]["horizon"]); hb.append(v["horizon"])
    S["validation"] = {"n": len(a), "decision_agreement": sum(x == y for x, y in zip(a, b)),
                       "decision_kappa": round(kappa(a, b), 3) if a else None,
                       "horizon_n": len(ha), "horizon_agreement": sum(x == y for x, y in zip(ha, hb)),
                       "horizon_kappa": round(kappa(ha, hb), 3) if ha else None}

    # overlap with the reference list of the paper
    bbl = (ROOT / "Manuscript_revised.bbl").read_text(encoding="utf-8")
    cited = re.findall(r"\\bibitem\{([^}]+)\}", bbl)
    bib = (ROOT / "ref-revised.bib").read_text(encoding="utf-8")
    dois, kind_of = {}, {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib, re.S):
        key, body, etype = m.group(2), m.group(3), m.group(1).lower()
        dm = re.search(r"\bdoi\s*=\s*[{\"]([^}\"]+)", body, re.I)
        if dm:
            dois[key] = dm.group(1).strip().lower()
        # studies and preprints versus reports, standards, datasets and websites of organizations
        study = etype in ("article", "inproceedings", "incollection") or (etype == "misc" and re.search(r"arxiv", body, re.I))
        kind_of[key] = "citation_searching" if study else "organizations_websites"
    inc_doi = {x["doi"].lower().replace("https://doi.org/", ""): x for x in inc if x.get("doi")}
    all_doi = {x["doi"].lower().replace("https://doi.org/", "") for x in rows if x.get("doi")}
    in_map = [k for k in cited if dois.get(k) in inc_doi]
    S["references_cited"] = len(cited)
    S["references_in_map"] = len(in_map)
    S["references_in_map_keys"] = in_map
    S["references_screened_not_in_map"] = [k for k in cited if dois.get(k) in all_doi and dois.get(k) not in inc_doi]
    S["references_other_methods"] = len(cited) - len(in_map)
    S["references_other_methods_split"] = dict(collections.Counter(
        kind_of.get(k, "organizations_websites") for k in cited if k not in in_map))
    S["references_organizations_keys"] = [k for k in cited if k not in in_map
                                          and kind_of.get(k) == "organizations_websites"]
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "prisma_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in S.items() if k not in ("primary_by_year", "references_in_map_keys")}, indent=1))


if __name__ == "__main__":
    main()
