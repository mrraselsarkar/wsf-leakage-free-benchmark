"""Round 2, item AG: every manuscript number that involves "Chronos-2 with covariates" (old archive vs regenerated results).
Compute: CPU only (reads metrics.csv of benchmark/results/ and of benchmark/results/archive_r2/).
Output: benchmark/results/r2rev/chronos_cov_paper_numbers.json
Usage: python -I r2rev_paper_numbers.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from common import RES
from evaluate import MAIN

new, old = pd.read_csv(RES / "metrics.csv"), pd.read_csv(RES / "archive_r2" / "metrics.csv")
out = {}


def nums(m, tag):
    r = {}
    g = lambda ds, mod, h, c="RMSE": float(m[(m.dataset == ds) & (m.model == mod) & (m.horizon == h)][c].iloc[0])
    for ds in ("kelmarsh", "sdwpf", "ndbc44025", "nrelm2"):
        for h in ("10 min", "1 h", "6 h", "24 h"):
            cv, pl = g(ds, "Chronos-2+cov", h), g(ds, "Chronos-2 (ctx 512)", h)
            sub = m[(m.dataset == ds) & (m.horizon == h) & m.model.isin(MAIN)]
            others = sub[sub.model != "Chronos-2+cov"]
            best_other = others.loc[others.RMSE.idxmin()]
            row = dict(cov_rmse=cv, plain_rmse=pl, cov_vs_plain_error_cut_pct=100 * (1 - cv / pl),
                       cov_skill_pers_pct=100 * g(ds, "Chronos-2+cov", h, "skill_pool"),
                       cov_skill_blend_pct=100 * g(ds, "Chronos-2+cov", h, "skill_blend"),
                       cov_skill_blend_lo=100 * g(ds, "Chronos-2+cov", h, "skill_blend_lo"),
                       cov_skill_blend_hi=100 * g(ds, "Chronos-2+cov", h, "skill_blend_hi"),
                       cov_rmse_vs_best_other_pct=100 * (cv / best_other.RMSE - 1), best_other=best_other.model,
                       table8_winner=sub.loc[sub.RMSE.idxmin(), "model"],
                       cov_is_winner=bool(sub.loc[sub.RMSE.idxmin(), "model"] == "Chronos-2+cov"),
                       mcs_members=sorted(sub[sub.in_mcs == True].model.tolist()), cov_in_mcs=bool(sub[sub.model == "Chronos-2+cov"].in_mcs.iloc[0]),
                       cov_dm_p_holm=float(sub[sub.model == "Chronos-2+cov"].dm_p_holm.iloc[0]))
            if ds in ("ndbc44025", "nrelm2") and h in ("6 h", "24 h"):
                a = g(ds, "AIFS-MOS+blend", h)
                row["cov_rmse_vs_AIFS_MOS_blend_pct"] = 100 * (cv / a - 1)
            r[f"{ds}|{h}"] = row
    return r


out["old"], out["new"] = nums(old, "old"), nums(new, "new")
chg = {}
for k in out["new"]:
    for f, v in out["new"][k].items():
        o = out["old"][k][f]
        if isinstance(v, float):
            if abs(v - o) > 1e-9:
                chg.setdefault(k, {})[f] = [round(o, 4), round(v, 4)]
        elif v != o:
            chg.setdefault(k, {})[f] = [o, v]
out["changed_fields"] = chg
(RES / "r2rev" / "chronos_cov_paper_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out["new"].items():
    o = out["old"][k]
    print(k, "RMSE %.4f -> %.4f" % (o["cov_rmse"], v["cov_rmse"]), "cut vs plain %.2f -> %.2f" % (o["cov_vs_plain_error_cut_pct"], v["cov_vs_plain_error_cut_pct"]),
          "skill_blend %.2f -> %.2f" % (o["cov_skill_blend_pct"], v["cov_skill_blend_pct"]), "winner", v["table8_winner"], "cov_winner", v["cov_is_winner"],
          "mcs_old/new equal", o["mcs_members"] == v["mcs_members"], v.get("cov_rmse_vs_AIFS_MOS_blend_pct"))
print("fields changed:", json.dumps(chg, indent=0)[:2500])
