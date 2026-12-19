"""What if only Einstein closes (Wilder stays open)?

Scenario "A-keep-Wilder": the district's Scenario A boundaries, except Wilder keeps its current attendance area
(the pieces Scenario A gives to Clara Barton, Ella Baker and Rosa Parks go back to Wilder). Programs move as in
Scenario A (Quest -> Rockwell + Rosa Parks, dual language -> Clara Barton); Wilder keeps its own transfers.

Uses the rebuilt model (model2: real resident counts per area, houses at Mann's rate, rest in apartments/condos,
FLO-style capture + per-area trend + program moves). Reports raw model numbers and "district-adjusted" numbers
(district Scenario A projection + the model's change from A to A-keep-Wilder), which cancels most model bias.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model as M  # noqa: E402
import model2 as M2  # noqa: E402

YEARS = {  # district projections, current boundaries and Scenario A (board deck)
    "2028-29": {"cur": M.DIST_2028["cur"], "A": M.DIST_2028["A"]},
    "2030-31": {"cur": {"Clara Barton ES": 297, "Einstein ES": 419, "Mann ES": 361, "Redmond ES": 546, "Rockwell ES": 299,
                        "Ella Baker ES": 259, "Rosa Parks ES": 312, "Wilder ES": 201},
                "A": {"Clara Barton ES": 606, "Einstein ES": 0, "Mann ES": 358, "Redmond ES": 510, "Rockwell ES": 519,
                      "Ella Baker ES": 463, "Rosa Parks ES": 432, "Wilder ES": 0}},
    "2035-36": {"cur": {"Clara Barton ES": 315, "Einstein ES": 428, "Mann ES": 368, "Redmond ES": 554, "Rockwell ES": 316,
                        "Ella Baker ES": 276, "Rosa Parks ES": 318, "Wilder ES": 198},
                "A": {"Clara Barton ES": 623, "Einstein ES": 0, "Mann ES": 372, "Redmond ES": 523, "Rockwell ES": 534,
                      "Ella Baker ES": 483, "Rosa Parks ES": 445, "Wilder ES": 0}},
}
CAP = {"Clara Barton ES": 667, "Mann ES": 391, "Redmond ES": 576, "Rockwell ES": 667, "Ella Baker ES": 621,
       "Rosa Parks ES": 483, "Wilder ES": 368, "Einstein ES": 460}
PROG_A = M2.PROGRAMS["A"]


def enroll(piece, open_schools, yr):
    cur = YEARS[yr]["cur"]
    trend_all = sum(cur.values())/sum(M2.TOTAL.values())
    tr_ = lambda c: cur[c]/M2.TOTAL[c] if c in M2.TOTAL else trend_all
    out = {}
    for s in open_schools:
        col = piece[s] if s in piece.columns else pd.Series(0, index=piece.index)
        res = sum(col[c]*M2.OWN.get(c, 0.9*M.RESIDENTS[c])/M.RESIDENTS[c]*tr_(c) for c in piece.index if col[c] > 0)
        base_in = 0 if s in M2.PROGRAM_HOME else (M2.TOTAL[s] - M2.OWN[s])
        prog = sum(M2.PROGRAM_SIZE[p]*sh for p, al in PROG_A.items() for sch, sh in al.items() if sch == s)
        out[s] = res + base_in*tr_(s) + prog*trend_all
    return out


def main():
    truth = pd.Series(M.RESIDENTS)
    cur = M.layer("cur_es"); cur = cur[cur.school.isin(truth.index)].reset_index(drop=True); names = list(cur.school)
    pts = M.housing()
    pts = gpd.sjoin(pts, cur[["school", "geometry"]], predicate="within").drop(columns="index_right")
    pts["group"] = pts.kind.map(M2.GROUP_OF)
    um = pts.groupby(["school", "group"]).units.sum().unstack(fill_value=0).reindex(columns=M2.GROUPS, fill_value=0)
    hr = truth["Mann ES"]/um.loc["Mann ES"].sum()
    rate = {}
    for s in names:
        u = um.loc[s]; resid = truth[s] - hr*u["house"]; multi = u["apt"] + u["condo"]
        rate[s] = {"house": hr, "apt": resid/multi, "condo": resid/multi} if resid > 0 and multi > 0 else \
                  {"house": truth[s]/max(u.sum(), 1), "apt": 0, "condo": 0}
    pts["k5"] = pts.units*[rate[c][g] for c, g in zip(pts.school, pts.group)]
    pts["k5"] *= truth.reindex(pts.school.values).values/pts.groupby("school").k5.transform("sum")

    def pieces(lay):
        j = gpd.sjoin(pts, lay[["school", "geometry"]].rename(columns={"school": "new"}), predicate="within")
        return j.k5.groupby([j.school, j.new]).sum().unstack(fill_value=0).reindex(index=names, fill_value=0)

    A = M.layer("scA_es")
    wil = cur[cur.school == "Wilder ES"].geometry.union_all()
    keep = A.copy()
    keep["geometry"] = keep.geometry.difference(wil)
    keep = pd.concat([keep[keep.school != "Wilder ES"],
                      gpd.GeoDataFrame({"school": ["Wilder ES"]}, geometry=[wil], crs=A.crs)], ignore_index=True)
    keep.to_file(M.WORK/"scenario_einstein_only.geojson", driver="GeoJSON")

    PA, PK = pieces(A), pieces(keep)
    open_A = [s for s in M.REDMOND if s not in ("Einstein ES", "Wilder ES")]
    open_K = open_A + ["Wilder ES"]
    # where Einstein's own residents go, and what Wilder gets back
    print("Einstein residents ->", PK.loc["Einstein ES"][PK.loc["Einstein ES"] > 1].round().to_dict())
    print("Wilder area residents (A ->):", PA.loc["Wilder ES"][PA.loc["Wilder ES"] > 1].round().to_dict())
    rows = []
    for yr in YEARS:
        mA = enroll(PA, open_A, yr); mK = enroll(PK, open_K, yr)
        for s in open_K:
            dA = YEARS[yr]["A"].get(s, 0)
            adj = dA + mK[s] - mA.get(s, 0) if s in mA else mK[s]
            rows.append({"year": yr, "school": s, "cap": CAP[s], "district_A": dA or None,
                         "model_A": round(mA[s]) if s in mA else None, "model_einstein_only": round(mK[s]),
                         "adjusted_einstein_only": round(adj), "util%": round(adj/CAP[s]*100)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    for yr in YEARS:
        x = t[t.year == yr]
        print(yr, "Redmond ES subtotal %d / cap %d = %.0f%%" % (x.adjusted_einstein_only.sum(), x.cap.sum(),
                                                               x.adjusted_einstein_only.sum()/x.cap.sum()*100))
    json.dump(rows, open(M.WORK/"einstein_only_results.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
