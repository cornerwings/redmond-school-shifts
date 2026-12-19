"""Close only Einstein + keep Mann's current boundary.

Start from "Einstein only" (Scenario A, Wilder keeps its area). Then:
  * every home in Mann's CURRENT area stays at Mann (Scenario A gives part of Mann to Clara Barton);
  * the pieces Scenario A adds to Mann from Einstein and from Redmond ES go to Rockwell or Clara Barton
    (or, as a baseline, stay with Mann / go back to Redmond ES).
Each home is assigned by these rules, then run through the rebuilt model (model2) and converted to
"district-adjusted" enrollment: district Scenario A + model(variant) - model(A).
"""
import itertools
import json
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model as M  # noqa: E402
import model2 as M2  # noqa: E402
import einstein_only as EO  # noqa: E402


def setup():
    truth = pd.Series(M.RESIDENTS)
    cur = M.layer("cur_es"); cur = cur[cur.school.isin(truth.index)].reset_index(drop=True)
    pts = M.housing()
    pts = gpd.sjoin(pts, cur[["school", "geometry"]], predicate="within").drop(columns="index_right")
    pts["group"] = pts.kind.map(M2.GROUP_OF)
    um = pts.groupby(["school", "group"]).units.sum().unstack(fill_value=0).reindex(columns=M2.GROUPS, fill_value=0)
    hr = truth["Mann ES"]/um.loc["Mann ES"].sum()
    rate = {}
    for s in cur.school:
        u = um.loc[s]; resid = truth[s] - hr*u["house"]; multi = u["apt"] + u["condo"]
        rate[s] = {"house": hr, "apt": resid/multi, "condo": resid/multi} if resid > 0 and multi > 0 else \
                  {"house": truth[s]/max(u.sum(), 1), "apt": 0, "condo": 0}
    pts["k5"] = pts.units*[rate[c][g] for c, g in zip(pts.school, pts.group)]
    pts["k5"] *= truth.reindex(pts.school.values).values/pts.groupby("school").k5.transform("sum")
    A = M.layer("scA_es"); keep = gpd.read_file(M.WORK/"scenario_einstein_only.geojson")
    pts["A"] = gpd.sjoin(pts[["geometry"]], A[["school", "geometry"]], predicate="within").school.groupby(level=0).first()
    pts["K"] = gpd.sjoin(pts[["geometry"]], keep[["school", "geometry"]], predicate="within").school.groupby(level=0).first()
    return truth, list(cur.school), pts


def piece(pts, col, names):
    return pts.k5.groupby([pts.school, pts[col]]).sum().unstack(fill_value=0).reindex(index=names, fill_value=0)


def main():
    truth, names, pts = setup()
    inA_mann = pts.A == "Mann ES"
    print("Scenario A Mann area, K-5 residents by current area:",
          pts[inA_mann].groupby("school").k5.sum().round().to_dict())
    print("Current Mann area residents in Scenario A go to:",
          pts[pts.school == "Mann ES"].groupby("A").k5.sum().round().to_dict())
    open_K = [s for s in M.REDMOND if s != "Einstein ES"]
    open_A = [s for s in open_K if s != "Wilder ES"]
    PA = piece(pts, "A", names)
    res = {}
    options_E = ["Mann ES", "Rockwell ES", "Clara Barton ES"]
    options_R = ["Mann ES", "Redmond ES", "Rockwell ES", "Clara Barton ES"]
    for tE, tR in itertools.product(options_E, options_R):
        v = pts.K.copy()
        v[pts.school == "Mann ES"] = "Mann ES"
        v[inA_mann & (pts.school == "Einstein ES")] = tE
        v[inA_mann & (pts.school == "Redmond ES")] = tR
        pts["V"] = v
        PV = piece(pts, "V", names)
        rows = {}
        for yr in EO.YEARS:
            mA = EO.enroll(PA, open_A, yr); mV = EO.enroll(PV, open_K, yr)
            rows[yr] = {s: round(EO.YEARS[yr]["A"].get(s, 0) + mV[s] - mA[s]) if s in mA else round(mV[s]) for s in open_K}
        res[(tE, tR)] = rows
    yr = "2028-29"
    tab = pd.DataFrame({f"Einstein piece→{e.replace(' ES','')}, Redmond piece→{r.replace(' ES','')}": res[(e, r)][yr]
                        for e, r in res}).T
    tab["max util%"] = (tab/pd.Series(EO.CAP)[tab.columns]).max(1).mul(100).round()
    tab["over cap"] = (tab[[c for c in tab.columns if c.endswith("ES")]] > pd.Series(EO.CAP)[[c for c in tab.columns if c.endswith("ES")]]).sum(1)
    pd.set_option("display.width", 250)
    print(tab.sort_values("max util%").to_string())
    json.dump({f"{e}|{r}": v for (e, r), v in res.items()}, open(M.WORK/"mann_variants.json", "w"), indent=1)


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def splits():
    """Split the Einstein piece of Scenario A's Mann area between Mann and a second school by straight-line
    nearness (with a Mann handicap to tune how much Mann keeps)."""
    import numpy as np
    truth, names, pts = setup()
    sch = json.load(open(M.RAW/"schools.json"))
    xy = pts.to_crs(32610).geometry
    def dist(s):
        p = gpd.GeoSeries.from_xy([sch[s]["lon"]], [sch[s]["lat"]], crs=4326).to_crs(32610).iloc[0]
        return np.hypot(xy.x - p.x, xy.y - p.y)
    inA_mann = pts.A == "Mann ES"; pe = inA_mann & (pts.school == "Einstein ES"); pr = inA_mann & (pts.school == "Redmond ES")
    open_K = [s for s in M.REDMOND if s != "Einstein ES"]; open_A = [s for s in open_K if s != "Wilder ES"]
    PA = piece(pts, "A", names)
    out = []
    for other in ["Clara Barton ES", "Rockwell ES"]:
        for tR in ["Redmond ES", "Mann ES", "Rockwell ES"]:
            # Mann keeps the Einstein-piece homes closest to it (relative to the other school) up to h K-5 residents
            dm, do = dist("Mann ES")[pe], dist(other)[pe]
            order = (dm/do).sort_values().index
            cum = pts.k5[order].cumsum()
            for h in [0, 40, 60, 80, 100, 120, 172]:
                v = pts.K.copy(); v[pts.school == "Mann ES"] = "Mann ES"
                v[order] = np.where(cum.values <= h + 1e-6, "Mann ES", other)
                v[pr] = tR
                pts["V"] = v; PV = piece(pts, "V", names)
                row = {"Einstein piece": f"Mann keeps {h}, rest→{other.replace(' ES','')}", "Redmond piece": tR.replace(" ES", ""),
                       "to Mann (K-5 res)": round(pts.k5[pe & (v == "Mann ES")].sum())}
                for yr in EO.YEARS:
                    mA = EO.enroll(PA, open_A, yr); mV = EO.enroll(PV, open_K, yr)
                    e = {s: round(EO.YEARS[yr]["A"].get(s, 0) + mV[s] - mA[s]) if s in mA else round(mV[s]) for s in open_K}
                    row[yr] = e
                    row[f"max% {yr}"] = round(max(e[s]/EO.CAP[s] for s in open_K)*100)
                out.append(row)
    t = pd.DataFrame(out).sort_values(["max% 2028-29", "max% 2030-31"])
    show = t.head(12)
    for _, r in show.iterrows():
        print(f'{r["Einstein piece"]:42s} Redmond→{r["Redmond piece"]:10s} toMann={r["to Mann (K-5 res)"]:4d}  max {r["max% 2028-29"]}%/{r["max% 2030-31"]}%/{r["max% 2035-36"]}%  ',
              {k.replace(" ES", ""): f'{v}({round(v/EO.CAP[k]*100)}%)' for k, v in r["2028-29"].items()})
    json.dump(out, open(M.WORK/"mann_splits.json", "w"), indent=1, default=str)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "split":
    splits()
