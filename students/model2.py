"""Rebuilt student model, structured like FLO's method.

1. Each current ES area keeps its actual K-5 resident count (FLO Figure 12, from real student addresses).
2. Inside an area, students are split across parcels by housing units x a rate per housing group
   (house = single-family/townhome/plex, apartment, condo). The rates are fitted PER AREA, so old
   apartments near Einstein and new downtown apartments can differ.
3. The per-area rates are learned from the FLO heat map: housing units are blurred with the same kind of
   kernel the heat map uses, and the rates are the weights that best reproduce the heat map inside the area,
   pulled toward district-wide rates where an area has too little data to say.
4. Residents become enrollment with each school's own ratio of enrollment to residents (capture + transfers).

Validation (none of it used for fitting):
  a. district 2028-29 scenario projections for the Redmond schools (board deck)
  b. Einstein is the one ES area split between two middle schools: compare K-5 by MS area with
     FLO Figure 13 grade 6-8 residents for Redmond MS and Timberline MS
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).parent))
import model as M  # noqa: E402

WORK = M.WORK
BLOCK = 10           # heat-map pixels per grid cell (about 98 m)
GAMMA = 0.75         # heat-map value -> density curve (fitted in model.py)
GROUPS = ["house", "apt", "condo"]
GROUP_OF = {"sf": "house", "town": "house", "plex": "house", "apt": "apt", "condo": "condo"}
PRIOR = {"house": 0.20, "apt": 0.06, "condo": 0.06}   # starting K-5 rates before any fitting
MS_68 = {"Redmond MS": 1070, "Timberline MS": 775, "Evergreen MS": 574, "Finn Hill MS": 756,
         "Inglewood MS": 1556, "Kamiakin MS": 539, "Kirkland MS": 924, "Rose Hill MS": 1104}


def grid(dens, tr, pts):
    H, W = dens.shape[0]//BLOCK, dens.shape[1]//BLOCK
    D = (np.clip(dens[:H*BLOCK, :W*BLOCK], 0, 1)**GAMMA).reshape(H, BLOCK, W, BLOCK).mean((1, 3))
    xy = pts.to_crs(3857).geometry
    col = (((xy.x - tr.c)/tr.a)//BLOCK).astype(int).clip(0, W-1).values
    row = (((xy.y - tr.f)/tr.e)//BLOCK).astype(int).clip(0, H-1).values
    U = {}
    for g in GROUPS:
        m = (pts.group == g).values
        U[g] = np.bincount(row[m]*W + col[m], weights=pts.units.values[m], minlength=H*W).reshape(H, W)
    return D, U, row, col


def main():
    cur = M.layer("cur_es")
    truth = pd.Series(M.RESIDENTS)
    cur = cur[cur.school.isin(truth.index)].reset_index(drop=True)
    names = list(cur.school)
    pts = M.housing()
    pts = gpd.sjoin(pts, cur[["school", "geometry"]], predicate="within").drop(columns="index_right")
    pts["group"] = pts.kind.map(GROUP_OF)
    dens, tr, a = M.raster()
    D, U, prow, pcol = grid(dens, tr, pts)
    lab_full = M.zone_pixels(dens, tr, cur)
    lab = lab_full[:D.shape[0]*BLOCK:BLOCK, :D.shape[1]*BLOCK:BLOCK][:D.shape[0], :D.shape[1]]

    # --- blur width: the kernel that makes prior-weighted housing look most like the heat map
    base = sum(U[g]*PRIOR[g] for g in GROUPS)
    inside = lab > 0
    best = None
    for s in [1, 2, 3, 4, 5, 6, 8, 10]:
        c = np.corrcoef(ndimage.gaussian_filter(base, s)[inside], D[inside])[0, 1]
        best = max(best or (c, s), (c, s))
    sig = best[1]
    print("heat-map blur sigma %d cells (~%d m), corr %.2f" % (sig, sig*BLOCK/a, best[0]))
    B = {g: ndimage.gaussian_filter(U[g], sig) for g in GROUPS}

    # --- district-wide rates (pooled) from the heat map, then per-area rates shrunk toward them
    X = np.stack([B[g][inside] for g in GROUPS], 1); y = D[inside]
    pooled, _ = nnls(X, y)
    print("pooled heat-weights (relative K-5 per unit):", dict(zip(GROUPS, (pooled/pooled[0]).round(3))))

    def area_rates(lam):
        R = {}
        for i, s in enumerate(names):
            m = lab == i + 1
            Xa = np.stack([B[g][m] for g in GROUPS], 1); ya = D[m]
            units = np.array([pts.units[(pts.school == s) & (pts.group == g)].sum() for g in GROUPS])
            # ridge toward the pooled rates scaled to this area's heat level; lam ~ prior weight in cells
            prior = pooled*(ya.sum()/max((Xa @ pooled).sum(), 1e-9))
            cg = lam*np.sqrt((Xa**2).sum(0)/max(len(ya), 1))*np.sqrt(len(ya))/10  # per-group penalty scale
            Xr = np.vstack([Xa, np.diag(cg)])
            yr = np.concatenate([ya, cg*prior])
            r, _ = nnls(Xr, yr)
            # pin the total to the actual residents
            tot = (units*r).sum()
            R[s] = pd.Series(r*truth[s]/tot if tot > 0 else 0*r, index=GROUPS)
        return pd.DataFrame(R).T

    variants = {}
    # R0: FLO new-construction K-5 rates, pinned to each area's actual count
    r0 = pd.Series({"house": 0.245, "apt": 0.028, "condo": 0.067})
    variants["R0 FLO rates"] = pd.DataFrame({s: r0 for s in names}).T
    # Rp: district-wide heat-map rates, pinned per area
    variants["Rp pooled"] = pd.DataFrame({s: pd.Series(pooled, index=GROUPS) for s in names}).T
    # Rm: houses at the rate seen in Mann's area (almost all single-family, same era), the rest of each
    # area's actual count goes to apartments + condos; if that goes negative, houses take everything
    um = pts.groupby(["school", "group"]).units.sum().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    hr = truth["Mann ES"]/um.loc["Mann ES"].sum()
    print("Mann-calibrated K-5 per home: %.3f" % hr)
    rm = {}
    for s_ in names:
        u = um.loc[s_]; resid = truth[s_] - hr*u["house"]; multi = u["apt"] + u["condo"]
        if resid > 0 and multi > 0:
            rm[s_] = pd.Series({"house": hr, "apt": resid/multi, "condo": resid/multi})
        else:
            rm[s_] = pd.Series({"house": truth[s_]/max(u.sum(), 1), "apt": 0.0, "condo": 0.0})
    variants["Rm Mann houses"] = pd.DataFrame(rm).T
    for lam in [0.3, 1, 3]:
        variants[f"Ra area λ={lam}"] = area_rates(lam)

    def parcel_k5(rates):
        r = rates.reindex(pts.school.values)
        raw = pd.Series([r.iloc[i][g] for i, g in enumerate(pts.group.values)], index=pts.index)*pts.units
        tot = raw.groupby(pts.school).transform("sum")
        return raw*truth.reindex(pts.school.values).values/tot.replace(0, np.nan)

    K = {v: parcel_k5(r).fillna(0) for v, r in variants.items()}

    # D (heat-map only, pinned per area) for reference, using pixel shares
    zl = lab_full
    w_full = np.clip(dens, 0, 1)**GAMMA

    def heat_split(layer_name):
        lay = M.layer(layer_name); nn = list(lay.school)
        lb = M.zone_pixels(dens, tr, lay)
        pair = zl.ravel().astype(np.int64)*(len(nn)+1) + lb.ravel()
        v = np.bincount(pair, weights=w_full.ravel(), minlength=(len(names)+1)*(len(nn)+1)).reshape(len(names)+1, len(nn)+1)[1:, 1:]
        P = pd.DataFrame(v, index=names, columns=nn)
        return P.div(P.sum(1), axis=0).mul(truth, axis=0).sum(0)

    def parcel_split(layer_name, k5):
        lay = M.layer(layer_name)
        j = gpd.sjoin(pts[["geometry"]], lay[["school", "geometry"]], predicate="within")
        return k5[j.index].groupby(j.school.values).sum()

    allv = list(variants) + ["D heat only"]
    # ---- test a: district scenario projections
    rows = []
    for sc in ["A", "B", "C"]:
        res = {v: parcel_split(f"sc{sc}_es", K[v]) for v in variants}
        res["D heat only"] = heat_split(f"sc{sc}_es")
        for s in M.REDMOND:
            if M.DIST_2028[sc][s] == 0:
                continue
            r = {"scenario": sc, "school": s, "district": M.DIST_2028[sc][s]}
            for v in allv:
                r[v] = round(M.DIST_2028["cur"][s]*res[v].get(s, 0)/truth[s])
            rows.append(r)
    st = pd.DataFrame(rows)
    summ = {}
    for v in allv:
        e = (st[v] - st.district)
        summ[v] = {"MAE": round(e.abs().mean(), 1), "MAPE%": round((e.abs()/st.district).mean()*100, 1),
                   "worst": f'{st.loc[e.abs().idxmax(), "scenario"]} {st.loc[e.abs().idxmax(), "school"]} {int(e[e.abs().idxmax()]):+d}'}
    print(st.to_string(index=False))
    print(pd.DataFrame(summ).T.to_string())

    # ---- test b: Einstein split between Redmond MS and Timberline MS
    msk = {v: parcel_split("cur_ms", K[v]) for v in variants}
    msk["D heat only"] = heat_split("cur_ms")
    ratio_all = sum(M.RESIDENTS.values())/sum(MS_68.values())
    msrow = {}
    for v in allv:
        e_share = {}
        for msn in ["Redmond MS", "Timberline MS"]:
            e_share[msn] = msk[v][msn]/MS_68[msn]
        msrow[v] = {"Redmond MS K5/6-8": round(e_share["Redmond MS"], 3),
                    "Timberline MS K5/6-8": round(e_share["Timberline MS"], 3)}
    # Einstein's own split
    for v in variants:
        j = gpd.sjoin(pts[pts.school == "Einstein ES"][["geometry"]], M.layer("cur_ms")[["school", "geometry"]], predicate="within")
        msrow[v]["Einstein K5 -> Redmond MS"] = round(K[v][j.index][j.school.values == "Redmond MS"].sum())
    print("district K-5 per 6-8 resident: %.3f" % ratio_all)
    print(pd.DataFrame(msrow).T.to_string())

    rates = {v: r.loc[M.REDMOND].round(3).to_dict("index") for v, r in variants.items()}
    print(pd.concat({v: r.loc[M.REDMOND] for v, r in variants.items() if v.startswith(("R0", "Ra area λ=1", "Rm"))}, axis=1).round(3).to_string())
    json.dump({"sigma_cells": sig, "pooled": dict(zip(GROUPS, pooled)), "scenarios": st.to_dict("records"),
               "summary": summ, "ms_test": msrow, "rates": rates}, open(WORK/"model2_results.json", "w"), indent=1, default=float)
    best_v = "Ra area λ=1"
    out = pts[["PIN", "ADDR_FULL", "kind", "units", "school", "geometry"]].copy()
    out["k5"] = K[best_v]
    out.to_file(WORK/"parcel_students_v2.gpkg")


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ---------------------------------------------------------------- FLO-style enrollment conversion
# Figure 12 (Oct 2025): K-5 residents of each area attending their own school, and each school's K-5 total
OWN = {"Clara Barton ES": 364, "Einstein ES": 352, "Mann ES": 239, "Redmond ES": 517, "Rockwell ES": 370,
       "Ella Baker ES": 333, "Rosa Parks ES": 381, "Wilder ES": 199, "Dickinson ES": 262, "Rose Hill ES": 540,
       "Twain ES": 470, "Audubon ES": 398, "Rush ES": 567, "Alcott ES": 562}
TOTAL = {"Clara Barton ES": 391, "Einstein ES": 455, "Mann ES": 413, "Redmond ES": 538, "Rockwell ES": 391,
         "Ella Baker ES": 368, "Rosa Parks ES": 426, "Wilder ES": 238}
ENR_2026 = {"Clara Barton ES": 396, "Einstein ES": 439, "Mann ES": 365, "Redmond ES": 528, "Rockwell ES": 399,
            "Ella Baker ES": 349, "Rosa Parks ES": 385, "Wilder ES": 236}


# Board deck "Redmond Learning Area - Scenario Summary": where each program goes. K-5 sizes from Figure 12
# transfer-ins (Mann's are mostly Quest, Einstein's mostly dual language; Alcott's Quest; Explorer column).
PROGRAM_SIZE = {"Quest Mann": 174, "Quest Alcott": 55, "Dual language": 103, "Explorer": 68}
PROGRAM_HOME = {"Mann ES", "Einstein ES"}
PROGRAMS = {
    "cur": {"Quest Mann": {"Mann ES": 1}, "Dual language": {"Einstein ES": 1}},
    "A": {"Quest Mann": {"Rockwell ES": .5, "Rosa Parks ES": .5}, "Quest Alcott": {"Rockwell ES": .5, "Rosa Parks ES": .5},
          "Dual language": {"Clara Barton ES": 1}},
    "B": {"Quest Mann": {"Clara Barton ES": .5, "Rosa Parks ES": .5}, "Quest Alcott": {"Clara Barton ES": .5, "Rosa Parks ES": .5},
          "Dual language": {"Einstein ES": 1}, "Explorer": {"Clara Barton ES": 1}},
    "C": {"Quest Mann": {"Clara Barton ES": .5, "Ella Baker ES": .5}, "Quest Alcott": {"Clara Barton ES": .5, "Ella Baker ES": .5},
          "Dual language": {"Clara Barton ES": 1}},
}


def flo_style(piece, sc, trend):
    """piece: DataFrame current-area x new-school residents. Residents carry their home area's capture
    rate; each open school keeps its transfer-in students; everything scaled by the Redmond-wide trend."""
    out = {}
    for s in M.REDMOND:
        if M.DIST_2028[sc][s] == 0 or s not in piece.columns:
            continue
        # each moved piece carries its home area's capture rate and its own 2025 -> 2028 trend
        # (the trend includes FLO's new-housing adjustment, e.g. Redmond City Center apartments)
        tr_ = lambda c: M.DIST_2028["cur"][c]/TOTAL[c] if c in TOTAL else trend
        res = sum(piece.loc[c, s]*OWN.get(c, 0.9*M.RESIDENTS[c])/M.RESIDENTS[c]*tr_(c)
                  for c in piece.index if piece.loc[c, s] > 0)
        base_in = 0 if s in PROGRAM_HOME else (TOTAL[s] - OWN[s])   # Mann/Einstein transfer-ins ARE their programs
        prog = sum(PROGRAM_SIZE[pg]*sh for pg, alloc in PROGRAMS[sc].items() for sch, sh in alloc.items() if sch == s)
        out[s] = round(res + base_in*tr_(s) + prog*trend)
    return out


def run_flo():
    cur = M.layer("cur_es"); truth = pd.Series(M.RESIDENTS)
    cur = cur[cur.school.isin(truth.index)].reset_index(drop=True); names = list(cur.school)
    pts = M.housing()
    pts = gpd.sjoin(pts, cur[["school", "geometry"]], predicate="within").drop(columns="index_right")
    pts["group"] = pts.kind.map(GROUP_OF)
    um = pts.groupby(["school", "group"]).units.sum().unstack(fill_value=0).reindex(columns=GROUPS, fill_value=0)
    dens, tr, a = M.raster(); zl = M.zone_pixels(dens, tr, cur); wf = np.clip(dens, 0, 1)**GAMMA
    # Redmond-wide trend Oct 2025 -> 2028-29 under current boundaries
    trend = sum(M.DIST_2028["cur"].values())/sum(TOTAL.values())
    hr = truth["Mann ES"]/um.loc["Mann ES"].sum()
    rate_sets = {
        "FLO new-build rates": {s: {"house": .245, "apt": .028, "condo": .067} for s in names},
        "Mann-calibrated houses": {},
    }
    for s in names:
        u = um.loc[s]; resid = truth[s] - hr*u["house"]; multi = u["apt"] + u["condo"]
        rate_sets["Mann-calibrated houses"][s] = ({"house": hr, "apt": resid/multi, "condo": resid/multi}
                                                  if resid > 0 and multi > 0 else {"house": 1, "apt": 0, "condo": 0})
    rows = []
    for sc in ["A", "B", "C"]:
        lay = M.layer(f"sc{sc}_es"); nn = list(lay.school)
        j = gpd.sjoin(pts, lay[["school", "geometry"]].rename(columns={"school": "new"}), predicate="within")
        pieces = {}
        for nm, rs in rate_sets.items():
            k = j.units*[rs[c][g] for c, g in zip(j.school, j.group)]
            P = k.groupby([j.school, j.new]).sum().unstack(fill_value=0).reindex(index=names, columns=nn, fill_value=0)
            pieces[nm] = P.div(P.sum(1).replace(0, np.nan), axis=0).fillna(0).mul(truth, axis=0)
        lb = M.zone_pixels(dens, tr, lay)
        pair = zl.ravel().astype(np.int64)*(len(nn)+1) + lb.ravel()
        v = np.bincount(pair, weights=wf.ravel(), minlength=(len(names)+1)*(len(nn)+1)).reshape(len(names)+1, len(nn)+1)[1:, 1:]
        P = pd.DataFrame(v, index=names, columns=nn)
        pieces["Heat map"] = P.div(P.sum(1), axis=0).mul(truth, axis=0)
        conv = {nm: flo_style(P_, sc, trend) for nm, P_ in pieces.items()}
        for s in conv["Heat map"]:
            rows.append({"scenario": sc, "school": s, "district": M.DIST_2028[sc][s], **{nm: conv[nm][s] for nm in conv}})
    # current boundaries as a sanity check of the conversion itself
    st = pd.DataFrame(rows)
    print("trend %.3f" % trend)
    print(st.to_string(index=False))
    summ = {}
    for nm in ["FLO new-build rates", "Mann-calibrated houses", "Heat map"]:
        e = st[nm] - st.district
        summ[nm] = {"MAE": round(e.abs().mean(), 1), "MAPE%": round((e.abs()/st.district).mean()*100, 1),
                    "bias": round(e.mean(), 1), "worst": f'{st.scenario[e.abs().idxmax()]} {st.school[e.abs().idxmax()]} {int(e[e.abs().idxmax()]):+d}'}
    print(pd.DataFrame(summ).T.to_string())
    cb = {s: round((OWN[s] + TOTAL[s] - OWN[s])*trend) for s in M.REDMOND}
    print("conversion check, current boundaries 2028-29 (model vs district):",
          {s.replace(" ES", ""): (cb[s], M.DIST_2028["cur"][s]) for s in M.REDMOND})
    json.dump({"rows": rows, "summary": summ}, open(WORK/"model2_flo_results.json", "w"), indent=1, default=float)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "flo":
    run_flo()
