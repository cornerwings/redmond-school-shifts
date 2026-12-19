"""Estimate where LWSD K-5 students live and test the estimate against FLO's published numbers.

Three models, each giving K-5 students per place:
  H  = housing only: housing units per parcel x FLO K-5 student generation rate for that housing type
  D  = density only: FLO Figure 2 heat-map value, integrated over the area
  HD = housing units x rate, re-weighted by the heat-map value at the parcel

Free parameters (overall scale k, heat-map exponent gamma) are fitted on the 21 non-Redmond attendance
areas only, then tested on the 8 Redmond-area schools, so the Redmond test is out-of-sample.
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features as rfeat
from rasterio.transform import Affine
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "work" / "students"
RAW = ROOT / "data" / "raw"

# FLO memo Figure 6, K-5 students per unit (new units built 2015-2024)
SGR = {"sf": 0.245, "town": 0.194, "plex": 0.231, "condo": 0.067, "apt": 0.028}

# FLO memo Figure 12, K-5 students living in each attendance area, October 2025
RESIDENTS = {
    "Alcott ES": 592, "Audubon ES": 428, "Bell ES": 468, "Blackwell ES": 399, "Carson ES": 474,
    "Clara Barton ES": 425, "Dickinson ES": 292, "Einstein ES": 411, "Ella Baker ES": 366,
    "Franklin ES": 480, "Frost ES": 467, "Juanita ES": 305, "Keller ES": 314, "Kirk ES": 611,
    "Lakeview ES": 448, "Mann ES": 257, "McAuliffe ES": 409, "Mead ES": 569, "Muir ES": 439,
    "Redmond ES": 587, "Rockwell ES": 429, "Rosa Parks ES": 433, "Rose Hill ES": 630, "Rush ES": 602,
    "Sandburg ES": 397, "Smith ES": 513, "Thoreau ES": 359, "Twain ES": 522, "Wilder ES": 242,
}
REDMOND = ["Clara Barton ES", "Einstein ES", "Mann ES", "Redmond ES", "Rockwell ES",
           "Ella Baker ES", "Rosa Parks ES", "Wilder ES"]

# Board deck (Dec 7 2026), Redmond learning area ES enrollment for 2028-29
DIST_2028 = {
    "cur": {"Clara Barton ES": 316, "Einstein ES": 425, "Mann ES": 371, "Redmond ES": 530, "Rockwell ES": 323,
            "Ella Baker ES": 283, "Rosa Parks ES": 323, "Wilder ES": 210},
    "A": {"Clara Barton ES": 626, "Einstein ES": 0, "Mann ES": 367, "Redmond ES": 493, "Rockwell ES": 554,
          "Ella Baker ES": 498, "Rosa Parks ES": 455, "Wilder ES": 0},
    "B": {"Clara Barton ES": 546, "Einstein ES": 414, "Mann ES": 0, "Redmond ES": 540, "Rockwell ES": 613,
          "Ella Baker ES": 497, "Rosa Parks ES": 457, "Wilder ES": 0},
    "C": {"Clara Barton ES": 540, "Einstein ES": 0, "Mann ES": 0, "Redmond ES": 488, "Rockwell ES": 605,
          "Ella Baker ES": 482, "Rosa Parks ES": 397, "Wilder ES": 368},
}


def layer(name):
    b = json.load(open(RAW / "boundaries.json"))
    rows = b["layers"][name]
    g = gpd.GeoDataFrame({"school": [r["school"] for r in rows]},
                         geometry=[shape(r["geometry"]) for r in rows], crs=4326)
    return g.dissolve("school").reset_index()


# ---------------------------------------------------------------- housing units per parcel
def housing():
    p = gpd.read_file(WORK / "parcels_district.gpkg")
    p["MAJOR"] = p.MAJOR.astype(str).str.zfill(6); p["MINOR"] = p.MINOR.astype(str).str.zfill(4)
    d = p.PREUSE_DESC.fillna("").str.strip()
    kind = pd.Series("", index=p.index)
    kind[d.str.startswith("Single Family") | (d == "Mobile Home")] = "sf"
    kind[d == "Townhouse Plat"] = "town"
    kind[d.isin(["Duplex", "Triplex", "4-Plex"])] = "plex"
    kind[d.str.startswith("Condominium") & ~d.str.contains("Office|Commercial|Mixed", case=False)] = "condo"
    kind[d.str.contains("Condominium\\(Mixed", case=False)] = "condo"
    kind[d.str.startswith("Apartment")] = "apt"
    p["kind"] = kind
    p = p[p.kind != ""].copy()

    rb = pd.read_csv(RAW / "kc_assessor" / "EXTR_ResBldg.csv", dtype=str, usecols=["Major", "Minor", "NbrLivingUnits"])
    rb["NbrLivingUnits"] = pd.to_numeric(rb.NbrLivingUnits, errors="coerce").fillna(1)
    rb = rb.groupby(["Major", "Minor"]).NbrLivingUnits.sum()
    key = list(zip(p.MAJOR, p.MINOR))
    p["units"] = [rb.get(k, np.nan) for k in key]
    plex_default = d.loc[p.index].map({"Duplex": 2, "Triplex": 3, "4-Plex": 4})
    p.loc[p.units.isna() & (p.kind == "plex"), "units"] = plex_default
    p.loc[p.units.isna() & p.kind.isin(["sf", "town"]), "units"] = 1

    cc = pd.read_csv(RAW / "kc_assessor" / "EXTR_CondoComplex.csv", dtype=str, usecols=["Major", "NbrUnits"])
    cc = cc.assign(NbrUnits=pd.to_numeric(cc.NbrUnits, errors="coerce")).groupby("Major").NbrUnits.sum()
    c = p.kind == "condo"
    per_major = p[c].groupby("MAJOR").size()
    p.loc[c, "units"] = [cc.get(m, np.nan)/per_major[m] for m in p.loc[c, "MAJOR"]]

    # apartments: King County's apartment extract is blocked, so estimate units from OSM building footprints
    pm = p.to_crs(32610)
    b = gpd.read_file(WORK / "osm_buildings.gpkg").to_crs(32610)
    b = b[b.geom_type.isin(["Polygon", "MultiPolygon"])]
    b = b[~b.building.isin(["garage", "garages", "carport", "shed", "roof", "parking", "retail", "commercial",
                            "school", "church", "industrial", "warehouse", "office"])]
    b["lv"] = pd.to_numeric(b["building:levels"], errors="coerce")
    b["area"] = b.area
    b = b[b.area > 60]
    bc = gpd.GeoDataFrame(b[["lv", "area"]], geometry=b.representative_point(), crs=32610)
    ap = pm[pm.kind.isin(["apt", "condo"])][["geometry", "kind"]]
    ap["mixed"] = d.loc[ap.index].str.contains("Mixed")
    j = gpd.sjoin(bc, ap, predicate="within")
    lv = j.lv.fillna(pd.Series(np.where(j.mixed, 5, 3), index=j.index))
    res_lv = np.where(j.mixed, np.maximum(lv - 1, 1), lv)
    j["est"] = j["area"]*res_lv*0.8/85  # j.area would be the point geometry area (0)
    est = j.groupby("index_right").est.sum()
    a = p.kind == "apt"
    p.loc[a, "units"] = est.reindex(p.index[a]).values
    # condos missing a complex record fall back to the footprint estimate too
    miss = c & p.units.isna()
    p.loc[miss, "units"] = est.reindex(p.index[miss]).values
    p["units"] = p.units.fillna(0)
    p["k5"] = p.units*p.kind.map(SGR)
    pts = p.copy(); pts["geometry"] = p.to_crs(3857).representative_point().to_crs(4326)
    return pts


# ---------------------------------------------------------------- heat-map raster
def raster():
    g = json.load(open(WORK / "georef.json"))
    dens = np.load(WORK / "density.npy")
    a, X0, Y0 = g["a"], g["X0"], g["Y0"]
    # pixel (col,row) -> EPSG:3857: X = X0 + col/a, Y = Y0 - row/a
    tr = Affine(1/a, 0, X0, 0, -1/a, Y0)
    return dens, tr, a


def sample(dens, tr, gdf):
    xy = gdf.to_crs(3857).geometry
    col = ((xy.x - tr.c)/tr.a).round().astype(int).clip(0, dens.shape[1]-1)
    row = ((xy.y - tr.f)/tr.e).round().astype(int).clip(0, dens.shape[0]-1)
    return dens[row.values, col.values]


def zone_pixels(dens, tr, polys):
    """Label raster: which polygon each heat-map pixel falls in (0 = none)."""
    shapes = [(geom, i + 1) for i, geom in enumerate(polys.to_crs(3857).geometry)]
    return rfeat.rasterize(shapes, out_shape=dens.shape, transform=tr, fill=0, dtype="int32")


# ---------------------------------------------------------------- fitting
def fit(raw_by_gamma, truth, train):
    """raw_by_gamma: {gamma: Series(area -> unscaled value)}. Pick gamma and scale k on train areas (log error)."""
    best = None
    for gm, raw in raw_by_gamma.items():
        r = raw[train]; t = truth[train]
        k = np.exp(np.mean(np.log(t) - np.log(r)))
        err = np.mean((np.log(k*r) - np.log(t))**2)
        if best is None or err < best[0]:
            best = (err, gm, k)
    return best[1], best[2]


def metrics(pred, truth):
    e = pred - truth
    return {"MAE": float(np.abs(e).mean()), "MAPE%": float((np.abs(e)/truth).mean()*100),
            "r": float(np.corrcoef(pred, truth)[0, 1])}


def main():
    cur = layer("cur_es")
    truth = pd.Series(RESIDENTS)
    cur = cur[cur.school.isin(truth.index)].reset_index(drop=True)
    pts = housing()
    dens, tr, a = raster()
    pts["t"] = sample(dens, tr, pts)
    pts = gpd.sjoin(pts, cur[["school", "geometry"]], predicate="within").drop(columns="index_right")
    print("parcels with housing", len(pts), "units", int(pts.units.sum()),
          pts.groupby("kind").units.sum().round().to_dict())

    # (gamma, t0): heat value below t0 counts as no students; the faintest purple is painted almost everywhere
    gammas = [(g, t0) for g in [0.25, 0.5, 0.75, 1, 1.5, 2, 3] for t0 in [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]]
    def w(t, gm):
        g, t0 = gm
        return np.clip((np.clip(t, 0, 1) - t0)/(1 - t0), 0, 1)**g
    zl = zone_pixels(dens, tr, cur)
    def D_raw(labels, names, gm):
        s = np.bincount(labels.ravel(), weights=w(dens, gm).ravel(), minlength=len(names)+1)[1:]
        return pd.Series(s, index=names)
    # HD (dasymetric): the heat map sets how many students are in each C x C pixel block,
    # housing units x rate decide which parcels in the block they live in
    xy = pts.to_crs(3857).geometry
    pcol = ((xy.x - tr.c)/tr.a).astype(int).clip(0, dens.shape[1]-1).values
    prow = ((xy.y - tr.f)/tr.e).astype(int).clip(0, dens.shape[0]-1).values
    rr, cc = np.indices(dens.shape)
    hd_cache = {}
    def hd_parcel(gm):
        if gm not in hd_cache:
            g, t0, C = gm
            ncol = dens.shape[1]//C + 1
            pix_cell = ((rr//C)*ncol + cc//C).ravel()
            par_cell = (prow//C)*ncol + pcol//C
            n = pix_cell.max() + 1
            Dc = np.bincount(pix_cell, weights=w(dens, (g, t0)).ravel(), minlength=n)
            Hc = np.bincount(par_cell, weights=pts.k5.values, minlength=n)
            hd_cache[gm] = pd.Series(Dc[par_cell]*pts.k5.values/np.maximum(Hc[par_cell], 1e-9), index=pts.index)
        return hd_cache[gm]
    def HD_raw(df, gm):
        return hd_parcel(gm)[df.index].groupby(df.school).sum()
    hd_grid = [(g, t0, C) for g in [0.5, 0.75, 1, 1.5] for t0 in [0, 0.1, 0.2] for C in [20, 40, 80]]

    H_raw = pts.groupby("school").k5.sum()
    names = list(cur.school)
    raws = {"H": {1: H_raw.reindex(names)},
            "D": {g: D_raw(zl, names, g) for g in gammas},
            "HD": {g: HD_raw(pts, g).reindex(names) for g in hd_grid}}

    train = [s for s in names if s not in REDMOND]
    test = [s for s in names if s in REDMOND]
    truth = truth.reindex(names)
    res, params, table = {}, {}, pd.DataFrame({"actual": truth})
    for m, rbg in raws.items():
        gm, k = fit(rbg, truth, train)
        pred = k*rbg[gm]
        params[m] = (gm, k)
        table[m] = pred.round()
        # leave-one-out across all 29 areas, for a second opinion
        loo = pd.Series({s: fit(rbg, truth, [x for x in names if x != s])[1]*rbg[fit(rbg, truth, [x for x in names if x != s])[0]][s]
                         for s in names})
        table[m + "_loo"] = loo.round()
        res[m] = {"train": metrics(pred[train], truth[train]), "test_redmond": metrics(pred[test], truth[test]),
                  "loo_all": metrics(loo, truth), "gamma": gm}
    print(json.dumps(res, indent=1))
    print(table.loc[REDMOND].astype(int).to_string())

    # ---------------- scenario test
    # FLO already tells us how many K-5 students live in each CURRENT area, so the model's only job when a
    # boundary moves is to split each current area into the pieces that go to different schools.
    # piece residents = actual residents of current area c x (model share of c that lies in new area s)
    cur_names = list(cur.school)
    scen_res = {}
    for sc in ["A", "B", "C"]:
        lay = layer(f"sc{sc}_es")
        new_names = list(lay.school)
        lab = zone_pixels(dens, tr, lay)
        jp = gpd.sjoin(pts, lay[["school", "geometry"]].rename(columns={"school": "new"}), predicate="within")
        for m in raws:
            gm, k = params[m]
            if m == "D":
                pair = zl.ravel().astype(np.int64)*(len(new_names) + 1) + lab.ravel()
                v = np.bincount(pair, weights=w(dens, gm).ravel(), minlength=(len(cur_names)+1)*(len(new_names)+1))
                v = v.reshape(len(cur_names)+1, len(new_names)+1)[1:, 1:]
                piece = pd.DataFrame(v, index=cur_names, columns=new_names)
            else:
                val = jp.k5 if m == "H" else hd_parcel(gm)[jp.index]
                piece = val.groupby([jp.school, jp.new]).sum().unstack(fill_value=0).reindex(index=cur_names, columns=new_names, fill_value=0)
            share = piece.div(piece.sum(1).replace(0, np.nan), axis=0).fillna(0)
            scen_res[(sc, m)] = share.mul(truth.reindex(cur_names), axis=0).sum(0)

    # convert residents to 2028-29 enrollment per school with the district's own current-boundary ratio
    # (2028-29 enrollment / Oct-2025 residents), which carries transfers, Quest and the enrollment trend
    rows = []
    for sc in ["A", "B", "C"]:
        for s in REDMOND:
            dist = DIST_2028[sc][s]
            if dist == 0:
                continue
            r = {"scenario": sc, "school": s, "district_2028": dist, "district_cur_2028": DIST_2028["cur"][s]}
            for m in raws:
                r[m] = round(DIST_2028["cur"][s]*scen_res[(sc, m)].get(s, 0)/truth[s])
            rows.append(r)
    st = pd.DataFrame(rows)
    print(st.to_string(index=False))
    for m in raws:
        d_dist = st.district_2028 - st.district_cur_2028
        d_mod = st[m] - st.district_cur_2028
        print(m, "scenario enrollment MAE %.0f, MAPE %.1f%%, r(change) %.2f" % (
            (st[m]-st.district_2028).abs().mean(), ((st[m]-st.district_2028).abs()/st.district_2028).mean()*100,
            np.corrcoef(d_dist, d_mod)[0, 1]))

    out = {"metrics": res, "params": {m: {"gamma": g, "k": k} for m, (g, k) in params.items()},
           "areas": table.reset_index(names="school").to_dict("records"), "scenarios": st.to_dict("records")}
    json.dump(out, open(WORK / "model_results.json", "w"), indent=1, default=float)
    gm, k = params["HD"]; pts["k5_hd"] = k*hd_parcel(gm)
    gm, k = params["H"]; pts["k5_h"] = k*pts.k5
    pts[["PIN", "ADDR_FULL", "kind", "units", "k5_h", "k5_hd", "t", "school", "geometry"]].to_file(WORK / "parcel_students.gpkg")


if __name__ == "__main__":
    main()
