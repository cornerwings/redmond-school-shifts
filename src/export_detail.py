"""Street-level detail for the web map, loaded lazily when zoomed in or when an address is picked.

- parcels_geo.json : one outline per residential parcel, same row order as parcels.json
- streets.json     : every walk-network edge (streets + paths) with class and name, plus rotated label anchors
- routes.json      : shortest-path predecessor tree from every school, so the page can draw the walking route
                     from any parcel to any school (same graph and snapping as compute.py)
"""
import base64
import json
import math
import pickle

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString
from shapely.ops import linemerge, unary_union

from common import CRS_M, OUT, WORK, load_raw

WEB = OUT / "web"
Q = 1e5  # coordinate quantum: 1e-5 deg ≈ 1 m


def enc(coords):
    """Delta-encode [(lon,lat),...] to a flat int list: first point absolute, then deltas."""
    out, px, py = [], 0, 0
    for i, (x, y) in enumerate(coords):
        ix, iy = round(x * Q), round(y * Q)
        if i == 0:
            out += [ix, iy]
        else:
            if ix == px and iy == py:
                continue
            out += [ix - px, iy - py]
        px, py = ix, iy
    return out


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


CLS = {"primary": 1, "primary_link": 1, "secondary": 1, "secondary_link": 1, "trunk": 1, "trunk_link": 1,
       "tertiary": 2, "tertiary_link": 2, "residential": 3, "unclassified": 3, "living_street": 3,
       "service": 4}  # everything else (footway, path, cycleway, steps, track, pedestrian...) -> 5


def main():
    d = pd.read_parquet(WORK / "parcel_distances.parquet")

    # ---------- parcel outlines ----------
    pf = gpd.read_file(WORK / "parcels_all.gpkg").drop_duplicates("PIN").set_index("PIN")
    geo = pf.loc[d.pin.values, "geometry"].to_crs(CRS_M).simplify(0.8).to_crs("EPSG:4326")
    polys = []
    for g in geo.values:
        if g is None or g.is_empty:
            polys.append([])
            continue
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda p: p.area)
        polys.append(enc(list(g.exterior.coords)))
    (WEB / "parcels_geo.json").write_text(json.dumps(polys, separators=(",", ":")))

    # ---------- walk graph (same as compute.py) ----------
    from compute import load_walk_graph
    Gu = load_walk_graph()  # same graph compute.py built (cached there)
    nodes = list(Gu.nodes)
    nid = {n: i for i, n in enumerate(nodes)}
    assert len(nodes) < 65535
    nx_ = np.array([Gu.nodes[n]["x"] for n in nodes])
    ny_ = np.array([Gu.nodes[n]["y"] for n in nodes])

    # ---------- streets: one record per (u,v), shortest parallel edge ----------
    best = {}
    for u, v, k, data in Gu.edges(keys=True, data=True):
        key = (min(nid[u], nid[v]), max(nid[u], nid[v]))
        if key in best and best[key][0] <= data.get("length", 1e9):
            continue
        geom = data.get("geometry") or LineString([(Gu.nodes[u]["x"], Gu.nodes[u]["y"]), (Gu.nodes[v]["x"], Gu.nodes[v]["y"])])
        coords = list(geom.coords)
        # orient from lower node index to higher so the client can reverse as needed
        a = key[0]
        if (round(coords[0][0], 6), round(coords[0][1], 6)) != (round(nx_[a], 6), round(ny_[a], 6)):
            # geometry starts at the other end
            if math.dist(coords[0], (nx_[a], ny_[a])) > math.dist(coords[-1], (nx_[a], ny_[a])):
                coords = coords[::-1]
        hw = data.get("highway")
        hw = hw[0] if isinstance(hw, list) else hw
        nm = data.get("name")
        nm = nm[0] if isinstance(nm, list) else nm
        best[key] = (data.get("length", 0), coords, CLS.get(hw, 5), nm if isinstance(nm, str) else None)
    names = sorted({v[3] for v in best.values() if v[3]})
    nidx = {n: i for i, n in enumerate(names)}
    edges = []
    for (a, b), (ln, coords, c, nm) in best.items():
        edges.append([a, b, c, nidx[nm] if nm else -1, enc(coords)])

    # display streets: OSM maps many Redmond sidewalks as separate footways, so the walk graph lacks the
    # named streets themselves. Fetch the street network separately for drawing + labels.
    rpath = WORK / "road_graph.pkl"
    if rpath.exists():
        R = pickle.loads(rpath.read_bytes())
    else:
        hull = gpd.GeoSeries(gpd.points_from_xy(nx_, ny_), crs="EPSG:4326").union_all().convex_hull
        R = ox.graph_from_polygon(hull, custom_filter='["highway"~"trunk|primary|secondary|tertiary|unclassified|residential|living_street|service"]["access"!~"private|no"]',
                                  simplify=True, retain_all=True)
        rpath.write_bytes(pickle.dumps(R))
    re_ = ox.graph_to_gdfs(ox.convert.to_undirected(R), nodes=False)
    rows, roads = [], []
    for hw, nm, g in zip(re_.highway, re_.get("name", [None] * len(re_)), re_.geometry):
        hw = hw[0] if isinstance(hw, list) else hw
        nm = nm[0] if isinstance(nm, list) else nm
        nm = nm if isinstance(nm, str) else None
        c = CLS.get(hw, 4)
        if nm and nm not in nidx:
            nidx[nm] = len(names); names.append(nm)
        roads.append([c, nidx[nm] if nm else -1, enc(list(g.coords))])
        if nm and c <= 4:
            rows.append({"nm": nm, "c": c, "geometry": g})
    eg = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(CRS_M)
    labels = []
    placed = []  # (x, y, name) for spacing checks
    for nm, grp in eg.groupby("nm"):
        u = unary_union(list(grp.geometry))
        m = u if u.geom_type == "LineString" else linemerge(u)
        parts = sorted(list(m.geoms) if m.geom_type == "MultiLineString" else [m], key=lambda p: -p.length)
        for p in parts:
            if p.length < 45:
                continue
            # one label per ~500 m of street, same-name labels at least 300 m apart
            n = max(1, int(p.length // 500))
            for i in range(n):
                f = (i + 0.5) / n
                c_ = p.interpolate(f * p.length)
                if any((c_.x - x) ** 2 + (c_.y - y) ** 2 < (300 ** 2 if q == nm else 40 ** 2) for x, y, q in placed):
                    continue
                placed.append((c_.x, c_.y, nm))
                a_ = p.interpolate(max(0, f * p.length - 15))
                b_ = p.interpolate(min(p.length, f * p.length + 15))
                ang = math.degrees(math.atan2(b_.y - a_.y, b_.x - a_.x))
                if ang > 90:
                    ang -= 180
                if ang < -90:
                    ang += 180
                mid = p.interpolate(f * p.length)
                labels.append((mid, round(-ang, 1), nidx[nm], int(grp.c.min())))
    lg = gpd.GeoSeries([l[0] for l in labels], crs=CRS_M).to_crs("EPSG:4326")
    lab = [[round(pt.x, 5), round(pt.y, 5), l[1], l[2], l[3]] for pt, l in zip(lg, labels)]
    (WEB / "streets.json").write_text(json.dumps({"names": names, "edges": edges, "roads": roads, "labels": lab}, separators=(",", ":")))

    # ---------- routes: predecessor trees from each school's snapped point (same snapping as compute.py) ----------
    from compute import from_school, apply_policy
    Gw = apply_policy(Gu)  # route on the same filtered network compute.py used (node ids are a subset of Gu's)
    from export import LEVELS
    from common import SCENARIOS
    cols = ["cur_es", "cur_ms"] + [f"{s}_{l}" for s in SCENARIOS for l in LEVELS]  # parcels.json column order
    ss = pd.DataFrame(json.loads((WORK / "school_snap.json").read_text())).set_index("school")
    pred = {}
    for s, r in ss.iterrows():
        p, _ = from_school(Gw, r, pred=True)
        arr = np.full(len(nodes), 65535, dtype=np.uint16)
        for node, ps in p.items():
            if node != "S" and ps and ps[0] != "S":
                arr[nid[node]] = nid[ps[0]]
        pred[s] = b64(arr)
    # per home: both ends of its street edge, its snapped point, and which end each assigned school's route uses
    end = np.zeros(len(d), dtype=np.uint8)
    for k, c in enumerate(cols):
        end |= (d[f"end_{c}"].values.astype(np.uint8) << k)
    i32 = lambda v: b64(np.round(np.asarray(v) * 1e6).astype(np.int32))
    routes = {"n": len(nodes),
              "lon": b64(np.round(nx_ * 1e6).astype(np.int32)), "lat": b64(np.round(ny_ * 1e6).astype(np.int32)),
              "pu": b64(np.array([nid[n] for n in d.p_u], dtype=np.uint16)),
              "pv": b64(np.array([nid[n] for n in d.p_v], dtype=np.uint16)),
              "pend": b64(end), "pqx": i32(d.p_px), "pqy": i32(d.p_py),
              "school": {s: [round(r.px, 6), round(r.py, 6)] for s, r in ss.iterrows()}, "pred": pred}
    (WEB / "routes.json").write_text(json.dumps(routes, separators=(",", ":")))
    for f in ["parcels_geo.json", "streets.json", "routes.json"]:
        print(f, (WEB / f).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
