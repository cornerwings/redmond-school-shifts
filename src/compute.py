"""Assign every residential parcel to schools (current + scenarios) and compute walking-network distance.

Outputs data/work/parcel_distances.parquet with one row per residential parcel.
"""
import json
import os
import pickle

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import Point, MultiPoint
from shapely.ops import unary_union

from common import CRS_M, SCENARIOS, WORK, layer_gdf, load_raw, study_area

RES_KEYS = ["Single Family", "Duplex", "Triplex", "4-Plex", "Apartment", "Condominium", "Townhouse",
            "Mobile Home", "Group Home", "Residential"]
MULTI_KEYS = ["Apartment", "Condominium", "Duplex", "Triplex", "4-Plex", "Group Home"]


def residential(p):
    d = p.PREUSE_DESC.fillna("")
    keep = d.apply(lambda s: any(k in s for k in RES_KEYS)) & ~d.str.startswith("Vacant")
    p = p[keep].copy()
    p["multi"] = p.PREUSE_DESC.apply(lambda s: any(k in s for k in MULTI_KEYS))
    return p


def assign(pts, polys, name):
    """Point-in-polygon join; points in gaps take the nearest polygon."""
    j = gpd.sjoin(pts[["geometry"]], polys[["school", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    miss = j.school.isna()
    if miss.any():
        pm = pts.loc[miss[miss].index, ["geometry"]].to_crs(CRS_M)
        nn = gpd.sjoin_nearest(pm, polys[["school", "geometry"]].to_crs(CRS_M), how="left")
        nn = nn[~nn.index.duplicated(keep="first")]
        j.loc[nn.index, "school"] = nn.school
        print(f"  {name}: {miss.sum()} points outside polygons -> nearest")
    return j.school


# OSMnx's "walk" network drops streets tagged sidewalk=separate (most Redmond residential streets, whose
# sidewalks are mapped as their own lines) and multi-use trails tagged as cycleways. Routing then depends on
# the separate sidewalk lines connecting, and missing crossings force long detours. Keep every public way
# a person can walk on instead.
WALK_FILTER = ('["highway"]["area"!~"yes"]["access"!~"private"]'
               '["highway"!~"abandoned|bus_guideway|construction|motor|planned|platform|proposed|raceway|razed|rest_area|services|elevator|escalator"]'
               '["foot"!~"^no$"]["service"!~"private"]')
ROAD_TYPES = {"residential", "unclassified", "living_street", "service", "road", "tertiary", "tertiary_link",
              "secondary", "secondary_link", "primary", "primary_link", "trunk", "trunk_link", "pedestrian"}


# Which footpaths count as a walking route (WALK_POLICY env var). OSM maps many informal dirt and gravel trails
# through parks and greenbelts; Google Maps and LWSD walk routes don't use them. Tags come from
# data/work/osm_tags/path_tags.json (Overpass: footway/path/cycleway/track/steps/bridleway/pedestrian/service).
#   all        every public way (the original behaviour)
#   no_unpaved drop paths tagged dirt/gravel/compacted/ground/... and all tracks
#   paved      also drop paths with no surface tag, unless they are sidewalks or crossings
#   streets    streets, sidewalks and crossings only
# Default no_unpaved (2026-12-18, live on the site): a parent found a route over an unnamed dirt greenbelt trail
# behind NE 88th Pl that Google doesn't use. A check of 85 random home-school walks against Google Maps
# (data/work/validate/) found no rule that matches Google everywhere: all rules are within 0.2 mi of Google
# for ~71-75% of walks. "named" (keep named trails of any surface, drop unnamed dirt/gravel paths) and "all"
# score marginally better overall but put 17623 NE 88th Pl -> Mann at 1.5-1.6 mi vs Google's 2.2.
# Ways tagged access=no are dropped unless foot=yes/designated/permissive (all policies except "all").
DEFAULT_POLICY = "no_unpaved"
WALK_POLICY = os.environ.get("WALK_POLICY", DEFAULT_POLICY)
SUF = "" if WALK_POLICY == DEFAULT_POLICY else "_" + WALK_POLICY  # other policies go to parcel_distances_<policy>.parquet
NATURAL = {"dirt", "ground", "grass", "mud", "earth", "sand", "woodchips", "rock"}
GRAVEL = {"gravel", "fine_gravel", "compacted", "pebblestone", "unpaved", "grass_paver"}
PATHS = {"footway", "path", "cycleway", "track", "steps", "bridleway", "pedestrian"}
_ALL = {"road", "sidewalk", "paved", "unknown", "gravel", "natural", "track"}
_named = lambda ks: ks | {k + "+n" for k in ks}
POLICY_KEEP = {
    "all": _named(_ALL) | {"noaccess"},                                   # original behaviour
    "no_unpaved": _named({"road", "sidewalk", "paved", "unknown"}),
    "named": _named({"road", "sidewalk", "paved", "unknown"}) | {"gravel+n", "natural+n", "track+n"},
    "streets": _named({"road", "sidewalk"}),
    "nodirt": _named(_ALL) - {"natural", "track"},                        # only unnamed dirt paths/tracks and access=no dropped
}


def edge_kind(d, T, A):
    """Kind of one unsimplified OSM edge (T: path tags, A: access tags): road, sidewalk, paved, unknown (no surface
    tag), gravel, natural (dirt/ground/...), track; '+n' when the path is named; 'noaccess' for access=no."""
    o = d.get("osmid"); o = o[0] if isinstance(o, list) else o
    a = A.get(o, {})
    if a.get("access") == "no" and a.get("foot") not in ("yes", "designated", "permissive"):
        return "noaccess"
    h = d.get("highway"); h = h[0] if isinstance(h, list) else h
    if h not in PATHS:
        return "road"
    t = T.get(o, {})
    if t.get("footway") in ("sidewalk", "crossing") or t.get("path") == "sidewalk":
        return "sidewalk"
    sf = t.get("surface")
    k = ("natural" if sf in NATURAL else "gravel" if sf in GRAVEL else "track" if h == "track" else
         "unknown" if sf is None else "paved")
    return k + ("+n" if t.get("name") else "")


def load_walk_graph(hull_m=None):
    """Undirected walk graph, simplified so that no edge mixes kinds (a street is never merged with the dirt trail
    that continues it), so a policy can drop whole edges without losing the street part."""
    gpath = WORK / "walk_graph_v4.pkl"
    if gpath.exists():
        return pickle.loads(gpath.read_bytes())
    rpath = WORK / "walk_graph_raw.pkl"
    if rpath.exists():
        raw = pickle.loads(rpath.read_bytes())
    else:
        print("downloading OSM walk network (unsimplified) ...", flush=True)
        raw = ox.graph_from_polygon(hull_m, custom_filter=WALK_FILTER, simplify=False, retain_all=False)
        rpath.write_bytes(pickle.dumps(raw))
    T = {e["id"]: e.get("tags", {}) for e in json.loads((WORK / "osm_tags" / "path_tags.json").read_text())["elements"]}
    A = {e["id"]: e.get("tags", {}) for e in json.loads((WORK / "osm_tags" / "access_tags.json").read_text())["elements"]}
    for u, v, k, d in raw.edges(keys=True, data=True):
        d["kind"] = edge_kind(d, T, A)
    G = ox.simplify_graph(raw, edge_attrs_differ=["kind"])
    Gu = ox.convert.to_undirected(G)
    gpath.write_bytes(pickle.dumps(Gu))
    return Gu


def apply_policy(Gu):
    keep = POLICY_KEEP[WALK_POLICY]
    drop = [(u, v, k) for u, v, k, d in Gu.edges(keys=True, data=True) if d["kind"] not in keep]
    H = Gu.copy(); H.remove_edges_from(drop); H.remove_nodes_from(list(nx.isolates(H)))
    print(f"walk policy {WALK_POLICY}: dropped {len(drop)} edges")
    return H


def snap_points(pts, E, Gp):
    """Nearest edge for each point: end nodes u/v, metres along the edge to each end (a, b), the
    perpendicular hop (perp) and the snapped point in lon/lat (px, py)."""
    (pi, ei), dist = E.sindex.nearest(pts.values, return_distance=True, return_all=False)
    rows = [None]*len(pts)
    for i, j, dd in zip(pi, ei, dist):
        e, pt = E.iloc[j], pts.iloc[i]
        g = e.geometry
        t = g.project(pt)
        frac = t/g.length if g.length > 0 else 0.0
        ux, uy = Gp.nodes[e.u]["x"], Gp.nodes[e.u]["y"]
        x0, y0 = g.coords[0]
        x1, y1 = g.coords[-1]
        if (x0 - ux)**2 + (y0 - uy)**2 > (x1 - ux)**2 + (y1 - uy)**2:
            frac = 1 - frac
        q = g.interpolate(t)
        rows[i] = dict(u=e.u, v=e.v, a=frac*e.length, b=(1 - frac)*e.length, perp=dd, qx=q.x, qy=q.y)
    df = pd.DataFrame(rows)
    ll = gpd.GeoSeries(gpd.points_from_xy(df.qx, df.qy), crs=Gp.graph["crs"]).to_crs("EPSG:4326")
    df["px"], df["py"] = ll.x.values, ll.y.values
    return df.drop(columns=["qx", "qy"])


SUFFIX = {"NORTHEAST": "NE", "NORTHWEST": "NW", "SOUTHEAST": "SE", "SOUTHWEST": "SW", "NORTH": "N", "SOUTH": "S",
          "EAST": "E", "WEST": "W", "AVENUE": "AVE", "STREET": "ST", "COURT": "CT", "PLACE": "PL", "DRIVE": "DR",
          "LANE": "LN", "ROAD": "RD", "BOULEVARD": "BLVD", "PARKWAY": "PKWY", "CIRCLE": "CIR", "TERRACE": "TER",
          "CRESCENT": "CRES"}
DIRS = {"NE", "NW", "SE", "SW", "N", "S", "E", "W"}


def norm_street(s):
    import re
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    w = [SUFFIX.get(x, x) for x in s.split()]
    # "NE Cedar Park Cres" and "Cedar Park Crescent NE" name the same street: move the direction to the end
    return " ".join([x for x in w if x not in DIRS] + [x for x in w if x in DIRS])


def addr_street(addr):
    import re
    a = re.split(r"\s(?:#|UNIT|APT|STE|BLDG)\b|#", str(addr).upper())[0]
    a = re.sub(r"^\s*\d+[A-Z]?(?:-\d+)?\s+", "", a)  # drop house number
    return norm_street(a)


def snap_to_address(pts, addrs, R_, Gp, max_m=150):
    """Snap each point to the street named in its address (as Google routes to an address), falling back to
    the nearest street when the name isn't found nearby."""
    names = R_.name.apply(lambda n: [norm_street(x) for x in (n if isinstance(n, list) else [n]) if isinstance(x, str)])
    by = {}
    for j, ns in enumerate(names):
        for n in ns:
            by.setdefault(n, []).append(j)
    res = snap_points(pts, R_, Gp)
    res["matched"] = False
    want = pd.Series([addr_street(a) for a in addrs])
    for st_, idx in want.groupby(want).groups.items():
        if st_ not in by:
            continue
        sub = R_.iloc[by[st_]].reset_index(drop=True)
        r = snap_points(pts.iloc[list(idx)].reset_index(drop=True), sub, Gp)
        ok = (r.perp <= max_m).values
        for k, i in enumerate(idx):
            if ok[k]:
                res.loc[i, ["u", "v", "a", "b", "perp", "px", "py"]] = r.iloc[k][["u", "v", "a", "b", "perp", "px", "py"]].values
                res.loc[i, "matched"] = True
    res["u"] = res.u.astype("int64"); res["v"] = res.v.astype("int64")
    return res


def from_school(Gu, r, pred=False):
    """Shortest walking distance (or predecessor tree) from a school's snapped point, via a temporary node."""
    Gu.add_edge("S", r.u, length=r.a)
    Gu.add_edge("S", r.v, length=r.b)
    try:
        if pred:
            return nx.dijkstra_predecessor_and_distance(Gu, "S", weight="length")
        return nx.single_source_dijkstra_path_length(Gu, "S", weight="length")
    finally:
        Gu.remove_node("S")


def main():
    b, facts, schools = load_raw()
    area = study_area(b, facts)

    p = residential(gpd.read_file(WORK / "parcels_all.gpkg"))
    p = p.drop_duplicates("PIN")
    pts = p.copy()
    pts["geometry"] = p.geometry.representative_point()
    pts = pts[pts.within(area)]
    print("residential parcels in study area:", len(pts), " multi-family:", int(pts.multi.sum()))

    out = pd.DataFrame({"pin": pts.PIN.values, "addr": pts.ADDR_FULL.values, "use": pts.PREUSE_DESC.values,
                        "multi": pts.multi.values,
                        "lon": pts.geometry.x.values, "lat": pts.geometry.y.values}, index=pts.index)
    out["cur_es"] = assign(pts, layer_gdf(b, "cur_es"), "cur_es")
    out["cur_ms"] = assign(pts, layer_gdf(b, "cur_ms"), "cur_ms")
    for sc in SCENARIOS:
        out[f"{sc}_es"] = assign(pts, layer_gdf(b, f"sc{sc}_es"), f"sc{sc}_es")
        fd = facts["feeders"][sc]
        miss = set(out[f"{sc}_es"]) - set(fd)
        assert not miss, (sc, miss)
        out[f"{sc}_ms"] = out[f"{sc}_es"].map(lambda s: fd[s][0])

    # school locations
    needed = set()
    for c in out.columns:
        if c.endswith("_es") or c.endswith("_ms"):
            needed |= set(out[c])
    loc, saddr = {}, {}
    for s in needed:
        if s not in schools:
            raise SystemExit(f"no location for {s}")
        loc[s] = (schools[s]["lon"], schools[s]["lat"])
        saddr[s] = schools[s].get("address", "")
    print("schools involved:", sorted(needed))

    # walking network covering parcels + all schools involved
    hull = unary_union([area, MultiPoint([Point(*v) for v in loc.values()])]).convex_hull
    hull_m = gpd.GeoSeries([hull], crs="EPSG:4326").to_crs(CRS_M).buffer(1500).to_crs("EPSG:4326").iloc[0]
    Gfull = load_walk_graph(hull_m)
    Gu = apply_policy(Gfull)
    print("graph nodes/edges:", Gu.number_of_nodes(), Gu.number_of_edges())

    # Snap homes to the nearest point on a street (not a footpath behind the house) and schools to the
    # nearest point on any walkable way; distances run along the edge from that point to either end.
    Gp = ox.project_graph(Gu, to_crs=CRS_M)
    E = ox.graph_to_gdfs(Gp, nodes=False).reset_index()
    E["road"] = E.highway.apply(lambda h: any(x in ROAD_TYPES for x in (h if isinstance(h, list) else [h])))
    pm = gpd.GeoSeries(gpd.points_from_xy(out.lon, out.lat), crs="EPSG:4326").to_crs(CRS_M)
    R_ = E[E.road].reset_index(drop=True)
    ps = snap_to_address(pm, out.addr.fillna("").values, R_, Gp)
    sm = gpd.GeoSeries([Point(*loc[s]) for s in loc], index=list(loc), crs="EPSG:4326").to_crs(CRS_M)
    ss = snap_to_address(sm.reset_index(drop=True), [saddr.get(s, "") for s in loc], R_, Gp, max_m=400)  # campuses are big
    ss.index = sm.index
    print("homes matched to their address street: %.1f%%" % (100*ps.matched.mean()))
    print("schools not matched to their address street:", list(ss.index[~ss.matched]))
    print("home snap m: median %.0f, p95 %.0f" % (ps.perp.median(), ps.perp.quantile(.95)))

    dist = {}
    for s, r in ss.iterrows():
        dist[s] = from_school(Gu, r)
        print(f"  routed {s} (school snap {r.perp:.0f} m)")

    cols = [c for c in out.columns if c.endswith("_es") or c.endswith("_ms")]
    for c in cols:
        dd, end = [], []
        for s, (_, r) in zip(out[c], ps.iterrows()):
            L = dist[s]
            du, dv = L.get(r.u, np.inf) + r.a, L.get(r.v, np.inf) + r.b
            dd.append(np.nan if min(du, dv) == np.inf else min(du, dv) + r.perp + ss.loc[s, "perp"])
            end.append(0 if du <= dv else 1)
        out[f"d_{c}"] = dd
        out[f"end_{c}"] = end
    # A few streets (e.g. 196th Ave NE) connect to everything else only by a trail the policy drops:
    # route just those homes on the full network.
    lost = out[[f"d_{c}" for c in cols]].isna().any(axis=1)
    if lost.any():
        print(f"  {int(lost.sum())} homes reachable only by a dropped trail -> full network:", list(out.addr[lost]))
        full = {}
        for c in cols:
            for i in np.where(out[f"d_{c}"].isna())[0]:
                s, r = out[c].iloc[i], ps.iloc[i]
                if s not in full: full[s] = from_school(Gfull, ss.loc[s])
                L = full[s]; du, dv = L.get(r.u, np.inf) + r.a, L.get(r.v, np.inf) + r.b
                out.iloc[i, out.columns.get_loc(f"d_{c}")] = min(du, dv) + r.perp + ss.loc[s, "perp"]
                out.iloc[i, out.columns.get_loc(f"end_{c}")] = 0 if du <= dv else 1
    for k in ["u", "v", "a", "b", "perp", "px", "py"]:
        out[f"p_{k}"] = ps[k].values
    (WORK / f"school_snap{SUF}.json").write_text(ss.reset_index(names="school").to_json(orient="records"))
    # straight-line distance too, for reference
    for c in [c for c in out.columns if (c.endswith("_es") or c.endswith("_ms")) and not c.startswith(("d_", "end_"))]:
        sl = sm.loc[out[c].values].reset_index(drop=True)
        out[f"sl_{c}"] = pm.reset_index(drop=True).distance(sl).values

    out = out.reset_index(drop=True)
    print("unreachable rows:", int(out.filter(like="d_").isna().any(axis=1).sum()))
    out.to_parquet(WORK / f"parcel_distances{SUF}.parquet")
    print(out.describe().T.to_string())


if __name__ == "__main__":
    main()
