"""Export compact JSON for the web visualization: parcels + vector basemap."""
import json
import pickle

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import mapping, shape, box
from shapely.ops import linemerge, unary_union

from common import CRS_M, OUT, SCENARIOS, WORK, layer_gdf, load_raw, study_area

WEB = OUT / "web"
WEB.mkdir(parents=True, exist_ok=True)
LEVELS = ["es", "ms"]
ROAD_CLASS = {"motorway": 0, "trunk": 0, "motorway_link": 3, "trunk_link": 3, "primary": 1, "primary_link": 3,
              "secondary": 1, "secondary_link": 3, "tertiary": 2, "tertiary_link": 3, "unclassified": 3,
              "residential": 3, "living_street": 3}


def rnd(geom, nd=5):
    def r(c):
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            return [round(c[0], nd), round(c[1], nd)]
        return [r(x) for x in c]
    m = mapping(geom)
    if "geometries" in m:  # GeometryCollection -> flatten into Multi* of the dominant kind
        lines, polys = [], []
        for g in geom.geoms:
            if g.geom_type in ("LineString", "MultiLineString"):
                lines += [g] if g.geom_type == "LineString" else list(g.geoms)
            elif g.geom_type in ("Polygon", "MultiPolygon"):
                polys += [g] if g.geom_type == "Polygon" else list(g.geoms)
        if polys:
            return {"type": "MultiPolygon", "coordinates": [r(mapping(p)["coordinates"]) for p in polys]}
        return {"type": "MultiLineString", "coordinates": [r(mapping(l)["coordinates"]) for l in lines]}
    return {"type": m["type"], "coordinates": r(m["coordinates"])}


def simplify_ll(geom, tol_m):
    g = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(CRS_M).simplify(tol_m).to_crs("EPSG:4326")
    return g.iloc[0]


def main():
    b, facts, schools = load_raw()
    area = study_area(b, facts)
    d = pd.read_parquet(WORK / "parcel_distances.parquet")

    # --- parcels ---
    cols = ["cur_es", "cur_ms"] + [f"{s}_{l}" for s in SCENARIOS for l in LEVELS]
    names = sorted(set(np.concatenate([d[c].values for c in cols])))
    idx = {n: i for i, n in enumerate(names)}
    rows = []
    for r in d.itertuples(index=False):
        rr = r._asdict()
        rows.append([round(rr["lon"], 5), round(rr["lat"], 5), int(rr["multi"]), rr["addr"] if isinstance(rr["addr"], str) else ""]
                    + [idx[rr[c]] for c in cols] + [int(round(rr[f"d_{c}"])) for c in cols])
    parcels = {"cols": cols, "schools": names, "rows": rows}
    (WEB / "parcels.json").write_text(json.dumps(parcels, separators=(",", ":")))

    # --- schools ---
    closures = facts["closures"]
    sch = []
    for n in names:
        s = schools[n]
        closed = [sc for sc in SCENARIOS if n in closures.get(sc, {})]
        sch.append({"name": n, "full": s["full"], "type": s["type"], "lon": s["lon"], "lat": s["lat"],
                    "closed": closed})

    # --- extent for basemap: study area + schools, buffered ---
    ext = unary_union([area] + [shape({"type": "Point", "coordinates": [s["lon"], s["lat"]]}) for s in sch])
    ext = gpd.GeoSeries([ext.convex_hull], crs="EPSG:4326").to_crs(CRS_M).buffer(1200).to_crs("EPSG:4326").iloc[0]

    # --- roads from OSM walk graph ---
    G = pickle.loads((WORK / "walk_graph_v2.pkl").read_bytes())
    edges = ox.graph_to_gdfs(ox.convert.to_undirected(G), nodes=False)[["highway", "name", "geometry"]]
    edges["hw"] = edges.highway.apply(lambda h: h[0] if isinstance(h, list) else h)
    edges["cls"] = edges.hw.map(ROAD_CLASS)
    edges = edges[edges.cls.notna()]
    edges["nm"] = edges.name.apply(lambda n: n[0] if isinstance(n, list) else n)
    roads = []
    labels = []
    em = edges.to_crs(CRS_M)
    for cls in [0, 1, 2, 3]:
        sub = em[em.cls == cls]
        u = unary_union(list(sub.geometry))
        merged = u if u.geom_type == "LineString" else linemerge(u)
        merged = merged.simplify(3 if cls == 3 else 6)
        g = gpd.GeoSeries([merged], crs=CRS_M).to_crs("EPSG:4326").iloc[0]
        roads.append({"cls": cls, "geom": rnd(g)})
    # labels: longest merged piece per named major road
    maj = em[(em.cls <= 2) & em.nm.notna()]
    for nm, grp in maj.groupby("nm"):
        u = unary_union(list(grp.geometry))
        m = u if u.geom_type == "LineString" else linemerge(u)
        parts = list(m.geoms) if m.geom_type == "MultiLineString" else [m]
        p = max(parts, key=lambda x: x.length)
        if p.length < 1500:
            continue
        mid = gpd.GeoSeries([p.interpolate(0.5, normalized=True)], crs=CRS_M).to_crs("EPSG:4326").iloc[0]
        labels.append({"t": nm, "lon": round(mid.x, 5), "lat": round(mid.y, 5),
                       "cls": int(grp.cls.min()), "len": int(p.length)})

    # --- water ---
    try:
        w = ox.features_from_polygon(ext, tags={"natural": "water"})
        w = w[w.geom_type.isin(["Polygon", "MultiPolygon"])]
        wm = w.to_crs(CRS_M)
        wm = wm[wm.area > 20000]
        water = unary_union(list(wm.geometry)).simplify(10)
        water = gpd.GeoSeries([water], crs=CRS_M).to_crs("EPSG:4326").iloc[0].intersection(ext)
        water = rnd(water)
    except Exception as e:  # noqa: BLE001
        print("water failed", e)
        water = None

    # --- boundary lines ---
    lines = {}
    for k in ["cur_es", "cur_ms"] + [f"sc{s}_es" for s in SCENARIOS]:
        g = shape(b["lines"][k]).intersection(ext)
        lines[k] = rnd(simplify_ll(g, 4))
    # scenario MS boundaries: dissolve scenario ES polygons by feeder MS
    for sc in SCENARIOS:
        es = layer_gdf(b, f"sc{sc}_es")
        es["ms"] = es.school.map(lambda s: facts["feeders"][sc].get(s, [None])[0])
        ms = es.dissolve("ms")
        bnd = unary_union([g.boundary for g in ms.geometry])
        bnd = bnd.difference(shape(b["district"]).boundary.buffer(1e-4))  # drop district outline
        lines[f"sc{sc}_ms"] = rnd(simplify_ll(bnd.intersection(ext), 4))

    # The shift map only needs light context: arterials, water, schools (no residential streets/boundaries)
    base = {"extent": list(ext.bounds), "study": rnd(simplify_ll(area, 5)),
            "roads": [r for r in roads if r["cls"] <= 2],
            "labels": labels, "water": water, "schools": sch,
            "walk_limit_mi": {"es": 1.5, "ms": 2.0},
            "feeders": facts["feeders"], "updated": facts["updated"]}
    (WEB / "basemap.json").write_text(json.dumps(base, separators=(",", ":")))
    for f in ["parcels.json", "basemap.json"]:
        print(f, (WEB / f).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
