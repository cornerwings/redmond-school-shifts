"""Download residential parcels and address points inside the study area from King County GIS."""
import json
import time

import geopandas as gpd
import requests
from shapely.geometry import shape

from common import WORK, load_raw, study_area

KC = "https://gismaps.kingcounty.gov/arcgis/rest/services"
PARCELS = KC + "/Property/KingCo_PropertyInfo/MapServer/2/query"
ADDR = KC + "/Address/KingCo_AddressPoints/MapServer/0/query"
S = requests.Session()
S.headers["User-Agent"] = "lwsd-distance-analysis/0.1"


def query_all(url, geom, out_fields, where="1=1"):
    """Page through an ArcGIS layer by envelope tiles to stay under maxRecordCount."""
    minx, miny, maxx, maxy = geom.bounds
    n = 8
    feats = {}
    dx, dy = (maxx - minx) / n, (maxy - miny) / n
    for i in range(n):
        for j in range(n):
            env = f"{minx+i*dx},{miny+j*dy},{minx+(i+1)*dx},{miny+(j+1)*dy}"
            offset = 0
            while True:
                params = dict(where=where, geometry=env, geometryType="esriGeometryEnvelope", inSR=4326,
                              spatialRel="esriSpatialRelIntersects", outFields=out_fields, outSR=4326,
                              returnGeometry="true", f="geojson", resultOffset=offset, resultRecordCount=1000)
                for attempt in range(4):
                    try:
                        r = S.get(url, params=params, timeout=60)
                        r.raise_for_status()
                        js = r.json()
                        break
                    except Exception as e:  # noqa: BLE001
                        print("retry", e)
                        time.sleep(2 + attempt * 3)
                else:
                    raise RuntimeError("failed " + env)
                fs = js.get("features", [])
                for f in fs:
                    feats[f["properties"]["OBJECTID"]] = f
                if len(fs) < 1000:
                    break
                offset += 1000
            print(url.split("/")[-4], i, j, len(feats), flush=True)
    return list(feats.values())


def to_gdf(feats):
    rows = []
    for f in feats:
        if not f.get("geometry"):
            continue
        p = dict(f["properties"])
        p["geometry"] = shape(f["geometry"])
        rows.append(p)
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def main():
    b, facts, _ = load_raw()
    area = study_area(b, facts)
    gpd.GeoDataFrame(geometry=[area], crs="EPSG:4326").to_file(WORK / "study_area.geojson")
    print("study area bounds", area.bounds)

    pf = to_gdf(query_all(PARCELS, area, "OBJECTID,PIN,ADDR_FULL,PREUSE_CODE,PREUSE_DESC,PROPTYPE,LOTSQFT"))
    pf = pf[pf.intersects(area)]
    pf.to_file(WORK / "parcels_all.gpkg", driver="GPKG")
    print("parcels", len(pf))

    ad = to_gdf(query_all(ADDR, area, "OBJECTID,PIN,ADDR_FULL,Unit,Building,SITETYPE,SITETYPE_DESCRIPTION,PRIM_ADDR"))
    ad = ad[ad.within(area)]
    ad.to_file(WORK / "address_points.gpkg", driver="GPKG")
    print("address points", len(ad))


if __name__ == "__main__":
    main()
