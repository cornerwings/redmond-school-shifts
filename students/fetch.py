"""Download every parcel in the district (all 29 elementary attendance areas) from King County GIS, plus
OpenStreetMap building footprints for estimating apartment units (the assessor's apartment file is blocked)."""
import sys
from pathlib import Path

import geopandas as gpd
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import layer_gdf, load_raw  # noqa: E402
from fetch_parcels import PARCELS, query_all, to_gdf  # noqa: E402

WORK = ROOT / "data" / "work" / "students"


def main():
    b, _, _ = load_raw()
    district = unary_union(layer_gdf(b, "cur_es").geometry)
    out = WORK / "parcels_district.gpkg"
    if not out.exists():
        pf = to_gdf(query_all(PARCELS, district, "OBJECTID,PIN,MAJOR,MINOR,ADDR_FULL,PREUSE_CODE,PREUSE_DESC,PROPTYPE,LOTSQFT,APPR_IMPR"))
        pf = pf[pf.intersects(district)]
        pf.to_file(out, driver="GPKG")
        print("parcels", len(pf))
    bout = WORK / "osm_buildings.gpkg"
    if not bout.exists():
        import osmnx as ox
        bl = ox.features_from_polygon(district, tags={"building": True})
        keep = [c for c in ["building", "building:levels", "name", "geometry"] if c in bl.columns]
        bl = bl[keep][bl.geometry.type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
        bl.to_file(bout, driver="GPKG")
        print("buildings", len(bl))


if __name__ == "__main__":
    main()
