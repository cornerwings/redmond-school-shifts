"""Shared loaders for the LWSD realignment distance analysis."""
import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "work"
OUT = ROOT / "out"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["A", "B", "C"]
# Projected CRS in metres for distance work (WA State Plane North, metres)
CRS_M = "EPSG:32148"
HS = "Redmond HS"


def load_raw():
    b = json.loads((RAW / "boundaries.json").read_text())
    facts = json.loads((RAW / "facts.json").read_text())
    schools = json.loads((RAW / "schools.json").read_text())
    return b, facts, schools


def layer_gdf(b, name):
    rows = [{"school": f["school"], "geometry": shape(f["geometry"])} for f in b["layers"][name]]
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def study_area(b, facts):
    """Current Redmond HS area plus any scenario ES area whose school feeds Redmond HS."""
    parts = [g for g in layer_gdf(b, "cur_hs").query("school == @HS").geometry]
    for sc in SCENARIOS:
        feeders = facts["feeders"][sc]
        es = layer_gdf(b, f"sc{sc}_es")
        for _, r in es.iterrows():
            if feeders.get(r.school, [None, None])[1] == HS:
                parts.append(r.geometry)
    return unary_union(parts).buffer(0)
