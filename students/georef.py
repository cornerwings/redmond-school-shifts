"""Georeference FLO's Figure 2 (student density heat map) by matching its printed elementary attendance-area
outlines (orange) to the current attendance-area polygons. Fits pixel = a*(X - X0), -a*(Y - Y0) in Web Mercator."""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
from scipy import ndimage, optimize
from shapely.geometry import LineString, MultiLineString

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import layer_gdf, load_raw  # noqa: E402

WORK = ROOT / "data" / "work" / "students"
IMG = WORK / "figure2_full.png"


def boundary_points(step=40.0):
    b, _, _ = load_raw()
    g = layer_gdf(b, "cur_es").to_crs(3857)
    pts = []
    for geom in g.geometry.boundary:
        lines = geom.geoms if isinstance(geom, MultiLineString) else [geom]
        for ln in lines:
            n = max(2, int(ln.length // step))
            pts += [ln.interpolate(i/n, normalized=True).coords[0] for i in range(n)]
    return np.array(pts), g.total_bounds


def main():
    im = np.asarray(Image.open(IMG)).astype(int)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    mask = (R > 200) & (G > 70) & (G < 150) & (B < 90)
    mask[2900:, :] = False  # legend
    mask[:, :500] = False; mask[:, 4500:] = False  # stray legend/label pixels outside the district frame
    ys, xs = np.nonzero(mask)
    dist = ndimage.distance_transform_edt(~mask)
    P, (bx0, by0, bx1, by1) = boundary_points()
    # initial guess from bounding boxes (outlines span the district)
    a0 = (xs.max() - xs.min())/(bx1 - bx0)
    x0 = [a0, bx0 - xs.min()/a0, by1 + ys.min()/a0]

    def cost(p, cap=25.0):
        a, X0, Y0 = p
        px = a*(P[:, 0] - X0); py = -a*(P[:, 1] - Y0)
        ok = (px >= 0) & (py >= 0) & (px < dist.shape[1] - 1) & (py < dist.shape[0] - 1)
        d = np.full(len(P), cap)
        d[ok] = np.minimum(cap, ndimage.map_coordinates(dist, [py[ok], px[ok]], order=1))
        return d.mean()

    best = None
    for s in [0.97, 0.985, 1.0, 1.015, 1.03]:
        for dx in [-40, 0, 40]:
            for dy in [-40, 0, 40]:
                p = [x0[0]*s, x0[1] + dx/x0[0], x0[2] + dy/x0[0]]
                r = optimize.minimize(cost, p, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-4, maxiter=3000))
                if best is None or r.fun < best.fun:
                    best = r
    a, X0, Y0 = best.x
    final = cost(best.x, cap=1e9)
    med = np.median([min(1e9, v) for v in [final]])
    print(f"fit: a={a:.6f} px/m  ({1/a:.1f} m per px)  mean dist to outline {best.fun:.2f} px (capped)")
    (WORK / "georef.json").write_text(json.dumps({"a": a, "X0": X0, "Y0": Y0, "mean_px": best.fun}))


if __name__ == "__main__":
    main()
