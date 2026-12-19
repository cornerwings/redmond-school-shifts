"""Turn FLO's Figure 2 heat-map colors into a relative student-density value (0 = none, 1 = densest).
Each pixel is matched to the legend's color ramp; labels, lines and icons are filled from nearby pixels."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data" / "work" / "students"


def ramp():
    im = np.asarray(Image.open(WORK / "figure2_full.png")).astype(float)
    col = im[2990:3132, 3195:3225].mean(axis=1)  # legend swatch, top = sparse, bottom = dense
    return col


def main():
    im = np.asarray(Image.open(WORK / "figure2_full.png")).astype(float)
    H, W, _ = im.shape
    pal = ramp()
    n = len(pal)
    # nearest ramp color for every pixel (chunked to save memory)
    flat = im.reshape(-1, 3)
    idx = np.empty(len(flat), dtype=np.int16)
    dmin = np.empty(len(flat), dtype=np.float32)
    for s in range(0, len(flat), 2_000_000):
        d = ((flat[s:s+2_000_000, None, :] - pal[None, :, :])**2).sum(-1)
        idx[s:s+2_000_000] = d.argmin(1)
        dmin[s:s+2_000_000] = np.sqrt(d.min(1))
    idx = idx.reshape(H, W); dmin = dmin.reshape(H, W)
    t = idx/(n - 1)
    # pixels close to the ramp are heat-map pixels; light basemap pixels far from it are "no students"
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    green_line = (G > R + 45) & (G > B + 15)     # high-school boundary (saturated green)
    blue_line = (B > R + 60) & (B > G + 60)      # middle-school boundary
    park = (G > 200) & (B > 160) & (R > 165)     # basemap park green sits next to the ramp's light-green end
    on_ramp = (dmin < 28) & ~green_line & ~blue_line & ~park
    light = ((im.min(-1) > 205) | park) & ~on_ramp & ~green_line & ~blue_line
    val = np.where(on_ramp, t, np.nan)
    val[light] = 0.0
    # everything else (text, lines, icons, roads under the overlay) is filled from the nearest valid pixel
    bad = np.isnan(val)
    _, (iy, ix) = ndimage.distance_transform_edt(bad, return_indices=True)
    val = val[iy, ix]
    val = ndimage.median_filter(val, size=7)
    np.save(WORK / "density.npy", val.astype(np.float32))
    print("ramp colors", n, "on-ramp share %.2f, filled share %.2f" % (on_ramp.mean(), bad.mean()))
    v8 = (np.clip(val, 0, 1)*255).astype(np.uint8)
    Image.fromarray(v8).resize((W//5, H//5)).save(WORK / "density_preview.png")


if __name__ == "__main__":
    main()
