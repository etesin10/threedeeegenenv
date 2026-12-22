"""Real terrain around a place with a known location, from a free elevation model, for Unreal Landscape.

Source: Copernicus DEM GLO-30 (30 m, public bucket on AWS, no key). Licence: free use with attribution
("produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA"). It is a surface model: forest canopy adds some metres.

`location.json` next to the photo:
    {"lat": .., "lon": ..,                       # the place (for a bridge: its middle)
     "bearing_deg": ..,                          # optional: direction of the main bridge, degrees from north
     "view_bearing_deg": ..,                     # optional: where the photo looks, degrees from north
     "size_m": 4000}                             # optional: side of the terrain square

The scene keeps its own frame (camera at the origin, +Y forward, ground at z=0). The terrain is sampled on a grid
in that same frame, so the photo's scene sits on it as it is.
"""
from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from common import D_LIB, save_json

COP = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
CREDIT = ("Copernicus DEM GLO-30: produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH "
          "2014-2018, provided under COPERNICUS by the European Union and ESA")
R_EARTH = 6371008.8
LAYERS = ("water", "gravel", "grass", "forest", "rock")


def tile_name(lat: int, lon: int) -> str:
    """Copernicus tile whose lower-left corner is (lat, lon), whole degrees."""
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"


class Dem:
    """Copernicus tiles on demand (downloaded once to library/dem), sampled bilinearly in lat/lon."""

    def __init__(self, folder: Path | None = None, log=print):
        """`folder`: where the tiles are kept (library/dem)."""
        self.folder, self.log, self.tiles = folder or D_LIB / "dem", log, {}

    def tile(self, lat: int, lon: int) -> np.ndarray | None:
        """Heights of one tile, or None where there is none (open sea)."""
        k = (lat, lon)
        if k not in self.tiles:
            n = tile_name(lat, lon)
            f = self.folder / f"{n}.tif"
            if not f.exists():
                self.folder.mkdir(parents=True, exist_ok=True)
                self.log(f"  terrain: downloading {n} (Copernicus GLO-30)")
                try:
                    urllib.request.urlretrieve(COP.format(n=n), f)
                except Exception as e:               # a tile over the sea does not exist: it is water at 0 m
                    self.log(f"  terrain: no tile {n} ({e})")
                    self.tiles[k] = None
                    return None
            self.tiles[k] = np.asarray(Image.open(f), np.float32)
        return self.tiles[k]

    def sample(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Bilinear height (m) at each lat/lon."""
        out = np.zeros(lat.shape, np.float32)
        li, lo = np.floor(lat).astype(int), np.floor(lon).astype(int)
        for a, b in set(zip(li.ravel().tolist(), lo.ravel().tolist())):
            t = self.tile(a, b)
            if t is None:
                continue
            m = (li == a) & (lo == b)
            H, W = t.shape                            # rows go from the north edge down, columns from the west edge
            r = (a + 1 - lat[m]) * H - .5
            c = (lon[m] - b) * W - .5
            out[m] = ndimage.map_coordinates(t, [r, c], order=1, mode="nearest")
        return out


def enu_to_latlon(e, n, lat0, lon0):
    """Metres east/north of (lat0, lon0) -> lat/lon (local flat approximation, fine for a few kilometres)."""
    lat = lat0 + np.degrees(n / R_EARTH)
    lon = lon0 + np.degrees(e / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def frame(scene: dict, loc: dict) -> dict:
    """Scene frame -> east/north around (lat, lon): rotation angle and the scene point that sits at (lat, lon)."""
    br = (scene.get("exterior") or {}).get("bridges") or []
    if br:
        A = np.array(br[0]["axis"])[:, :2]
        anchor = A[len(A) // 2]
        d = A[-1] - A[0]
    else:
        anchor, d = np.zeros(2), np.array([0.0, 1.0])
    options = [0.0]
    if "bearing_deg" in loc:                          # the bridge points the same way in both: two choices, 180 deg apart
        b = math.radians(loc["bearing_deg"])
        base = math.atan2(math.cos(b), math.sin(b)) - math.atan2(d[1], d[0])
        options = [base, base + math.pi]
    if "view_bearing_deg" in loc:                     # the photo looks that way: +Y of the scene must point there
        v = math.radians(loc["view_bearing_deg"])
        want = np.array([math.sin(v), math.cos(v)])
        options.sort(key=lambda a: -float(np.dot(_rot(a) @ np.array([0.0, 1.0]), want)))
    elif "bearing_deg" not in loc:
        options = [0.0]
    return {"angle": options[0], "anchor": anchor.tolist()}


def _rot(a):
    """2D rotation matrix."""
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def build(scene: dict, loc: dict, out: Path, log=print, dem: Dem | None = None) -> dict:
    """Heightmap (16 bit) and layer weights for Unreal, plus a coarse grid for the Blender scene. Heights relative to the
    scene's z=0 (the ground where the photo stands)."""
    dem = dem or Dem(log=log)
    fr = frame(scene, loc)
    R, anchor = _rot(fr["angle"]), np.array(fr["anchor"])
    lat0, lon0 = float(loc["lat"]), float(loc["lon"])
    size = float(loc.get("size_m", 4000))
    verts = int(loc.get("verts", 2017))                  # Unreal Landscape sizes: 1009, 2017, 4033...

    def heights(xs, ys):
        """Heights on a grid of scene coordinates."""
        X, Y = np.meshgrid(xs, ys)                    # rows go +Y (forward), columns +X (right)
        p = np.stack([X - anchor[0], Y - anchor[1]], -1) @ R.T
        lat, lon = enu_to_latlon(p[..., 0], p[..., 1], lat0, lon0)
        return dem.sample(lat, lon)
    c = anchor
    xs = np.linspace(c[0] - size / 2, c[0] + size / 2, verts)
    ys = np.linspace(c[1] - size / 2, c[1] + size / 2, verts)
    Hm = heights(xs, ys)
    # z=0 of the scene: the lowest ground close to the bridge or the camera (a river, a street); the DSM's trees are not ground
    near = np.hypot(*np.meshgrid(xs - c[0], ys - c[1])) < 60
    site = float(np.percentile(Hm[near], 5))
    Z = Hm - site
    step = size / (verts - 1)
    gy, gx = np.gradient(ndimage.gaussian_filter(Z, 1.5), step)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    w = layers(Z, slope, site)
    # a surface model: over forest it measures the canopy. The ground is lower; the trees go back on it as foliage
    canopy = float(loc.get("canopy_m", 12.0))
    Z = Z - canopy * ndimage.gaussian_filter(w[..., LAYERS.index("forest")], 3)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = float(Z.min()), float(Z.max())
    q = np.round((Z - lo) / max(hi - lo, 1e-3) * 65535).astype(np.uint16)
    Image.fromarray(q[::-1].astype("<u2").copy()).save(out / "heightmap.png")        # row 0 = north/far edge, as Unreal reads it
    for k, n in enumerate(LAYERS):
        Image.fromarray((w[..., k][::-1] * 255).astype(np.uint8)).save(out / f"layer_{n}.png")
    scale_z = (hi - lo) * 100 / 512                     # Unreal: 65536 steps span 512 m at Z scale 100
    meta = {"source": CREDIT, "lat": lat0, "lon": lon0, "site_elevation_m": round(site, 2), "size_m": size, "verts": verts,
            "min_m": round(lo, 2), "max_m": round(hi, 2), "rotation_deg": round(math.degrees(fr["angle"]), 2), "anchor": fr["anchor"],
            "unreal": {"location_cm": [float(xs[0] * 100), float(-ys[-1] * 100), float((lo + hi) / 2 * 100)],
                       "scale": [step * 100, step * 100, scale_z], "layers": list(LAYERS),
                       "note": "Y is flipped for Unreal (left-handed): the heightmap's first row is the far (+Y) edge"}}
    trees = forest(xs, ys, Z, w, slope, scene, int(loc.get("max_trees", 200000)), float(loc.get("tree_spacing_m", 7.0)))
    np.save(out / "forest.npy", trees)
    save_json(out / "foliage.json", {"source": "Escenas3D: conifers where the forest layer is, on slopes under 40 degrees",
                                     "columns": ["x_cm", "y_cm", "z_cm", "yaw_deg", "scale"], "tree_height_m_at_scale_1": TREE_H,
                                     "instances": [[round(x * 100, 1), round(-y * 100, 1), round(z * 100, 1), round(r, 1), round(s, 3)] for x, y, z, r, s in trees.tolist()]})
    meta["forest"] = {"file": str(out / "forest.npy"), "count": len(trees)}
    save_json(out / "terrain.json", meta)
    k = max(1, (verts - 1) // 400)                       # a coarse grid for Blender: 10 m cells
    meta["grid"] = {"x": xs[::k].round(2).tolist(), "y": ys[::k].round(2).tolist(), "z": Z[::k, ::k].round(2).tolist(),
                    "layer": w[::k, ::k].argmax(-1).astype(int).tolist()}
    log(f"  terrain: {size / 1000:.1f} km, {lo:.0f}..{hi:.0f} m around the site ({site:.0f} m above sea level), {len(trees)} trees")
    return meta


def layers(Z: np.ndarray, slope: np.ndarray, site: float) -> np.ndarray:
    """Weights (water, gravel, grass, forest, rock) from height and slope: rock on steep or high ground, forest below the
    tree line, water in the lowest flat ground along the valley, gravel at its edge."""
    alt = Z + site
    flat = slope < 4
    water = flat & (Z < 1.0)
    water = ndimage.binary_opening(water, iterations=2)
    edge = ndimage.binary_dilation(water, iterations=3) & ~water
    rock = (slope > 38) | (alt > 2300)
    forest = ~rock & ~water & ~edge & (alt < 2150) & (slope > 3)
    grass = ~(rock | forest | water | edge)
    w = np.stack([water, edge, grass, forest, rock], -1).astype(np.float32)
    w = ndimage.gaussian_filter(w, (1.5, 1.5, 0))         # soft transitions between layers
    return w / np.maximum(w.sum(-1, keepdims=True), 1e-6)


TREE_H = 20.0                                         # metres of the reference conifer (scale 1)


def forest(xs, ys, Z, w, slope, scene: dict, limit: int, spacing: float) -> np.ndarray:
    """Tree instances (x, y, z, yaw degrees, scale) in the scene frame: a jittered grid kept where the forest layer is,
    thinning out at its edges, none on steep rock, in the water or on the photo's own ground (it has its trees)."""
    rng = np.random.default_rng(7)
    step = xs[1] - xs[0]
    gx = np.arange(xs[0] + spacing / 2, xs[-1], spacing)
    gy = np.arange(ys[0] + spacing / 2, ys[-1], spacing)
    X, Y = np.meshgrid(gx, gy)
    X = X + rng.uniform(-.45, .45, X.shape) * spacing
    Y = Y + rng.uniform(-.45, .45, Y.shape) * spacing
    c, r = (X - xs[0]) / step, (Y - ys[0]) / step
    f = ndimage.map_coordinates(w[..., LAYERS.index("forest")], [r, c], order=1)
    sl = ndimage.map_coordinates(slope, [r, c], order=1)
    keep = (rng.random(X.shape) < (f - .35) / .4) & (sl < 40)
    if scene.get("f"):                                # in front of the photo's camera, its own trees (cards) are what shows
        half = math.atan(scene["W"] / 2 / scene["f"])
        keep &= ~((Y > 0) & (Y < 150) & (np.abs(X) < Y * math.tan(half) + 10))
    lim = (scene.get("limits") or {})
    if lim:
        keep &= ~((X > lim["x0"] - 2) & (X < lim["x1"] + 2) & (Y > lim["y0"] - 2) & (Y < lim["y1"] + 2))
    X, Y, r, c = X[keep], Y[keep], r[keep], c[keep]
    if len(X) > limit:                                # too many: keep the nearest to the scene, it is where they show
        k = np.argsort(np.hypot(X, Y))[:limit]
        X, Y, r, c = X[k], Y[k], r[k], c[k]
    z = ndimage.map_coordinates(Z, [r, c], order=1) - .3
    return np.column_stack([X, Y, z, rng.uniform(0, 360, len(X)), rng.uniform(.6, 1.35, len(X))]).astype(np.float32)
