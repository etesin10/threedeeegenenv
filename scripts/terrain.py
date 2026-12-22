"""Real terrain around a place with a known location, from a free elevation model, for Unreal Landscape.

Source: Copernicus DEM GLO-30 (30 m, public bucket on AWS, no key). Licence: free use with attribution
("produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA"). It is a surface model: forest canopy adds some metres.

`location.json` next to the photo:
    {"lat": .., "lon": ..,                       # the place (for a bridge: its middle)
     "bearing_deg": ..,                          # optional: direction of the main bridge, degrees from north
     "view_bearing_deg": ..,                     # optional: where the photo looks, degrees from north
     "landmark": {"lat": .., "lon": .., "x_frac": ..},   # optional, best: a peak in the photo and where it is across (0..1)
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


def _enu(lat, lon, lat0, lon0):
    """lat/lon -> metres east/north of (lat0, lon0)."""
    return (math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0)), math.radians(lat - lat0) * R_EARTH)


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
    lm = loc.get("landmark")
    if lm and scene.get("frame"):                     # a summit seen in the photo: the surest way to turn the scene
        import geometry as geo
        C = np.array(geo.blender_camera_matrix(scene["frame"]))
        ray = -C[:3, 2] + C[:3, 0] * (float(lm["x_frac"]) - .5) * scene["W"] / scene["f"]
        e, n = _enu(float(lm["lat"]), float(lm["lon"]), float(loc["lat"]), float(loc["lon"]))
        return {"angle": math.atan2(n, e) - math.atan2(ray[1], ray[0]), "anchor": anchor.tolist()}
    if "view_bearing_deg" in loc:                     # the photo looks that way: +Y of the scene must point there
        v = math.radians(loc["view_bearing_deg"])
        want = np.array([math.sin(v), math.cos(v)])
        options.sort(key=lambda a: -float(np.dot(_rot(a) @ np.array([0.0, 1.0]), want)))
    elif "bearing_deg" not in loc:
        options = [0.0]
    return {"angle": options[0], "anchor": anchor.tolist()}


def bridge_direction(scene: dict, loc: dict):
    """With a landmark turning the scene and the bridge's bearing on the map: the bridge's direction in the scene frame."""
    if "landmark" not in loc or "bearing_deg" not in loc:
        return None
    a = frame(scene, loc)["angle"]
    b = math.radians(loc["bearing_deg"])
    return (_rot(-a) @ np.array([math.sin(b), math.cos(b)])).round(5).tolist()


def embank(meta: dict, out: Path, ends, log=print) -> None:
    """Raises the ground to meet the bridge's ends (`ends`: [(x, y, z)]): an embankment sloping 1:2 down to the real ground.
    The heightmap, the grids for Blender and the trees follow."""
    g = np.load(meta["ground_file"])
    xs, ys, Z = g["x"], g["y"], g["z"].copy()
    X, Y = np.meshgrid(xs, ys)
    up = np.zeros_like(Z)
    for x, y, z in ends:
        up = np.maximum(up, z - np.hypot(X - x, Y - y) / 2 - Z)
    Z = Z + np.maximum(up, 0)
    log(f"  terrain: embankments at the bridge ends, up to {up.max():.1f} m")
    np.savez_compressed(out / "ground.npz", x=xs, y=ys, z=Z.astype(np.float32))
    lo, hi = meta["min_m"], meta["max_m"]
    q = np.round(np.clip((Z - lo) / max(hi - lo, 1e-3), 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(q[::-1].astype("<u2").copy()).save(out / "heightmap.png")
    h = ground_at(meta)
    for key in ("grid", "fine"):
        G = meta.get(key)
        if G:
            GX, GY = np.meshgrid(G["x"], G["y"])
            G["z"] = np.round(h(GX, GY), 2).tolist()
    f = meta.get("forest", {}).get("file")
    if f and Path(f).exists():
        T = np.load(f)
        T[:, 2] = h(T[:, 0], T[:, 1]) - .3
        np.save(f, T)
        fj = out / "foliage.json"
        if fj.exists():
            save_json(fj, foliage_json(T))


def _to_scene(fr: dict, lat0: float, lon0: float):
    """lat, lon -> (x, y) in the scene frame."""
    R, anchor = _rot(fr["angle"]), np.array(fr["anchor"])

    def f(lat, lon):
        """One point."""
        return R.T @ np.array(_enu(lat, lon, lat0, lon0)) + anchor
    return f


def ground_at(meta: dict):
    """Height of the terrain (scene frame, metres) at any x, y, from the saved grid."""
    g = np.load(meta["ground_file"])
    xs, ys, Z = g["x"], g["y"], g["z"]
    step = float(xs[1] - xs[0])

    def h(x, y):
        """Bilinear height at arrays (or numbers) x, y."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        r = ndimage.map_coordinates(Z, [np.atleast_1d((y - ys[0]) / step), np.atleast_1d((x - xs[0]) / step)], order=1, mode="nearest")
        return float(r[0]) if x.ndim == 0 else r.reshape(x.shape)
    return h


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
    to_scene = _to_scene(fr, lat0, lon0)
    step = size / (verts - 1)
    gy, gx = np.gradient(ndimage.gaussian_filter(Z, 1.5), step)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    w = layers(Z, slope, site)
    # a surface model: over forest it measures the canopy. The ground is lower; the trees go back on it as foliage
    canopy = float(loc.get("canopy_m", 12.0))
    Z = Z - canopy * ndimage.gaussian_filter(w[..., LAYERS.index("forest")], 3)
    river = None
    if loc.get("osm_water", True):                    # the map's river: a 30 m model blurs it into the banks
        import osm
        rings = osm.water(lat0, lon0, log=log)
        if rings:
            river = rasterize(rings, to_scene, xs, ys)
            Z, level, w = carve(Z, w, river, step, float(loc.get("river_depth_m", 1.5)))
            log(f"  terrain: river from OpenStreetMap, {river.sum() * step * step / 1e4:.0f} ha of water")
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
    np.savez_compressed(out / "ground.npz", x=xs.astype(np.float32), y=ys.astype(np.float32), z=Z.astype(np.float32))
    credits = [CREDIT]
    if river is not None:
        import osm
        credits.append(osm.CREDIT)
        V, F = water_mesh(river, level, xs, ys)
        np.savez_compressed(out / "water.npz", v=V.astype(np.float32), f=F.astype(np.int32))
    (out / "SOURCE.md").write_text("# Sources of this terrain\n\n" + "\n".join(f"- {c_}" for c_ in credits) + "\n", encoding="utf-8")
    keep_clear = [to_scene(*p) for p in loc.get("bridge_ends", [])]
    trees = forest(xs, ys, Z, w, slope, keep_clear, int(loc.get("max_trees", 200000)), float(loc.get("tree_spacing_m", 7.0)))
    np.save(out / "forest.npy", trees)
    save_json(out / "foliage.json", foliage_json(trees))
    meta["forest"] = {"file": str(out / "forest.npy"), "count": len(trees)}
    meta["ground_file"] = str(out / "ground.npz")
    meta["sources"] = credits
    if river is not None:
        meta["water_file"] = str(out / "water.npz")
    meta["bridge_ends_xy"] = [list(map(float, p)) for p in keep_clear]
    save_json(out / "terrain.json", meta)
    k = max(1, (verts - 1) // 400)                       # a coarse grid for Blender: 10 m cells
    meta["grid"] = {"x": xs[::k].round(2).tolist(), "y": ys[::k].round(2).tolist(), "z": Z[::k, ::k].round(2).tolist(),
                    "layer": w[::k, ::k].argmax(-1).astype(int).tolist()}
    r = float(loc.get("detail_m", 450))               # where one walks: the model's full detail
    ci = (xs > c[0] - r) & (xs < c[0] + r)
    ri = (ys > c[1] - r) & (ys < c[1] + r)
    meta["fine"] = {"x": xs[ci].round(2).tolist(), "y": ys[ri].round(2).tolist(), "z": Z[np.ix_(ri, ci)].round(2).tolist(),
                    "layer": w[np.ix_(ri, ci)].argmax(-1).astype(int).tolist()}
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


SPECIES = ("spruce", "fir", "pine")                    # the order of the variant column; the meshes are SM_conifer_<species>


def foliage_json(T) -> dict:
    """Trees for Unreal: cm, Y flipped, and which species each is."""
    return {"source": "Escenas3D: conifers where the forest layer is, on slopes under 40 degrees",
            "columns": ["x_cm", "y_cm", "z_cm", "yaw_deg", "scale", "species"], "species": list(SPECIES),
            "instances": [[round(x * 100, 1), round(-y * 100, 1), round(z * 100, 1), round(r, 1), round(s, 3), int(v)]
                          for x, y, z, r, s, v in np.asarray(T).tolist()]}


def forest(xs, ys, Z, w, slope, keep_clear, limit: int, spacing: float) -> np.ndarray:
    """Tree instances (x, y, z, yaw degrees, scale) in the scene frame: a jittered grid kept where the forest layer is,
    thinning out at its edges, none on steep rock, in the water or within 15 m of the bridge (`keep_clear`: its two ends)."""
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
    if len(keep_clear) == 2:
        a, b = np.asarray(keep_clear[0]), np.asarray(keep_clear[1])
        d = b - a
        t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
        keep &= np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1]) > 15
    X, Y, r, c = X[keep], Y[keep], r[keep], c[keep]
    if len(X) > limit:                                # too many: keep the nearest to the scene, it is where they show
        k = np.argsort(np.hypot(X, Y))[:limit]
        X, Y, r, c = X[k], Y[k], r[k], c[k]
    z = ndimage.map_coordinates(Z, [r, c], order=1) - .3
    # species: lodgepole pine on the low, gentle valley floor, subalpine fir up high, Engelmann spruce in between and along water
    s_ = ndimage.map_coordinates(slope, [r, c], order=1)
    u = rng.random(len(X))
    p_pine = np.clip(.55 - z / 300 - s_ / 60, .05, .6)
    p_fir = np.clip((z - 250) / 500, .05, .7)
    var = np.where(u < p_pine, 2, np.where(u < p_pine + p_fir, 1, 0))
    return np.column_stack([X, Y, z, rng.uniform(0, 360, len(X)), rng.uniform(.6, 1.25, len(X)), var]).astype(np.float32)


def rasterize(rings, to_scene, xs, ys) -> np.ndarray:
    """Water rings (lat, lon) -> boolean mask on the terrain grid (rows: y, columns: x). Holes (islands) are cut out."""
    from PIL import ImageDraw
    step = xs[1] - xs[0]
    im = Image.new("L", (len(xs), len(ys)), 0)
    dr = ImageDraw.Draw(im)
    for hole in (False, True):
        for ring, h in rings:
            if h != hole or len(ring) < 3:
                continue
            P = np.array([to_scene(la, lo) for la, lo in ring])
            dr.polygon([((x - xs[0]) / step, (y - ys[0]) / step) for x, y in P], fill=0 if hole else 1)
    return np.asarray(im, bool)


def carve(Z, w, river, step, depth):
    """Water level from the model's heights inside the river (smoothed along it), a bed `depth` below with sloping banks,
    and the layers: riverbed gravel under the water, no lakes the flat-ground guess made up near the river."""
    m = river.astype(np.float32)
    s = 60 / step                                     # 60 m: the level follows the valley, not the noise
    num, den = ndimage.gaussian_filter(np.where(river, Z, 0), s), ndimage.gaussian_filter(m, s)
    level = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0)
    low = ndimage.grey_erosion(np.where(river, Z, 1e4), size=5)            # where the model is lower still, it rules
    level = np.where(river, np.minimum(level, ndimage.gaussian_filter(np.where(low < 1e3, low, level), s / 3) + .3), level)
    dist = ndimage.distance_transform_edt(river) * step
    bed = level - np.minimum(depth, .25 + dist * .15)
    near = ndimage.binary_dilation(river, iterations=3) & ~river            # the banks just above the water
    Z = np.where(river, bed, np.where(near, np.maximum(Z, level + .4), Z))
    w = w.copy()
    wi, gi, fi = LAYERS.index("water"), LAYERS.index("gravel"), LAYERS.index("forest")
    zone = ndimage.binary_dilation(river, iterations=int(300 / step))      # around the map's river, trust the map
    w[..., wi] = np.where(zone, river.astype(np.float32), w[..., wi])
    w[..., gi] = np.where(near, 1.0, w[..., gi])
    w[..., fi] = np.where(river | near, 0, w[..., fi])
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-6)
    return Z, np.where(river, level, np.nan), w


def water_mesh(river, level, xs, ys):
    """The water surface: one quad per river cell at its level (slightly past the edges, so the banks close it)."""
    m = ndimage.binary_dilation(river, iterations=1)
    lv = np.where(np.isnan(level), np.nan, level)
    filled = ndimage.grey_dilation(np.nan_to_num(lv, nan=-1e4), size=3)
    lv = np.where(np.isnan(lv), filled, lv)
    r, c = np.nonzero(m[:-1, :-1] & m[1:, 1:])
    if not len(r):
        return np.zeros((0, 3)), np.zeros((0, 4), int)
    key = {}
    V, F = [], []

    def vid(i, j):
        """Index of the grid vertex (i, j), added once."""
        k = (i, j)
        if k not in key:
            key[k] = len(V)
            V.append((xs[j], ys[i], lv[min(i, len(ys) - 1), min(j, len(xs) - 1)]))
        return key[k]
    for i, j in zip(r.tolist(), c.tolist()):
        F.append((vid(i, j), vid(i, j + 1), vid(i + 1, j + 1), vid(i + 1, j)))
    V = np.array(V, float)
    V[:, 2] = np.where(V[:, 2] < -1e3, np.nanmedian(V[V[:, 2] > -1e3, 2]), V[:, 2])
    return V, np.array(F, int)
