"""Render <-> photo comparison with the same camera, and automatic matching of light and colors (no LLM)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import geometry as geo
import materials as mt
from common import CABINETS


def side_by_side(ref: Path, render: Path, dst: Path, overlay=False) -> Path:
    """Image with the photo and the render side by side; with `overlay`, also the blend of both."""
    a, b = Image.open(ref).convert("RGB"), Image.open(render).convert("RGB")
    b = b.resize(a.size, Image.LANCZOS)
    vs = [a, b] + ([Image.blend(a, b, .5)] if overlay else [])
    h = Image.new("RGB", (sum(v.width for v in vs) + 8 * (len(vs) - 1), a.height), "white")
    x = 0
    for v in vs:
        h.paste(v, (x, 0))
        x += v.width + 8
    dst.parent.mkdir(parents=True, exist_ok=True)
    h.save(dst)
    return dst


def read_ids(route: Path, size) -> np.ndarray:
    """ids.png (one flat color per object) -> array with the object number of each pixel; 0 is the background."""
    a = np.asarray(Image.open(route).convert("RGB").resize(size, Image.NEAREST)).astype(float)
    d = np.rint(a / 255 * 15).astype(int)
    return d[..., 0] + 16 * d[..., 1] + 256 * d[..., 2]


def _sat(a: np.ndarray) -> np.ndarray:
    """Saturation (0..1) of each pixel."""
    return (a.max(-1) - a.min(-1)) / np.maximum(a.max(-1), .02)


def measure(ref: Path, render: Path, ids_png: Path, ids: dict, e: dict) -> dict:
    """Per object and surface: mean color in the photo and in the render (common area) and silhouette overlap."""
    R = Image.open(render).convert("RGB")
    F = np.asarray(Image.open(ref).convert("RGB").resize(R.size, Image.LANCZOS)).astype(float) / 255
    R = np.asarray(R).astype(float) / 255
    I = read_ids(ids_png, (R.shape[1], R.shape[0]))
    groups: dict[str, np.ndarray] = {}
    for i, n in ids.items():
        groups[n] = groups.get(n, np.zeros(I.shape, bool)) | (I == int(i))
    by = {o["instance"]: o for o in e["objects"]}
    col, overlap = {}, {}
    occluded = None
    ext = bool(e.get("exterior"))
    if ext:                                            # facades and floors are compared only where the photo has nothing in front
        occluded = np.zeros(I.shape, bool)
        for f in {o["mask"] for o in e["objects"]} | {str(f) for f in [Path(ids_png).parent / "sky.png"] if f.exists()}:
            occluded |= np.asarray(Image.open(f).convert("L").resize((R.shape[1], R.shape[0]))) > 127
    for n, m in groups.items():
        z = m
        if n in by:
            mf = np.asarray(Image.open(by[n]["mask"]).convert("L").resize((R.shape[1], R.shape[0]))) > 127
            u = (m | mf).sum()
            overlap[n] = round(float((m & mf).sum() / u), 3) if u else 0.0
            z = m & mf
        elif occluded is not None:
            z = m & ~occluded
        z = geo.erode(z, 1) if z.any() else z
        if n in by and by[n].get("real_path") == "trellis":   # the tint does not touch chrome or whites: they do not count
            s = z & (_sat(F) > .25) & (_sat(R) > .25)
            z = s if s.sum() > .25 * z.sum() else z
        if z.sum() >= 25:
            mean = (lambda x: np.median(x, 0)) if ext and n.startswith("M_arq_") else (lambda x: x.mean(0))   # a sign or a reflection is not the wall
            col[n] = {"photo": mean(mt.to_linear(F[z])), "render": mean(mt.to_linear(R[z])), "px": int(z.sum())}
    err = [(np.abs(mt.a_srgb(c["photo"]) - mt.a_srgb(c["render"])).mean(), c["px"] ** .5) for c in col.values()]
    return {"colors": col, "overlap": overlap, "mean_overlap": round(float(np.mean(list(overlap.values()) or [0])), 3),
            "color_error": round(float(np.average([a for a, _ in err], weights=[b for _, b in err])), 4) if err else 1.0,
            "photo": F, "render": R}


def solve_lights(layers: dict[str, np.ndarray], photo: np.ndarray, zones: list[tuple[str, np.ndarray]]) -> dict[str, float]:
    """Relative intensity of each light group so that the light DISTRIBUTION is the photo's.

    Each material's own color is a free unknown: only how light changes within the same material counts.
    layers: linear image per group. zones: (material, mask). Everything at the same resolution.
    """
    from scipy.optimize import least_squares
    Y = np.array([.2126, .7152, .0722])
    ks = list(layers)
    L = [layers[k] @ Y for k in ks]
    P = mt.to_linear(photo) @ Y
    H, W = P.shape
    rows, mats, weights, obj = [], [], [], []
    yy, xx = np.mgrid[:H, :W]
    cell = (yy * 8 // H) * 8 + xx * 8 // W
    for n, m in zones:
        for c in np.unique(cell[m]):
            z = m & (cell == c)
            if z.sum() >= 25:
                rows.append([float(np.median(l[z])) for l in L])
                obj.append(float(np.log(max(np.median(P[z]), 2e-3))))
                mats.append(n)
                weights.append(z.sum() ** .25)
    if len(obj) < 8:
        return {k: 1.0 for k in ks}
    A, b, w = np.array(rows), np.array(obj), np.array(weights)
    _, im = np.unique(mats, return_inverse=True)
    sw = np.bincount(im, w)

    def residual(x):
        d = np.log(A @ np.exp(x) + 1e-4) - b
        d = d - (np.bincount(im, w * d) / sw)[im]       # remove each material's mean: that is its color
        return np.concatenate([w * d, .12 * w.sum() ** .5 * x])
    x = least_squares(residual, np.zeros(len(ks)), bounds=(np.log(.15), np.log(6)), loss="soft_l1").x
    a = np.exp(x)
    level = np.median(np.log(A.sum(1) + 1e-4) - np.log(A @ a + 1e-4))   # same overall level: exposure goes separately
    return {k: float(v) for k, v in zip(ks, a * np.exp(level))}


def match_lights(c, e: dict, r: dict, ids: dict) -> dict[str, float]:
    """Sets in `e['light']` the strength of each light group, with the per-group images left by assemble_scene.py."""
    z = np.load(c.tmp / "lights.npz")
    layers = {k: z[k] for k in z.files}
    h, w = next(iter(layers.values())).shape[:2]
    photo = np.asarray(Image.fromarray((r["photo"] * 255).astype(np.uint8)).resize((w, h), Image.BOX)).astype(float) / 255
    I = read_ids(c.tmp / "ids.png", (w, h))
    kind = {o["instance"]: "cabinet" if o["kind"] in CABINETS else o["asset"] for o in e["objects"]}
    by = {o["instance"]: o for o in e["objects"]}
    zones = []
    for i, n in ids.items():
        m = I == int(i)
        if n.startswith("M_arq_exterior") or n == "M_arch_glass" or not m.any():
            continue
        if n in by:
            m &= np.asarray(Image.open(by[n]["mask"]).convert("L").resize((w, h))) > 127
        zones.append((kind.get(n, n), m))
    f = solve_lights(layers, photo, zones)
    for k, v in f.items():
        lim = {"sun": (.7, 3), "sky": (.4, 1.6)}.get(k, (.05, 12)) if e.get("exterior") else (.05, 12)   # outdoors the sun rules
        e["light"][k] = float(np.clip(e["light"].get(k, 1.0) * v, *lim))
    return f


def correct(c, e: dict, r: dict, first: bool) -> bool:
    """One correction step: global exposure and tone first; then the color of each material separately."""
    light, col = e["light"], r["colors"]
    if not col:
        return False
    w = np.array([v["px"] ** .5 for v in col.values()])
    q = np.array([np.log(np.maximum(v["photo"], 2e-3) / np.maximum(v["render"], 2e-3)) for v in col.values()])
    order = np.argsort(q.mean(1))
    cw = np.cumsum(w[order])
    g = float(q.mean(1)[order][np.searchsorted(cw, cw[-1] / 2)])   # weighted median
    light["exposure"] = float(np.clip(light.get("exposure", 0) + .8 * g / np.log(2), -4, 5))
    if first and e.get("exterior"):                  # the sun already has its color
        return True
    if first:
        tone = np.average(q - q.mean(1, keepdims=True), axis=0, weights=w)
        for k, base in (("interior_color", [1, .93, .82]), ("window_color", [1, .90, .74])):
            x = np.array(light.get(k, base)) * np.exp(.5 * tone)
            light[k] = np.clip(x / x.max(), .25, 1).tolist()
        return True
    # color per material: what remains after the global exposure
    groups, by = {}, {o["instance"]: o for o in e["objects"]}
    for n, v in col.items():
        q = np.log(np.maximum(v["photo"], 2e-3) / np.maximum(v["render"], 2e-3)) - g
        if n.startswith("M_arq_"):
            k = n[6:]
            m = e["arch_materials"].get(k)
            if k.startswith("exterior") and m:          # what glows outside: the emission is adjusted, without compensating exposure
                q = np.log(np.clip(v["photo"], 2e-3, .55) / np.maximum(v["render"], 2e-3)) - g   # below white, or the landscape is lost
                m["emission"] = float(np.clip(m.get("emission", 1) * np.exp(np.clip(q.mean() + .2 * g, -1, .5)), .05, 6))
            elif k not in ("glass", "interior_ed") and not k.startswith("dem_"):   # the real ground is not where the photo shows it
                f = _factor(q)
                if np.abs(f - 1).max() >= .03:
                    _scale(c, m, f, c.output / "objects" / "architecture" / "textures")
        elif n in by and v["px"] >= 60 and by[n].get("category") != "car" and by[n]["template"] != "tree":   # paint already applied; tree crowns with sky behind
            o = by[n]                                  # furniture of the same set shares the correction
            key = "cabinet" if o["kind"] in CABINETS else o["kind"] if o["real_path"] != "trellis" else o["asset"]
            groups.setdefault(key, []).append((o["asset"], v))
    changes = {}
    for xs in groups.values():
        w = [v["px"] for _, v in xs]                    # first average the light and then divide: in the dark the ratio is noise
        photo, rend = (np.average([v[k] for _, v in xs], axis=0, weights=w) for k in ("photo", "render"))
        f = _factor(np.log(np.maximum(photo, 2e-3) / np.maximum(rend, 2e-3)) - g)
        if np.abs(f - 1).max() >= .03:
            changes.update({a: f for a, *_ in xs})
    if changes:
        tint_glbs(c, e, changes)
    return True


def _factor(q) -> np.ndarray:
    """Linear factor per channel: brightness is corrected almost fully; hue, more cautiously."""
    return np.clip(np.exp(.8 * q.mean() + .6 * (q - q.mean())), .5, 1.8)


def _scale(c, m: dict | None, f, d: Path):
    """Multiplies by `f` the color of an architecture material, texture included."""
    if not m:
        return
    m["color"] = mt.a_srgb(mt.to_linear(m["color"][:3]) * f).tolist()
    base = (m.get("tex") or {}).get("base")
    if base:
        p = Path(base)
        root = p.stem.split("__")[0]
        n = d / f"{root}__{mt._h(m['color'])}.jpg"
        d.mkdir(parents=True, exist_ok=True)
        t = mt.to_linear(np.asarray(Image.open(p).convert("RGB")).astype(float) / 255) * f
        Image.fromarray((mt.a_srgb(t) * 255).astype(np.uint8)).save(n, quality=94)
        m["tex"]["base"] = str(n)


def tint_glbs(c, e: dict, factors: dict[str, np.ndarray]):
    """Re-exports the assets with the corrected color. Each round starts from the scene's current GLB."""
    from common import ROOT, blender, save_json
    batch = []
    for a, f in factors.items():
        o = next(o for o in e["objects"] if o["asset"] == a)
        ac = np.array(o.get("tint", [1, 1, 1])) * f
        lim = (.4, 6) if o["real_path"] == "trellis" else (.3, 3)
        new_ = np.clip(ac, *lim)
        lum = float(np.exp(np.log(new_).mean()))
        if o["real_path"] == "trellis":                # the color already comes from the photo: it is only nudged
            new_ = lum * np.clip(new_ / lum, .8, 1.25)
        f = new_ / np.array(o.get("tint", [1, 1, 1]))
        for k in e["objects"]:
            if k["asset"] == a:
                k["tint"] = new_.tolist()
        batch.append({"glb": o["glb"], "fbx": o["fbx"], "name": a, "factor": f.tolist(), "neutrals": o["real_path"] == "trellis"})
    blender(c.cfg, ROOT / "scripts" / "blender" / "tint.py", save_json(c.tmp / "tint.json", batch), log_name=f"tint_{c.name}")
