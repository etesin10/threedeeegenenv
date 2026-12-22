"""Exterior scenes: from masks + point map to terrain, buildings, vegetation, cars and sky. No LLM.

Same frame as interiors (Z up, floor at z=0, +Y toward the back, meters) and the same `scene.json`, with
"exterior": {terrain, buildings, slabs, sky}. What repeats (plants, rocks, cars) are instances of a few models.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage

import geometry as geo
import materials as mt
from common import slug
from layout import _edge, ray_plane

# kind: (query for SAM 3, maximum, category, model, typical size cm, advantage when sharing pixels)
VOCABULARY = {
    "sky": ("sky", 1, "zone", None, None, 0), "asphalt": ("asphalt parking lot", 2, "zone", None, None, 0), "street": ("road", 2, "zone", None, None, 0),
    "lawn": ("grass", 4, "zone", None, None, 0), "soil": ("soil", 4, "zone", None, None, 0), "sidewalk": ("sidewalk", 2, "zone", None, None, 0),
    "curb": ("curb", 4, "zone", None, None, 0), "trail": ("stone path", 2, "zone", None, None, 0), "gravel": ("gravel", 2, "zone", None, None, 0),
    "building": ("building", 6, "building", None, None, 0), "window": ("window", 30, "opening", None, None, 0),
    "gate": ("garage door", 4, "opening", None, None, .1), "door": ("door", 4, "opening", None, None, 0),
    "car": ("car", 24, "car", "sedan_car", [182, 455, 146], 0), "suv": ("suv", 12, "car", "suv", [188, 465, 170], 0),
    "pickup": ("pickup truck", 4, "car", "pickup", [200, 560, 185], .1),
    "conifer": ("conifer tree", 8, "plant", "conifer", [350, 350, 800], .15), "tree": ("tree", 12, "plant", "tree", [400, 400, 600], 0),
    "bush": ("bush", 40, "plant", "bush", [90, 90, 70], 0), "flowering_bush": ("flowering shrub", 20, "plant", "bush", [70, 70, 50], .08),
    "lavender": ("lavender", 12, "plant", "clump", [110, 100, 70], .12), "clump": ("ornamental grass", 20, "plant", "clump", [60, 60, 40], .05),
    "hedge": ("hedge", 8, "plant", "bush", [200, 90, 90], -.05),
    "rock": ("boulder", 40, "rock", "rock", [70, 50, 45], 0), "slab": ("paving stone", 40, "slab", None, None, 0),
    "signal": ("sign post", 6, "post", "signal", [35, 5, 180], 0),
    "water": ("water", 3, "zone", None, None, 0),
    "bridge": ("bridge", 2, "bridge", None, None, .3),
    "mountain": ("mountain", 3, "far", None, None, .3), "forest": ("forest", 3, "far", None, None, 0),
}
FLOORS = {"street": "asphalt", "asphalt": "asphalt", "lawn": "lawn", "soil": "soil", "sidewalk": "sidewalk", "curb": "sidewalk", "trail": "soil", "gravel": "gravel",
          "water": "water"}
CATEGORIES = ["asphalt", "lawn", "soil", "sidewalk", "gravel", "water"]                     # order of the terrain map indices
WORDS_EXT = re.compile(r"\b(exterior|jardin|jardín|calle|edificio|fachada|parque|bosque|aparcamiento|carretera|plaza|playa|"
                          r"outdoor|street|building|facade|park|forest|parking|road|courtyard)\b", re.I)
PAINTS = {"white": [.80, .80, .79], "silver": [.56, .57, .58], "gray": [.28, .29, .31], "black": [.05, .05, .055], "red": [.55, .05, .06],
            "blue": [.10, .20, .42], "green": [.10, .26, .16], "beige": [.55, .48, .38]}


def vocabulary() -> list[dict]:
    """The same fields as the interior list, so the segmentation can be reused."""
    return [{"id": t, "name": t, "kind": t, "query": c, "max": n, "category": cl, "model": mo, "route": "zone", "template": None,
             "support": "floor", "size_cm": med or [100, 100, 100], "description": c, "advantage": v, "unique": False, "faces_toward": None, "against_wall": False}
            for t, (c, n, cl, mo, med, v) in VOCABULARY.items()]


def is_exterior(dets_sky: list[dict], H: int, W: int) -> bool:
    """Sky that touches the top edge across the width and takes a good part of the photo: it is not a window."""
    u = np.zeros((H, W), bool)
    for d in dets_sky:
        if d["score"] >= .6:
            u |= geo.load_mask(d["mask"])
    return bool(u.mean() > .08 and u[:4].any(0).mean() > .35)


# ------------------------------------------------------------------ sharing out detections
MINIMUM = {"zone": .45, "building": .45, "opening": .5, "car": .5, "plant": .5, "rock": .5, "slab": .5, "post": .6, "extra": .6,
           "bridge": .45, "far": .45}
GROUP = {"car": 0, "plant": 1, "rock": 2, "slab": 3, "opening": 4, "building": 5, "post": 6, "extra": 7, "bridge": 8, "far": 9}


def assign(dets: list[dict], objs: list[dict]) -> list[dict]:
    """Each region, a single object: the best score wins (with an advantage for the more specific names)."""
    by = {o["query"]: o for o in objs}
    ds = [{**d, "obj": by[d["label"]]} for d in dets if d["label"] in by]
    ds = [d for d in ds if d["score"] >= MINIMUM[d["obj"]["category"]]]
    res, free_ = [d for d in ds if d["obj"]["category"] == "zone"], []
    masks_: dict[str, np.ndarray] = {}
    for d in sorted((d for d in ds if d["obj"]["category"] != "zone"), key=lambda d: -(d["score"] + d["obj"]["advantage"])):
        m = masks_[d["mask"]] = geo.load_mask(d["mask"])
        a, g = m.sum(), GROUP[d["obj"]["category"]]
        bad = False
        for e in free_:
            me, ge = masks_[e["mask"]], GROUP[e["obj"]["category"]]
            overlap_px = (m & me).sum()
            if not overlap_px:
                continue
            if (g == ge and overlap_px > .5 * min(a, me.sum())) or ({g, ge} in ({1, 2}, {0, 1}, {0, 4}, {3, 4}, {2, 3}) and overlap_px > .6 * a) \
                    or overlap_px > .75 * (m | me).sum() or (g == 7 and overlap_px > .6 * a):
                bad = True
                break
        if not bad:
            free_.append(d)
    pending_links = [(d, geo.load_mask(d["mask"])) for d in ds if d["obj"]["kind"] == "suv" and d["score"] >= .55]
    for d in free_:                                   # "car" always beats "suv": if the same car is also an suv, it is one
        if d["obj"]["kind"] == "car" and any((m & masks_[d["mask"]]).sum() > .7 * (m | masks_[d["mask"]]).sum() for _, m in pending_links):
            d["obj"] = next(o for o in objs if o["kind"] == "suv")
    return res + free_


# ------------------------------------------------------------------ construction
class View:
    """Photo + points in the scene frame, with the terrain height z(y)."""

    def __init__(self, P, f, frame, img):
        """P: point map of the photo; f: focal in pixels; frame: axes and position of the camera."""
        self.H, self.W = P.shape[:2]
        self.f, self.frame, self.img = f, frame, img
        self.Q, self.N = geo.to_room(P, frame), geo.normals(P) @ frame["R"].T
        self.ok = np.isfinite(self.Q).all(2)
        self.profile = np.array([[0.0, 0.0], [1000.0, 0.0]])
        self.c = dict(Q=self.Q, N=self.N, frame=frame, f=f, W=self.W, H=self.H, walls={})

    def measure_profile(self, floor, cap):
        """Terrain height by distance (the median by bands, smoothed)."""
        q = self.Q[geo.erode(floor, 2) & self.ok]
        edges = np.concatenate([np.arange(0, 12, .8), np.arange(12, max(cap, 13), 2.5)])
        ys, zs = [], []
        for a, b in zip(edges, edges[1:]):
            s = q[(q[:, 1] >= a) & (q[:, 1] < b), 2]
            if len(s) > 60:
                ys.append((a + b) / 2)
                zs.append(float(np.median(s)))
        if len(ys) >= 3:
            zs = ndimage.gaussian_filter1d(np.array(zs), 1.2, mode="nearest")
            self.profile = np.column_stack([ys, np.where(np.abs(zs) < .05, 0, zs)])

    def z(self, y):
        """Terrain height at distance `y`."""
        return np.interp(y, self.profile[:, 0], self.profile[:, 1])

    def to_floor(self, u, v) -> np.ndarray:
        """Pixels -> terrain points."""
        b = ray_plane(u, v, self.c, 2, 0.0)
        t = np.asarray(self.frame["t"])
        p = b
        for _ in range(6):
            z = self.z(p[..., 1])
            p = t + (b - t) * ((z - t[2]) / -t[2])[..., None]
        return p


def build(P: np.ndarray, f: float, dets: list[dict], cfg: dict, img: np.ndarray, log=print) -> dict:
    """Point map + detections -> exterior description (scene.json): terrain, buildings, slabs and objects."""
    H, W = P.shape[:2]

    def union(*ts):
        u = np.zeros((H, W), bool)
        for d in dets:
            if d["obj"]["kind"] in ts:
                u |= geo.load_mask(d["mask"])
        return u
    eds = sorted((d for d in dets if d["obj"]["category"] == "building"), key=lambda d: -d["area"])
    structure = union(*[t for t, x in VOCABULARY.items() if x[2] in ("bridge", "far")])   # a bridge deck often answers to "road"
    floor = union(*FLOORS) & ~structure
    ed = geo.load_mask(eds[0]["mask"]) if eds else None
    frame = geo.room_frame(P, floor, ed)
    v = View(P, f, frame, img)
    cap = float(np.nanpercentile(v.Q[..., 1][ed & v.ok], 5)) if ed is not None else 40.0
    v.measure_profile(floor & (np.nan_to_num(v.Q[..., 1], nan=1e9) < cap + 2), cap)
    log(f"  exterior: camera at {frame['t'][2]:.2f} m, {len(eds)} building(s), the largest at {cap:.0f} m")
    clutter = union(*[t for t, x in VOCABULARY.items() if x[2] in ("car", "plant", "rock", "post")])
    openings = [d for d in dets if d["obj"]["category"] == "opening"]
    buildings = [b for i, d in enumerate(eds[:6]) if (b := _building(d, v, openings, clutter, principal=i == 0, n=i))]
    bridges = [b for i, d in enumerate(d for d in dets if d["obj"]["category"] == "bridge") if (b := _bridge(d, v, i, cfg.get("bridge_params")))]
    structure = union(*[t for t, x in VOCABULARY.items() if x[2] == "far"])    # a "bridge" that did not hold up as one is ground again
    for b in bridges:
        structure |= geo.load_mask(b["mask"])
    photo = cfg.get("photo_textures", True)            # False: nothing in the scene is made of the photo's own pixels
    objs, far_objs = _objects(dets, v, buildings, structure, union(*[t for t, c in FLOORS.items() if c in PHOTO_GROUND]) if photo else None,
                              FAR_CARD if photo else float("inf"))
    backdrops = [b for i, d in enumerate(d for d in dets if d["obj"]["category"] == "far") if (b := _backdrop(d, v, i, relief=not photo))]
    far_d = float(np.median([b["depth"] for b in backdrops])) if backdrops else 2 * FAR_CARD
    if photo:
        backdrops += [b for i, (d, y) in enumerate(far_objs) if (b := _backdrop(d, v, len(backdrops) + i, y if y > FAR_CARD else far_d))]
    sky_d = max((d for d in dets if d["obj"]["kind"] == "sky"), key=lambda d: d["area"], default=None)
    overcast = False
    if sky_d is not None:
        s = img[geo.load_mask(sky_d["mask"])].astype(float) / 255
        overcast = bool(len(s) > 500 and (s.max(1) - s.min(1)).mean() < .07 and s.mean() > .5)   # grey and bright: soft light, no sun
    if bridges or backdrops:
        log(f"  {len(bridges)} bridge(s), {len(backdrops)} far backdrop(s)")
    e = {"W": W, "H": H, "f": f, "frame": {"R": frame["R"].tolist(), "t": frame["t"].tolist()}, "walls": {}, "windows": [],
         "floor_quality": float(frame["floor_quality"]), "ceiling": 0.0, "objects": objs}
    terr = _terrain(dets, v, buildings, structure, max([b["depth"] for b in backdrops if b["depth"] < 400] + [0.0]))
    L = terr["limits"]
    e["limits"] = {"x0": L[0], "x1": L[1], "y0": L[2], "y1": L[3]}
    e["exterior"] = {"terrain": terr, "buildings": buildings, "slabs": _slabs(dets, v), "bridges": bridges, "backdrops": backdrops,
                     "overcast": overcast}
    e["center"] = [float(np.median([o["pos"][0] for o in objs] or [0])), min(cap * .5, 14.0), 1.5]
    return e


# ------------------------------------------------------------------ buildings
AXES = {"front": (1, -1), "faces_right": (0, 1), "faces_left": (0, -1)}            # (axis of the normal, sign)


def _building(d, v: View, openings, clutter, principal: bool, n: int) -> dict | None:
    """Facades = vertical planes; each one gives a volume with the profile of its top edge."""
    m = geo.load_mask(d["mask"])
    me = geo.erode(m, 2) & v.ok
    q, nn = v.Q[me], v.N[me]
    if len(q) < 150:
        return None
    vol, total = [], len(q)
    for face, (axis, sg) in AXES.items():
        s = nn[:, axis] * sg > .75
        if s.sum() < max(120, .06 * total):
            continue
        x = q[s][:, axis]
        step, sep = (.25, 1.6) if principal else (.6, 6.0)
        h, b = np.histogram(x, np.arange(np.percentile(x, .5) - step, np.percentile(x, 99.5) + 2 * step, step))
        h = ndimage.gaussian_filter1d(h.astype(float), 1.5)
        peaks: list[float] = []
        for i in np.argsort(-h):
            if h[i] < .07 * h.max() and peaks:
                break
            if all(abs(b[i] - p) > sep for p in peaks):
                peaks.append(float(b[i] + step / 2))
        for p in peaks[:5 if principal else 2]:
            y = _volume(v, me, face, axis, sg, p, sep * .6, principal)
            if y:
                vol.append(y)
    if principal:
        vol = [y for y in vol if y["px"] > .012 * total]
    vol.sort(key=lambda y: -y["px"])
    uniques: list[dict] = []                            # the same wall seen as two planes: the most visible one stays
    for y in vol:
        if not any(z["face"] == y["face"] and abs(z["flat"] - y["flat"]) < (2.6 if principal else 7)
                   and min(z["u1"], y["u1"]) - max(z["u0"], y["u0"]) > .6 * (y["u1"] - y["u0"]) for z in uniques):
            uniques.append(y)
    vol = uniques
    if not principal:                                  # at the back: the most visible face and, maybe, another
        vol = vol[:2]
    if not vol:
        return None
    fronts = sorted((y for y in vol if y["face"] == "front"), key=lambda y: y["flat"])
    for y in vol:
        y["back"] = float(np.clip(.6 * (y["u1"] - y["u0"]), 5, 16))
        if y in fronts:                               # it reaches the next facade that touches it from behind
            sig = [z["flat"] for z in fronts if z["flat"] > y["flat"] + 1 and z["u0"] < y["u1"] and z["u1"] > y["u0"]]
            y["back"] = float(sig[0] - y["flat"]) + .05 if sig else y["back"]
            if y["flat"] > fronts[0]["flat"] and y["z_base"] > 4:   # set-back storey: it rests on the roof in front
                y["z0"] = y["z_base"] - .6
    res = {"id": f"building_{n + 1}", "principal": principal, "volumes": vol, "openings": [], "mask": d["mask"]}
    if principal:
        for h in openings:
            hm = geo.load_mask(h["mask"])
            if (hm & ndimage.binary_dilation(m, iterations=3)).sum() < .6 * hm.sum():
                continue
            g = _opening(h, hm, v, vol)
            if g and not any(_overlap(g, k) > .35 for k in res["openings"]):
                res["openings"].append(g)
        for y in vol:
            _segments(y, v, m & ~clutter, res["openings"])
        _match(res["openings"])
    return res


def _pix(m, v, axis, flat):
    """Mask pixels brought to the vertical plane: (along, z)."""
    ys, xs = np.where(m)
    p = ray_plane(xs + .5, ys + .5, v.c, axis, flat)
    return p[:, 1 - axis], p[:, 2]


def _volume(v, me, face, axis, sg, flat, tol, principal):
    """A facade plane -> building body: from u0 to u1, with the profile of its top edge. None if it is very small."""
    s = me & (np.abs(np.nan_to_num(v.Q[..., axis], nan=1e9) - flat) < tol) & (v.N[..., axis] * sg > .5)
    s = ndimage.binary_opening(s, iterations=1)
    if s.sum() < 100:
        return None
    u, z = _pix(s, v, axis, flat)
    u0, u1 = np.percentile(u, [.4, 99.6])
    if u1 - u0 < 1.2:
        return None
    n = int(np.clip((u1 - u0) / .4, 6, 160))
    k = np.clip(((u - u0) / (u1 - u0) * n).astype(int), 0, n - 1)
    top = np.array([np.percentile(z[k == i], 99) if (k == i).sum() > 3 else np.nan for i in range(n)])
    c = u0 + (np.arange(n) + .5) * (u1 - u0) / n
    present = np.isfinite(top)
    # a tree in front cuts the edge: the valleys of the profile are skipped
    env = ndimage.maximum_filter1d(np.where(present, top, -9), max(3, int(5 / ((u1 - u0) / n))))
    present &= np.where(present, top, -9) > env - .7
    if present.sum() < 3:
        return None
    profile = np.interp(c, c[present], ndimage.median_filter(top[present], 5, mode="nearest"))
    pts = _simplify(np.column_stack([np.r_[u0, c[1:-1], u1], profile]), .15 if principal else .6)
    return {"face": face, "flat": float(flat), "u0": float(u0), "u1": float(u1), "profile": pts.tolist(), "z0": None,
            "z_base": float(np.percentile(z, 2)), "px": int(s.sum())}


def _simplify(p, tol):
    """Douglas-Peucker."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    d = np.abs(p[:, 1] - np.interp(p[:, 0], [a[0], b[0]], [a[1], b[1]]))
    i = int(d.argmax())
    if d[i] < tol or i in (0, len(p) - 1):
        return np.array([a, b])
    return np.concatenate([_simplify(p[:i + 1], tol)[:-1], _simplify(p[i:], tol)])


def _overlap(a, b):
    """Part of the smaller opening covered by the other (0 if they are on different facades)."""
    if a["vol"] != b["vol"]:
        return 0
    i = max(0, min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])) * max(0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]))
    return i / min((a["u1"] - a["u0"]) * (a["z1"] - a["z0"]), (b["u1"] - b["u0"]) * (b["z1"] - b["z0"]))


def _opening(h, hm, v, vol):
    """Window, door or gate: rectangle on the facade it belongs to."""
    q = v.Q[geo.erode(hm, 1) & v.ok]
    if len(q) < 15:
        return None
    cen, best = np.median(q, 0), None
    for k, y in enumerate(vol):
        axis = AXES[y["face"]][0]
        if y["u0"] - .5 < cen[1 - axis] < y["u1"] + .5:
            dis = abs(cen[axis] - y["flat"])
            if best is None or dis < best[0]:
                best = (dis, k, axis)
    if not best or best[0] > 2.5:
        return None
    y = vol[best[1]]
    u, z = _pix(hm, v, best[2], y["flat"])
    (u0, u1), (z0, z1) = np.percentile(u, [2, 98]), np.percentile(z, [2, 98])
    ceiling = float(np.interp((u0 + u1) / 2, *np.array(y["profile"]).T))
    u0, u1, z1 = max(u0, y["u0"] + .12), min(u1, y["u1"] - .12), min(z1, ceiling - .25)
    if u1 - u0 < .4 or z1 - z0 < .4:
        return None
    t = h["obj"]["kind"]
    return {"vol": best[1], "kind": t, "u0": float(u0), "u1": float(u1), "z0": float(z0), "z1": float(z1),
            "color": mt.mask_color(v.img, hm), "mask": h["mask"]}


def _match(hs):
    """Windows on the same storey share heights, like in a real building."""
    for k in {h["vol"] for h in hs}:
        pend = [h for h in hs if h["vol"] == k and h["kind"] == "window"]
        while pend:
            c = (pend[0]["z0"] + pend[0]["z1"]) / 2
            row = [h for h in pend if abs((h["z0"] + h["z1"]) / 2 - c) < .6]
            z0, z1 = np.median([h["z0"] for h in row]), np.median([h["z1"] for h in row])
            for h in row:
                if abs(h["z0"] - z0) < .5 and abs(h["z1"] - z1) < .5:
                    h["z0"], h["z1"] = float(z0), float(z1)
            pend = [h for h in pend if not any(h is x for x in row)]


def _segments(y, v, mm, openings):
    """Facade stretches with clearly different colors (e.g. new wood and weathered wood)."""
    axis = AXES[y["face"]][0]
    s = mm & (np.abs(np.nan_to_num(v.Q[..., axis], nan=1e9) - y["flat"]) < 1.2)
    for h in openings:
        s &= ~ndimage.binary_dilation(geo.load_mask(h["mask"]), iterations=3)
    s = geo.erode(s, 2)
    u, z = _pix(s, v, axis, y["flat"])
    col = v.img[s].astype(float) / 255
    y["segments"] = [{"u0": y["u0"], "u1": y["u1"], "color": np.median(col, 0).tolist() if len(col) else [.5, .45, .4]}]
    n = int((y["u1"] - y["u0"]) / 1.0)
    if len(col) < 300 or n < 8:
        return
    b = np.clip(((u - y["u0"]) / (y["u1"] - y["u0"]) * n).astype(int), 0, n - 1)
    C = np.array([np.median(col[b == i], 0) if (b == i).sum() > 12 else [np.nan] * 3 for i in range(n)])
    ok = np.isfinite(C[:, 0])
    if ok.sum() < 6:
        return
    sat = np.interp(np.arange(n), np.where(ok)[0], (C[ok, 0] - C[ok, 2]) / np.maximum(C[ok].max(1), .05))
    sat = ndimage.median_filter(sat, 3, mode="nearest")
    g, i = max((abs(sat[:i].mean() - sat[i:].mean()) - .5 * (sat[:i].std() + sat[i:].std()), i) for i in range(3, n - 2))
    if g > .10:                                        # the cut that best separates two finishes
        c = y["u0"] + i * (y["u1"] - y["u0"]) / n
        y["segments"] = [{"u0": a, "u1": b_, "color": np.median(col[(u >= a) & (u < b_)], 0).tolist()} for a, b_ in ((y["u0"], c), (c, y["u1"]))]


# ------------------------------------------------------------------ loose objects
FAR_CARD = 45.0      # m: from here on a loose object is a picture of itself (it covers a few pixels and is only seen from the camera)


PHOTO_GROUND = ("gravel", "soil", "water")     # grounds textured with the photo itself (see scene._ground_photo)


def _objects(dets, v: View, buildings, structure=None, photo_ground=None, far_card=FAR_CARD) -> tuple[list[dict], list[tuple[dict, float]]]:
    """Places what is loose on the terrain (cars, plants, rocks, posts...) and shares out the models.
    Far away ones are returned apart, with their distance, to become photo cards."""
    objs, far = [], []
    walls_ = [y for b in buildings for y in b["volumes"] if b["principal"] and y["face"] == "front"]
    for d in dets:
        o = d["obj"]
        fn = {"car": _car, "plant": _plant, "rock": _rock, "post": _post, "extra": _extra}.get(o["category"])
        if not fn:
            continue
        m = geo.load_mask(d["mask"])
        q = v.Q[geo.erode(m, 2) & v.ok]
        if structure is not None:                     # a tree seen through a railing: the railing points are not the tree
            q_ = v.Q[geo.erode(m & ~structure, 2) & v.ok]
            q = q_ if len(q_) >= max(12, .25 * len(q)) else q
        if len(q) < 12:
            continue
        x0, y0, x1, y1 = d["bbox"]
        yc = float(np.percentile(q[:, 1], 30))
        if o["category"] == "rock" and photo_ground is not None and _small_stone(d["bbox"], yc, v, photo_ground):
            continue                                  # the photo on the ground already shows it, at its real size
        if o["category"] != "extra" and (yc > far_card or _behind(m, structure, d["bbox"])):
            far.append((d, yc))
            continue
        foot = v.to_floor([(x0 + x1) / 2], [y1 - .5])[0]
        if o["category"] != "car" and 0 < foot[1] and abs(foot[1] - yc) < .3 * yc + .4:
            yc = float(foot[1])                         # it is visible where it touches the ground: that pixel rules
        p = ray_plane([x0, x1, (x0 + x1) / 2, (x0 + x1) / 2], [(y0 + y1) / 2, (y0 + y1) / 2, y0, y1], v.c, 1, yc)
        width, height = float(p[1, 0] - p[0, 0]), float(p[2, 2] - v.z(yc))
        base = {"kind": o["kind"], "object_id": o["id"], "route": "template", "template": o["model"], "support": "floor", "mask": d["mask"],
                "bbox": d["bbox"], "score": d["score"], "area": d["area"], "unique": False, "faces_toward": None, "description": o["description"],
                "query": o["query"], "category": o["category"], "rot": 0.0}
        for r in fn(base, o, v, m, q, yc, p, width, height, mt.mask_color(v.img, m)):
            r["pos"][2] = float(v.z(r["pos"][1]))
            if o["category"] != "car" or not any(y["flat"] - .3 < r["pos"][1] < y["flat"] + y["back"] and y["u0"] - 1 < r["pos"][0] < y["u1"] + 1 for y in walls_):
                objs.append(r)
    _models(objs)
    n: dict[str, int] = {}
    for o in objs:
        n[o["asset"]] = n.get(o["asset"], 0) + 1
        o["instance"] = f"{o['asset']}_{n[o['asset']]}"
    return objs, far


def _small_stone(bbox, y, v: View, ground) -> bool:
    """A stone under 70 cm lying on gravel or soil: one more pebble of the ground."""
    x0, _, x1, y1 = (int(a) for a in bbox)
    w = (x1 - x0) * y / v.f
    ring = ground[min(y1 + 3, ground.shape[0] - 1), max(x0 - 5, 0):x1 + 5]
    return bool(w < .7 and ring.size and ring.mean() > .5)


def _behind(m, structure, bbox) -> bool:
    """Standing behind the bridge: right under the mask there is the structure, not ground."""
    if structure is None:
        return False
    x0, _, x1, y1 = (int(a) for a in bbox)
    below = structure[min(y1 + 2, structure.shape[0] - 1), x0:x1]
    return bool(below.size and below.mean() > .6)


def _plant(base, o, v, m, q, yc, p, width, height, col):
    """A tree is one instance; a mass of bushes is filled with several identical plants."""
    if height < .12 or width < .1:
        return []
    t, b = o["kind"], _edge(base["bbox"], v.W, v.H)
    height = max(height, .15)
    if t in ("conifer", "tree"):
        if b["left"] or b["right"]:
            width = max(width, .55 * height)
        cx = float((p[0, 0] + p[1, 0]) / 2)
        if t == "tree":                               # the trunk says where it is, not the crown
            ys, xs = np.where(m)
            low = ys > ys.max() - .1 * (ys.max() - ys.min())
            cx = float(ray_plane([np.median(xs[low])], [ys.max()], v.c, 1, yc)[0, 0])
        w = min(width, height)
        return [{**base, "pos": [cx, yc + .12 * w, 0.0], "size": [w, w, height * (1.1 if b["top"] else 1)], "color": col,
                 "coverage": float(m.sum() / max(m.any(1).sum() * m.any(0).sum(), 1))}]
    fill = float(m.sum() / max(m.any(1).sum() * m.any(0).sum(), 1))
    if t in ("bush", "flowering_bush", "hedge") and fill < .7 and height >= 1.8:
        t, base = "sapling", {**base, "kind": "sapling", "template": "tree"}       # a few thin stems with leaves: a young tree, not a ball
        return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc, 0.0], "size": [width * .8, width * .8, height], "color": col, "coverage": fill}]
    if t == "bush" and _thin_sheet(v.img, m):        # long upright leaves (lavender without flower, agapanthus...)
        t, base = "thin_clump", {**base, "kind": "thin_clump", "template": "clump"}
    # elongated masses: several identical plants in a row, with depth
    depth_ = float(np.clip(np.percentile(q[:, 1], 92) - yc, .3 * min(width, height), 1.4 * width))
    side = float(np.clip(1.5 * height, .25, 1.6))
    nx, ny = max(1, round(width / side)), int(np.clip(round(depth_ / (side * .9)), 1, 4))
    w = width / nx * (1.25 if nx > 1 else 1.0)
    rng = np.random.default_rng(int(base["bbox"][0]))
    xs = np.linspace(p[0, 0] + w / 2, p[1, 0] - w / 2, nx) if nx > 1 else [(p[0, 0] + p[1, 0]) / 2]
    res = []
    for j in range(ny):
        for x in xs:
            y = yc + side * .45 + j * side * .85
            uu, vv = geo.project(np.array([[x, y, v.z(y) + height * .5]]), v.frame, v.f, v.W, v.H)[0, :2]
            uu, vv = int(np.clip(uu, 0, v.W - 1)), int(np.clip(vv, 0, v.H - 1))
            if nx * ny > 1 and not m[max(0, vv - 6):vv + 7, max(0, uu - 6):uu + 7].any():
                continue                               # here the photo shows no plant
            h = height
            if nx > 1 and m[:, uu].any():              # local height: top edge of the mask in that column
                h = float(np.clip(ray_plane([uu], [np.argmax(m[:, uu])], v.c, 1, y)[0, 2] - v.z(y), .45 * height, 1.15 * height))
            k = float(rng.uniform(.92, 1.08))
            res.append({**base, "pos": [float(x), float(y), 0.0], "size": [w * k, (max(w, .8 * side) if nx * ny > 1 else min(w, 1.3 * side)) * k, h],
                        "rot": float(rng.uniform(0, 6.28)) if t != "hedge" else 0.0, "color": col})
    return res


def _thin_sheet(img, m) -> bool:
    """Vertical leaves give more contrast across than along."""
    e = geo.erode(m, 3)
    if e.sum() < 900:
        return False
    g = img.astype(float).mean(2)
    return bool(np.abs(ndimage.sobel(g, 1))[e].mean() > .94 * np.abs(ndimage.sobel(g, 0))[e].mean())


def _rock(base, o, v, m, q, yc, p, width, height, col):
    """A rock measured by its silhouette."""
    if width < .15:
        return []
    return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc + .3 * width, 0.0],
             "size": [width * 1.04, float(np.clip(.75 * width, .2, 1.2)), float(np.clip(height, .12, 1.4))], "color": col}]


def _post(base, o, v, m, q, yc, p, width, height, col):
    """A sign: the width comes from its plate, not the post."""
    if not .8 < height < 5:
        return []
    y0, y1 = base["bbox"][1], base["bbox"][3]
    plate = m[y0:y0 + max(2, (y1 - y0) // 4)]
    width = float(np.percentile(plate.sum(1), 80) / v.f * yc)
    return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc, 0.0], "size": [float(np.clip(width, .2, .8)), .05, height], "color": col}]


def _extra(base, o, v, m, q, yc, p, width, height, col):
    """What the LLM saw and the vocabulary does not know."""
    if width < .1 or height < .1:
        return []
    return [{**base, "route": "trellis", "template": None, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc + .3 * width, 0.0],
             "size": [width, min(width, 2.0), height], "color": col}]


def _car(base, o, v, m, q, yc, p, width, height, col):
    """A car at the real size of its kind, with the paint color that is seen."""
    cen = np.median(q, 0)[:2]
    x0, y0, x1, y1 = base["bbox"]
    d = v.f * o["size_cm"][2] / 100 / max(y1 - y0, 1)
    if d > 1.8 * cen[1]:                               # seen between branches: the depth is the tree's, the size rules
        cen = ray_plane([(x0 + x1) / 2], [(y0 + y1) / 2], v.c, 1, float(d))[0, :2]
    r = cen - np.asarray(v.frame["t"])[:2]
    cen = cen + r / max(np.linalg.norm(r), 1e-6) * .9   # only the near face is seen
    return [{**base, "route": "trellis", "template": None, "pos": [float(cen[0]), float(cen[1]), 0.0],
             "size": [x / 100 for x in o["size_cm"]], "paint": car_color(v.img, m)}]


def car_color(img, m) -> str:
    """Body color, without wheels or glass."""
    me = geo.erode(m, 2)
    ys = np.where(me)[0]
    p = img[me].astype(float)[ys < np.percentile(ys, 78)] / 255
    red = (p[:, 0] > 1.25 * p[:, 1]) & (p[:, 0] > 1.25 * p[:, 2]) & (p[:, 0] > .3)
    if red.mean() > .28:
        return "red"
    l = p.max(1)
    c = np.median(p[l >= np.percentile(l, 50)], 0)
    if (c.max() - c.min()) / max(c.max(), .02) > .38:
        return ("green", "blue")[int(c.argmax() == 2)] if c.argmax() else "beige"
    v = c.mean()
    return "white" if v > .72 else "silver" if v > .50 else "gray" if v > .27 else "black"


def _models(objs):
    """Few models for many instances: by kind and by dominant color."""
    from scipy.cluster.vq import kmeans2
    groups: dict[str, list[dict]] = {}
    for o in objs:
        if o["category"] == "plant":
            groups.setdefault(o["kind"] + ("_low" if o["template"] == "tree" and o["size"][2] < 3 else ""), []).append(o)
        elif o["category"] == "rock":
            i = int(o["bbox"][0] * 7 + o["bbox"][1]) % 4
            o["asset"], o["params"] = f"rock_{'abcd'[i]}", {"seed": i + 1}
        elif o["category"] == "car":
            o["asset"] = f"car_{VOCABULARY[o['kind']][3]}"
        else:
            o["asset"] = slug(o["object_id"])
    for g, xs in groups.items():
        C = np.array([o["color"] for o in xs])
        if xs[0]["template"] == "conifer":           # each specimen in view, with its silhouette
            k = min(len(xs), 2)
            et = np.arange(len(xs)) % k
        else:
            k = 1 if len(xs) < 4 or C.std(0).max() < .035 else 3 if len(xs) > 14 and C.std(0).max() > .07 else 2
            et = kmeans2(C, k, minit="++", seed=0)[1] if k > 1 else np.zeros(len(xs), int)
        for o, i in zip(xs, et):
            o["asset"], o["params"] = slug(g) + (f"_{i + 1}" if k > 1 else ""), {"seed": int(i) + 1}


def _slabs(dets, v: View) -> list[dict]:
    """Each path slab, with its real outline on the terrain."""
    res = []
    for d in dets:
        if d["obj"]["category"] != "slab":
            continue
        m = geo.load_mask(d["mask"])
        c = _outline(m)
        if len(c) < 4:
            continue
        p = v.to_floor(c[:, 0], c[:, 1])[:, :2]
        a = abs(float(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))) / 2
        cen = p.mean(0)
        z = float(v.z(cen[1]))
        if not .02 < a < 4 or np.ptp(p, 0).max() > 3 or abs(float(np.nanpercentile(v.Q[..., 2][m], 85)) - z) > .17:
            continue
        res.append({"outline": (cen + (p - cen) * .97).tolist(), "z": z, "mask": d["mask"], "color": mt.mask_color(v.img, m)})
    return res


def _outline(m, n=14) -> np.ndarray:
    """Convex outline of the mask, with few vertices."""
    from scipy.spatial import ConvexHull
    ys, xs = np.where(m)
    P = np.column_stack([xs + .5, ys + .5])
    if len(P) < 20 or np.ptp(P, 0).min() < 2:
        return P[:0]
    h = P[ConvexHull(P).vertices]
    while len(h) > n:                                  # remove the vertex that adds the least area
        a, b = np.roll(h, 1, 0) - h, np.roll(h, -1, 0) - h
        h = np.delete(h, int(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).argmin()), 0)
    return h


# ------------------------------------------------------------------ terrain
def _axes(a, b, thin, center, grows=.045):
    """Cuts of a mesh that is fine near the center and coarser further away."""
    r, l = [center], [center]
    while r[-1] < b:
        r.append(r[-1] + thin + grows * max(0, r[-1] - center - 4))
    while l[-1] > a:
        l.append(l[-1] - thin - grows * max(0, center - l[-1] - 4))
    return np.array(l[:0:-1] + r)


def _terrain(dets, v: View, buildings, structure=None, reach=0.0) -> dict:
    """Ground mesh with one category (asphalt, lawn, soil, water...) per cell, read from the photo.

    `structure`: pixels of bridges and far backdrops, which are not ground. `reach`: the ground goes at least that far (a forest behind it)."""
    H, W = v.H, v.W
    cat_map = np.full((H, W), -1)
    for d in sorted((d for d in dets if d["obj"]["kind"] in FLOORS),
                    key=lambda d: d["score"] + (.3 if d["obj"]["kind"] in ("curb", "sidewalk", "trail") else 0)):
        cat_map[geo.load_mask(d["mask"])] = CATEGORIES.index(FLOORS[d["obj"]["kind"]])
    if structure is not None:
        cat_map[structure] = -1
    bases = np.full((H, W), -1)                        # under a plant there is soil; under a car, asphalt
    for d in dets:
        if d["obj"]["category"] in ("plant", "rock", "car") and d["obj"]["kind"] not in ("tree",):
            m = geo.load_mask(d["mask"])
            y0, y1 = d["bbox"][1], d["bbox"][3]
            m[:int(y1 - max(3, .25 * (y1 - y0)))] = False
            bases[m] = CATEGORIES.index("asphalt" if d["obj"]["category"] == "car" else "soil")
    level_z = np.where(v.ok, v.Q[..., 2] - v.z(np.nan_to_num(v.Q[..., 1])), 9)
    cat_map[(level_z > .5) | (level_z < -.8)] = -1              # what sticks out is not ground
    cat_map = np.where(cat_map < 0, bases, cat_map)
    if (cat_map >= 0).sum() < 200:
        cat_map[-H // 5:] = 0
    _, (iy, ix) = ndimage.distance_transform_edt(cat_map < 0, sampling=(1.0, .35), return_indices=True)   # what is covered looks like what it has on its sides
    full = cat_map[iy, ix]
    all_volumes = [y for b in buildings for y in b["volumes"]]
    far = max([y["flat"] + y["back"] for y in all_volumes if y["face"] == "front"] + [45.0, reach - 30])
    side = max([abs(y["flat"]) + 8 if y["face"] != "front" else max(abs(y["u0"]), abs(y["u1"])) for y in all_volumes] + [30.0])
    X, Y = _axes(-side - 25, side + 25, .05, 0.0), _axes(-6.0, far + 40, .04, 2.5, .03)
    G = np.stack(np.meshgrid((X[1:] + X[:-1]) / 2, (Y[1:] + Y[:-1]) / 2, indexing="ij"), -1)
    # the sides and what is under the camera copy the photo edge
    lim = .98 * (W / 2) / v.f
    yy = np.maximum(G[..., 1], 1.02 * v.to_floor([W / 2], [H - 1])[0][1])
    xx = np.clip(G[..., 0], -lim * yy, lim * yy)
    uvz = geo.project(np.stack([xx, yy, v.z(yy)], -1).reshape(-1, 3), v.frame, v.f, W, H)
    uu, vv = np.clip(uvz[:, 0].astype(int), 0, W - 1), np.clip(uvz[:, 1].astype(int), 0, H - 1)
    C = full[vv, uu].reshape(G.shape[:2])
    # what is behind something is not seen: it is completed in plan with what is known at the same distance
    lid = np.where(cat_map[vv, uu] >= 0, np.inf, np.nan_to_num(v.Q[vv, uu, 1], nan=np.inf)).reshape(C.shape)
    hidden = (yy > lid + 1.2) | ((bases[vv, uu].reshape(C.shape) >= 0) & (yy > np.nan_to_num(v.Q[vv, uu, 1], nan=np.inf).reshape(C.shape) + 2.5))
    if hidden.any() and not hidden.all():
        _, (ix_, iy_) = ndimage.distance_transform_edt(hidden, sampling=(.3, 1.0), return_indices=True)
        C = C[ix_, iy_]
    C = np.stack([ndimage.uniform_filter((C == i).astype(float), 5) for i in range(len(CATEGORIES))]).argmax(0)   # edges without teeth
    raise_ = (C == CATEGORIES.index("sidewalk")) * np.where(G[..., 1] < 8, .11, .03)
    colors = {}
    for i, n in enumerate(CATEGORIES):
        s = (cat_map == i) & (level_z < .3)
        if s.sum() > 150:
            colors[n] = _water_color(v.img, s) if n == "water" else mt.mask_color(v.img, s, (25, 75))
    return {"x": X.round(3).tolist(), "y": Y.round(3).tolist(), "category": C.astype(int).tolist(), "profile": v.profile.tolist(), "elevation": raise_.round(3).tolist(),
            "categories": CATEGORIES, "colors": colors, "limits": [float(X[0]), float(X[-1]), float(Y[0]), float(Y[-1])]}


# ------------------------------------------------------------------ bridges and far backdrops
BRIDGE_WIDTH, RAIL_HEIGHT = 3.6, 1.1          # a footbridge; the side view does not show its width


def _fit(t, y, deg=2):
    """Polynomial y(t) without the outliers (MoGe is noisy on thin, grazing structures)."""
    keep = np.ones(len(t), bool)
    for _ in range(3):
        c = np.polyfit(t[keep], y[keep], min(deg, max(0, keep.sum() - 2)))
        r = np.abs(np.polyval(c, t) - y)
        keep = r <= max(2.5 * np.median(r[keep]) * 1.48, .05)
    return c


def _fit_upper(t, z, deg=2):
    """Like _fit, for the girder bottom: piers and caps only ever hang below it, so the points under the curve are dropped."""
    keep = np.ones(len(t), bool)
    for _ in range(4):
        c = np.polyfit(t[keep], z[keep], min(deg, max(0, keep.sum() - 2)))
        r = z - np.polyval(c, t)
        new = r > -max(.25, .5 * np.median(np.abs(r[keep])))
        if new.sum() < max(6, .3 * len(t)) or (new == keep).all():
            break
        keep = new
    return c


def _bridge(d, v: View, n: int, known: dict | None = None) -> dict | None:
    """Bridge seen from the side: its near edge is measured column by column (railing top, girder bottom, piers below)."""
    m = geo.load_mask(d["mask"])
    x0, _, x1, _ = (int(a) for a in d["bbox"])
    step = max(1, (x1 - x0) // 160)
    cols = []
    band = np.zeros_like(m)
    for u in range(x0, min(x1 + 1, v.W), step):
        rows = np.flatnonzero(m[:, u])
        if len(rows) < 4:
            continue
        gaps = np.flatnonzero(np.diff(rows) > 2)
        top, bottom = int(rows[0]), int(rows[gaps[0]] if len(gaps) else rows[-1])
        if bottom - top < 3:
            continue
        q = v.Q[top:bottom + 1, u][v.ok[top:bottom + 1, u]]
        if len(q) < 3:
            continue
        yc = float(np.median(q[:, 1]))
        if not 1.0 < yc < 2000:
            continue
        p = ray_plane([u, u, u], [top, bottom, (top + bottom) / 2], v.c, 1, yc)
        band[top + (bottom - top) // 3:bottom + 1, u] = True
        low = float(ray_plane([u], [int(rows[-1])], v.c, 1, yc)[0, 2])
        cols.append((u, float(p[2, 0]), yc, float(p[0, 2]), float(p[1, 2]), low, int(rows[-1])))
    if len(cols) < 8:
        return None
    A = np.array(cols, float)
    xy = A[:, 1:3]
    mid = np.median(xy, 0)
    _, _, vt = np.linalg.svd(xy - mid)
    e, nrm = vt[0], np.array([-vt[0][1], vt[0][0]])
    t, s = (xy - mid) @ e, (xy - mid) @ nrm
    cs, ct, cb, cu = _fit(t, s), _fit(t, A[:, 3]), _fit(t, A[:, 4]), _fit_upper(t, A[:, 4])
    lo, hi = np.percentile(t, [1, 99])
    N = int(np.clip((hi - lo) / 1.5, 12, 80))
    T = np.linspace(lo, hi, N)
    P = mid + T[:, None] * e + np.polyval(cs, T)[:, None] * nrm
    deck = np.polyval(ct, T) - RAIL_HEIGHT
    upper = np.clip(np.polyval(cu, T), deck - 3.0, deck - .4)          # the girder without what hangs from it
    bottom = np.clip(np.polyval(cb, T), upper - 1.5, upper)               # deeper over the piers, but a pier is not girder
    tan = np.gradient(P, axis=0)
    inward = np.stack([-tan[:, 1], tan[:, 0]], 1) / np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
    cam = np.asarray(v.frame["t"])[:2]
    inward *= np.sign(((P - cam) * inward).sum(1, keepdims=True) + 1e-9)      # away from the camera
    if np.median(upper - v.z(P[:, 1])) < 1.2 or hi - lo < 6:
        return None                                   # low or short: a curb, a beam or a bench, not a bridge
    piers, pier_px = _piers(A, m, v, T, mid, e, upper, step)
    for p_ in piers:
        p_["cap_z1"] = round(min(p_["cap_z1"], float(bottom[p_["i"]])), 2)
        p_["cap_z0"] = round(min(p_["cap_z0"], p_["cap_z1"] - .4), 2)
    fascia = mt.mask_color(v.img, band & m & ~pier_px) if (band & m & ~pier_px).sum() > 100 else [.45, .2, .12]
    pier_color = mt.mask_color(v.img, pier_px) if pier_px.sum() > 60 else [.55, .55, .53]
    order = np.argsort(t)
    raw = np.clip(np.interp(T, t[order], ndimage.median_filter(A[order, 4], 3, mode="nearest")), upper - 1.5, upper)
    soffit = _steps(raw)
    if soffit is not None:
        bottom = soffit                                # a glulam girder deepened in steps over the piers
    ends = [{"xy": P[i].round(3).tolist(), "out": (-tan[i] / max(np.linalg.norm(tan[i]), 1e-6) * (1 if i == 0 else -1)).round(4).tolist(),
             "ground": round(float(v.z(P[i, 1])), 2)} for i in (0, len(P) - 1)]
    b = {"id": f"bridge{n}", "mask": d["mask"], "axis": np.column_stack([P, deck, bottom]).round(3).tolist(), "inward": inward.round(4).tolist(),
         "width": BRIDGE_WIDTH, "rail": RAIL_HEIGHT, "piers": piers, "fascia_color": fascia, "pier_color": pier_color,
         "stepped": soffit is not None, "ends": ends}
    return _known_bridge(b, known, v) if known else b


def _known_bridge(b: dict, k: dict, v: View) -> dict:
    """Rebuilds a measured bridge with published dimensions (bridge.json next to the photo).

    The photo still gives where it stands, its direction and the near end; the document gives the shape:
    span, arch rise, girder depth and steps, width, abutments. Every value missing from the file stays as measured."""
    A, IN = np.array(b["axis"]), np.array(b["inward"])
    P0 = A[:, :2]
    cam = np.asarray(v.frame["t"])[:2]
    near = 0 if np.linalg.norm(P0[0] - cam) <= np.linalg.norm(P0[-1] - cam) else len(P0) - 1    # MoGe is best close to the camera
    far = len(P0) - 1 - near
    sup = sorted(p["i"] for p in b["piers"])          # with a clear span, what holds it up at the banks are the abutments
    kept = None
    if sup and abs(sup[0 if near == 0 else -1] - near) < .2 * len(P0):
        near = sup[0 if near == 0 else -1]
        kept = next(p for p in b["piers"] if p["i"] == near)     # seen up close: its measured columns and cap stay
    if len(sup) >= 2:
        far = sup[-1] if near == sup[0] else sup[0]
    d = P0[far] - P0[near]
    measured = float(np.linalg.norm(d))
    d /= max(measured, 1e-6)
    if k.get("direction_xy"):                          # given (from a map): the same way along, from the near end
        g = np.asarray(k["direction_xy"], float)
        g /= np.linalg.norm(g)
        d = g if g @ d >= 0 else -g
    span = float(k.get("span_m", measured))
    start, z_end = P0[near].copy(), float(A[near, 2])
    if k.get("direction_xy") and far != near:
        # the photo is right about where each end is seen (its rays), the map about direction and length: slide both ends
        # along their rays (depth is what one photo gets wrong) until they are `span` apart in that direction
        r1, r2 = P0[near] - cam, P0[far] - cam
        try:
            t1, t2 = np.linalg.solve(np.column_stack([-r1, r2]), span * d)
        except np.linalg.LinAlgError:
            t1 = t2 = -1
        if .4 < t1 < 2.5 and .4 < t2 < 2.5:
            zc = float(v.frame["t"][2])
            start, z_end = cam + t1 * r1, zc + t1 * (z_end - zc)
            if kept is not None:
                sh = start - P0[near]
                kept = {**kept, "columns": [{**c_, "xy": (np.asarray(c_["xy"]) + sh).round(3).tolist()} for c_ in kept["columns"]]}
            b["depth_fix"] = [round(float(t1), 3), round(float(t2), 3)]
    N = int(np.clip(span / 1.5, 16, 90))
    s = np.linspace(0, 1, N)
    a = start + (s * span)[:, None] * d if k.get("plan", "straight") == "straight" else start + (P0[far] - P0[near]) * (s * span / measured)[:, None]
    rise = span * float(k.get("rise_to_span", 0)) if k.get("rise_to_span") else float(np.ptp(A[:, 2]))
    deck = z_end + 4 * rise * s * (1 - s)                               # a shallow parabolic arch
    depth_mid = span / float(k["span_to_depth"]) if k.get("span_to_depth") else float(np.median(A[:, 2] - A[:, 3]))
    depth_end = depth_mid * float(k.get("end_depth_factor", 2.2))
    steps = int(k.get("girder_steps", 0))
    u = 1 - np.abs(2 * s - 1)                                           # 0 at the ends, 1 at mid-span
    taper = depth_end + (depth_mid - depth_end) * np.clip(u / .6, 0, 1)   # deepest at the abutments
    if steps:
        q = np.ceil(np.clip(u / .6, 0, 1) * steps) / steps            # constant depth between steps
        taper = depth_end + (depth_mid - depth_end) * q
    deck_t = float(k.get("deck_thickness_m", .25))
    bottom = deck - deck_t - taper
    # beyond the near abutment the photo still shows deck (the approach, off the measured span): it goes on, as deep as the end
    back = float(np.linalg.norm(P0[0 if near < len(P0) / 2 else -1] - P0[near]))
    back = float(k.get("approach_m", back))
    nb = int(round(back / 1.5)) if back > 1.0 else 0
    ia, ib = nb, nb + N - 1                                             # the abutments' samples
    if nb:
        t_ = np.linspace(back, 0, nb + 1)[:-1]
        a = np.vstack([start - t_[:, None] * d, a])
        deck = np.concatenate([z_end - .02 * t_, deck])
        bottom = np.concatenate([z_end - .02 * t_ - deck_t - depth_end, bottom])
        s = np.concatenate([-t_ / span, s])
    if near > len(P0) / 2:                                              # keep the photo's order along the bridge
        a, s, deck, bottom = a[::-1], s[::-1], deck[::-1], bottom[::-1]
        ia, ib = len(a) - 1 - ib, len(a) - 1 - ia
    tan = np.gradient(a, axis=0)
    inward = np.stack([-tan[:, 1], tan[:, 0]], 1) / np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
    inward *= np.sign(((a - cam) * inward).sum(1, keepdims=True) + 1e-9)
    w = float(k.get("width_m", b["width"]))
    abut, haunches = [], []
    piers = []
    for i, other in ((ia, ib), (ib, ia)):
        if kept is not None and i == (ib if near > len(P0) / 2 else ia):
            p_ = {**kept, "i": int(i)}
            p_["cap_z1"] = round(min(p_["cap_z1"], float(bottom[i])), 2)
            p_["cap_z0"] = round(min(p_["cap_z0"], p_["cap_z1"] - .4), 2)
            piers.append(p_)
            continue
        out = (a[i] - a[other]) / max(np.linalg.norm(a[i] - a[other]), 1e-6)
        g = float(v.z(a[i, 1]))
        top = float(bottom[i])
        cap = k.get("abutment", {})
        L, H = float(cap.get("length_m", 4.0)), float(cap.get("height_m", 1.6))
        centre = a[i] + inward[i] * w / 2 + out * L * .1
        z1 = min(top - float(k.get("haunch_height_m", 1.2)), g + H)
        abut.append({"xy": centre.round(3).tolist(), "along": inward[i].round(4).tolist(), "half": [w / 2 + .6, L / 2], "z0": round(g - 1.0, 2), "z1": round(z1, 2),
                     "piles": [{"xy": (centre + inward[i] * o).round(3).tolist(), "r": float(cap.get("pile_radius_m", .45)), "z0": round(g - 2.0, 2)}
                               for o in (-w / 4, w / 4)] if z1 - g > 2.5 else []})
        hl = float(k.get("haunch_length_m", 6.0))
        arc = np.linalg.norm(a - a[i], axis=1)
        inner = [j for j in range(len(a)) if (j - i) * (other - i) > 0 and arc[j] <= hl] or [i]
        j = max(inner, key=lambda j: arc[j])
        haunches.append({"i0": min(i, j), "i1": max(i, j), "end": i, "z0": round(z1, 2)})
    N = len(a)
    b.update(axis=np.column_stack([a, deck, bottom]).round(3).tolist(), inward=inward.round(4).tolist(), width=w, piers=piers, abutments=abut,
             haunches=haunches, girders=float(k.get("girder_width_m", .7)), bracing=bool(k.get("bracing", True)),
             rail_lean_deg=float(k.get("rail_lean_deg", 0)), rail_top=k.get("rail_top", "steel"), stepped=bool(steps),
             known={"source": k.get("source", "bridge.json"), "span_m": span, "measured_span_m": round(measured, 1), "rise_m": round(rise, 2)},
             ends=[{"xy": a[i].round(3).tolist(), "ground": round(float(v.z(a[i, 1])), 2)} for i in (0, N - 1)], supports=[ia, ib])
    if k.get("haunch_color"):
        b["haunch_color"] = k["haunch_color"]
    return b


def _steps(z, tol=.18, min_len=2):
    """Piecewise-constant fit of the girder underside: the stepped haunches of a timber girder.
    None when the underside is smooth (one or two levels) or noisy (too many)."""
    segs, cur = [], [0]
    for i in range(1, len(z)):
        if abs(z[i] - np.median(z[cur])) <= tol:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)
    merged = []
    for s in segs:                                     # a one-sample blip is noise: it joins the previous level
        if merged and len(s) < min_len:
            merged[-1] += s
        else:
            merged.append(s)
    out = np.concatenate([np.full(len(s), np.median(z[s])) for s in merged])
    levels = len(merged)
    if levels < 3 or levels > len(z) / 3 or np.ptp(out) < .3:
        return None
    return out


def _ridge(m, v: View, depth: float, n: int = 48) -> list[list[float]]:
    """Top edge of a far mask, as (x, z) at its distance: the crest of a mountain or of a forest."""
    cols = np.flatnonzero(m.any(0))
    us = np.linspace(cols.min(), cols.max(), min(n, len(cols))).astype(int)
    top = np.array([np.argmax(m[:, u]) for u in us])
    p = ray_plane(us.astype(float), top.astype(float), v.c, 1, depth)
    z = ndimage.uniform_filter1d(ndimage.median_filter(np.maximum(p[:, 2], 1.0), 9, mode="nearest"), 3, mode="nearest")  # narrow peaks (a tree top caught in the mask) go: a mountain crest is wide
    z[[0, -1]] = np.minimum(z[[0, -1]], .3 * z.max())     # the ends come down instead of stopping as a cliff
    return np.column_stack([p[:, 0], z]).round(2).tolist()


def _water_color(img, m) -> list[float]:
    """Water mirrors the sky: its own color is in the most saturated pixels (glacial turquoise, green, brown)."""
    p = img[geo.erode(m, 2)].astype(float) / 255
    if len(p) < 50:
        return mt.mask_color(img, m)
    s = p.max(1) - p.min(1)
    return np.median(p[s >= np.percentile(s, 85)], 0).tolist()


def _piers(A, m, v: View, T, mid, e, bottom, step) -> tuple[list[dict], np.ndarray]:
    """What hangs below the girder: runs of columns whose lowest pixel is well under the girder bottom.
    In each run, the parts that reach lowest are the columns; the rest is the cap that joins them."""
    t = (A[:, 1:3] - mid) @ e
    under = A[:, 5] < np.interp(t, T, bottom) - .6
    px = np.zeros_like(m)
    piers, run = [], []
    for k in list(np.flatnonzero(under)) + [None]:
        if k is not None and (not run or A[k, 0] - A[run[-1], 0] <= 3 * step):
            run.append(k)
            continue
        if len(run) >= 2:
            r = A[run]
            g = float(np.interp(np.median(t[run]), T, bottom))
            deep = r[:, 5] < r[:, 5].min() + .4 * (g - r[:, 5].min())
            cols_ = []
            for grp in np.split(np.arange(len(r)), np.flatnonzero(np.diff(deep.astype(int)) != 0) + 1):
                if not deep[grp[0]]:
                    continue
                u0, u1, v1 = int(r[grp, 0].min()), int(r[grp, 0].max()) + step, int(r[grp, 6].max())
                v0 = int(v1 - .5 * (v1 - r[grp, 6].min()) - 10)
                sub = np.zeros_like(m)
                sub[max(v0, 0):v1, u0:u1] = m[max(v0, 0):v1, u0:u1]
                q = v.Q[sub & v.ok]
                y = float(np.median(q[:, 1])) if len(q) > 20 else float(np.median(r[grp, 2]))
                a, b = ray_plane([u0, u1], [(v0 + v1) / 2] * 2, v.c, 1, y)
                z0 = float(min(ray_plane([(u0 + u1) / 2], [v1], v.c, 1, y)[0, 2], v.z(y))) - .5
                cols_.append({"xy": ((a[:2] + b[:2]) / 2).round(3).tolist(), "r": round(float(max(np.linalg.norm(b - a) / 2, .15)), 3), "z0": round(z0, 2)})
                px[max(v0, 0):v1, u0:u1] |= m[max(v0, 0):v1, u0:u1]
            if cols_:
                i = int(np.abs(T - np.median(t[run])).argmin())
                cap_z = float(np.median(r[~deep, 5])) if (~deep).sum() >= 2 else g - 1.0
                piers.append({"i": i, "columns": cols_, "cap_z0": round(min(cap_z, g - .4), 2), "cap_z1": round(g, 2)})
        run = [k] if k is not None else []
    return piers, px


def _backdrop(d, v: View, n: int, depth: float | None = None, relief: bool = False) -> dict | None:
    """Mountain or forest far away: a vertical card at its distance with the photo on it (it only has to look right from the camera).
    relief=True: instead of the photo, a simple 3D ridge with the top edge of the mask, for a material."""
    m = geo.load_mask(d["mask"])
    q = v.Q[geo.erode(m, 2) & v.ok]
    if depth is None:
        depth = float(np.clip(np.median(q[:, 1]) if len(q) > 50 else 800.0, 60, 1500))
    x0, y0, x1, y1 = d["bbox"]
    p = ray_plane([x0 - 2, x1 + 2, x1 + 2, x0 - 2], [y0 - 2, y0 - 2, y1 + 2, y1 + 2], v.c, 1, depth)    # top-left, top-right, bottom-right, bottom-left
    if not np.isfinite(p).all():
        return None
    b = {"id": f"far{n}", "kind": d["obj"]["kind"], "mask": d["mask"], "corners": p.round(2).tolist(), "depth": round(depth, 1)}
    if relief:
        if (x1 - x0) < .12 * v.W:
            return None                                   # a scrap of mountain: as a ridge it would be a spike
        if b["kind"] == "mountain":                       # same outline from the camera, but far enough not to be a wall
            depth = max(depth, 400.0)
            b["depth"] = depth
        b["ridge"], b["color"] = _ridge(m, v, depth), mt.mask_color(v.img, m)
    return b


# ------------------------------------------------------------------ materials
def object_materials(o: dict, img, bib, target) -> tuple[dict, dict]:
    """Material slots of plants, rocks and posts from the photo color."""
    p = img[geo.erode(geo.load_mask(o["mask"]), 1)].astype(float) / 255
    par = dict(o.get("params") or {})
    if o["category"] == "rock":
        return {"body": bib.family("rock", o["color"], target)}, par
    if o["category"] == "post":
        return {"metal": {"color": [.5, .5, .5], "metal": .8, "rough": .5}, "body": {"color": o["color"], "rough": .6}}, par
    if o["template"] in ("tree", "conifer"):        # sky leaks between the leaves: blue or almost white
        s = (p[:, 2] < .88 * p.max(1)) | (p.mean(1) < .35)
        p = p[s] if s.sum() > 60 else p
        if o["template"] == "tree":                  # each pixel mixes leaf and sky: the most colorful ones are the cleanest
            sat = (p.max(1) - p.min(1)) / np.maximum(p.max(1), .05)
            p = p[sat >= np.percentile(sat, 60)] * .8
    lum = p.mean(1)
    flower = np.zeros(len(p), bool)
    if o["kind"] in ("flowering_bush", "bush", "hedge", "lavender"):     # reds, pinks and purples that are not leaf
        r, g, b = p.T
        flower = (np.maximum(r, b) > 1.18 * g) & (p.max(1) - p.min(1) > (.12 if o["kind"] != "lavender" else .04)) & (lum > np.percentile(lum, 30))
    leaves = p[~flower] if (~flower).sum() > 40 else p
    lh = leaves.mean(1)
    tones = [leaves[(lh >= a) & (lh <= b)].mean(0) for a, b in (np.percentile(lh, q) for q in ((20, 45), (45, 75), (75, 97)))]
    # the photo already has the shadow between leaves: it is raised a bit so the scene light does not add it twice
    lighten = lambda c, k: mt.a_srgb(mt.to_linear(c) * k).tolist()
    mats = {f"leaf{i}": {"color": lighten(t, 1.5), "rough": .62} for i, t in enumerate(tones)}
    mats["interior"] = {"color": (tones[0] * .45).tolist(), "rough": .95}
    mats["bark"] = {"color": [.30, .26, .22], "rough": .9}
    if flower.mean() > .06:
        f = p[flower]
        s = f.max(1) - f.min(1)
        mats["flower"] = {"color": lighten(f[s >= np.percentile(s, 40)].mean(0), 1.4), "rough": .6}
        par["flower"] = float(np.clip(flower.mean() * 1.3, .1, .95))
    if o["kind"] == "thin_clump":
        par.update(spikes=True, flower=0, leaves=5000)
    if o["kind"] == "lavender":
        par["spikes"] = True
        par.setdefault("flower", .3)
        mats.setdefault("flower", {"color": [.44, .38, .50], "rough": .7})
    if o["kind"] == "hedge":
        par["square"] = 4.0
    if o["template"] == "bush":
        par["leaf"] = float(np.clip(.06 * o["size"][2] ** .5, .03, .09))
    if o["template"] == "tree":
        par["density"] = float(np.clip(1.6 * o.get("coverage", .5) - .45, .1, 1))
    if o["kind"] == "sapling":                       # thin stems from the ground and few leaves
        par["trunk"], par["density"] = .1, min(par["density"], .2)
    return mats, par


def scale_instances(e: dict, models: dict[str, list[float]]) -> None:
    """Repeated plants and rocks: the model was made to the size of one; the others are stretched to theirs."""
    for o in e["objects"]:
        b = models.get(o["asset"])
        if b and o["route"] == "template":
            o["scale3"] = [float(np.clip(x / max(y, 1e-3), .2, 5)) for x, y in zip(o["size"], b)]


def mapped_bridge(b: dict, k: dict, ends, ground) -> dict:
    """The bridge as the map and the document give it, for a game level: straight between its two ends on the map,
    level across, a symmetric arch, the span centred between the banks, abutments on the real ground (`ground(x, y)`)
    and approaches down to the bank where the map's deck is longer than the span. The photo keeps only the style."""
    E0, E1 = np.asarray(ends[0], float), np.asarray(ends[1], float)
    L = float(np.linalg.norm(E1 - E0))
    d = (E1 - E0) / L
    span = min(float(k.get("span_m", L)), L)
    m = (E0 + E1) / 2
    A0, A1 = m - d * span / 2, m + d * span / 2
    w = float(k.get("width_m", b["width"]))
    n_ = np.array([-d[1], d[0]])

    def bank(p, out):
        """Ground just inland of an abutment."""
        q = np.array([p + out * x for x in (2.0, 4.0, 6.0, 8.0)])
        return float(np.median(ground(q[:, 0], q[:, 1])))
    b0, b1 = bank(A0, -d), bank(A1, d)
    rise = span * float(k.get("rise_to_span", .05))
    depth_mid = span / float(k.get("span_to_depth", 65))
    depth_end = depth_mid * float(k.get("end_depth_factor", 2.2))
    deck_t = float(k.get("deck_thickness_m", .25))
    deck_end = max(b0, b1) + depth_end + deck_t + float(k.get("bearing_m", .5))     # both ends level: the arch is symmetric
    N = int(np.clip(span / 1.5, 16, 90))
    s = np.linspace(0, 1, N)
    a = A0 + (s * span)[:, None] * d
    deck = deck_end + 4 * rise * s * (1 - s)
    u = 1 - np.abs(2 * s - 1)
    steps = int(k.get("girder_steps", 0))
    q = np.ceil(np.clip(u / .6, 0, 1) * steps) / steps if steps else np.clip(u / .6, 0, 1)
    bottom = deck - deck_t - (depth_end + (depth_mid - depth_end) * q)
    ia, ib = 0, N - 1
    pre, post = [], []                                 # approaches: from the abutment down to the bank, shallow girder
    for E, A, sgn, bk in ((E0, A0, -1, b0), (E1, A1, 1, b1)):
        La = float(np.linalg.norm(E - A))
        if La < 1.5:
            continue
        nb = max(2, int(La / 1.5))
        for j in range(1, nb + 1):
            f = j / nb
            p = A + sgn * d * La * f
            dk = deck_end - float(k.get("approach_slope", .05)) * La * f      # walkable: the ground comes up to meet it (embankment)
            (pre if sgn < 0 else post).append((p, dk, dk - deck_t - .7))
    pre = pre[::-1]
    if pre:
        a = np.vstack([[p for p, _, _ in pre], a])
        deck = np.concatenate([[x for _, x, _ in pre], deck])
        bottom = np.concatenate([[x for _, _, x in pre], bottom])
        ia, ib = len(pre), len(pre) + N - 1
    if post:
        a = np.vstack([a, [p for p, _, _ in post]])
        deck = np.concatenate([deck, [x for _, x, _ in post]])
        bottom = np.concatenate([bottom, [x for _, _, x in post]])
    a = a - n_ * w / 2                                  # the axis is the near edge: the map's line is the middle
    inward = np.tile(n_, (len(a), 1))
    cap = k.get("abutment", {})
    Lc, H = float(cap.get("length_m", 4.0)), float(cap.get("height_m", 1.6))
    abut, haunches = [], []
    for i, other, bk in ((ia, ib, b0), (ib, ia, b1)):
        out = (a[i] - a[other]) / np.linalg.norm(a[i] - a[other])
        centre = a[i] + n_ * w / 2 + out * Lc * .1
        g = float(ground(centre[0], centre[1]))
        z1 = max(min(float(bottom[i]) - float(k.get("haunch_height_m", 1.2)), g + H), g + .3)
        abut.append({"xy": centre.round(3).tolist(), "along": n_.round(4).tolist(), "half": [w / 2 + .6, Lc / 2], "z0": round(g - 1.5, 2),
                     "z1": round(z1, 2), "piles": [{"xy": (centre + n_ * o).round(3).tolist(), "r": float(cap.get("pile_radius_m", .45)),
                                                     "z0": round(g - 3.0, 2)} for o in (-w / 4, w / 4)] if z1 - g > 2.5 else []})
        hl = float(k.get("haunch_length_m", 6.0))
        arc = np.linalg.norm(a - a[i], axis=1)
        inner = [j for j in range(len(a)) if (j - i) * (other - i) > 0 and arc[j] <= hl] or [i]
        haunches.append({"i0": min(i, max(inner, key=lambda j: arc[j])), "i1": max(i, max(inner, key=lambda j: arc[j])), "end": i, "z0": round(z1, 2)})
    b = {**b}
    b.update(axis=np.column_stack([a, deck, bottom]).round(3).tolist(), inward=inward.round(4).tolist(), width=w, piers=[], abutments=abut,
             haunches=haunches, girders=float(k.get("girder_width_m", .7)), bracing=bool(k.get("bracing", True)),
             rail_lean_deg=float(k.get("rail_lean_deg", 0)), rail_top=k.get("rail_top", "steel"), stepped=bool(steps), supports=[ia, ib],
             known={"source": "map (OpenStreetMap) + bridge.json", "span_m": span, "deck_length_m": round(L, 1), "rise_m": round(rise, 2),
                    "banks_m": [round(b0, 2), round(b1, 2)]},
             ends=[{"xy": a[i].round(3).tolist(), "ground": round(float(ground(a[i, 0], a[i, 1])), 2)} for i in (0, len(a) - 1)])
    b.pop("depth_fix", None)
    if k.get("haunch_color"):
        b["haunch_color"] = k["haunch_color"]
    return b
