"""Stage 3: from masks + point map to a real-scale scene: room, windows and the box of each object.

Convention: each object is built with the base centered at the origin, width along X and the front toward -Y.
"pos" is the base of the object in meters, "rot" in radians around Z, "size" [width, depth, height].
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import geometry as geo
from common import slug

WALL_ROT = {"back": 0.0, "left": np.pi / 2, "right": -np.pi / 2}


def _axis(k: str) -> int:
    """Axis that runs along the wall."""
    return 0 if k == "back" else 1


CATALOG_SUB = {"figurine": ["rooster", "owl", "bird", "cat", "dog", "rabbit", "elephant", "horse", "angel", "buddha", "human bust"],
                "vase": ["clear glass vase", "ceramic vase"]}
ARQ = ("wall", "floor", "ceiling", "window")
CLEAR, DOUBTFUL = .82, .74      # without LLM: from CLEAR up the kind is accepted; in between, only if it does not overlap another object


def filter_dets(dets: list[dict], objects: list[dict], vocabulary: bool, threshold: float) -> list[dict]:
    """A kind exists if its best detection is clear; from there, more doubtful instances are accepted.
    Without LLM a whole vocabulary is tried, so more is required to accept a kind."""
    route = {o["query"]: o for o in objects}
    best: dict[str, float] = {}
    for d in dets:
        best[d["label"]] = max(best.get(d["label"], 0), d["score"])
    res = []
    for d in dets:
        o = route.get(d["label"])
        if not o:
            continue
        special = o["route"] == "surface" or o["template"] == "cabinet"
        exists = DOUBTFUL if vocabulary and not special and o["route"] != "window" else threshold
        minimum = threshold if special or o["max"] == 1 else (.45 if vocabulary else .35)
        if best[d["label"]] >= exists and d["score"] >= min(minimum, best[d["label"]]):
            res.append(d)
    return res


def dedupe(dets: list[dict], objects: list[dict], vocabulary: bool = False) -> list[dict]:
    """Removes duplicates: masks contained in another of the same kind and the same region seen as two kinds.

    With the vocabulary, several names compete for the same thing (chair and armchair): a kind stays only if it keeps
    some clear instance after sharing out; otherwise it is dropped and its pixels are free again for the others."""
    if not vocabulary:
        return _assign(dets, objects)
    men = {o["query"]: o.get("mention", 0) for o in objects}
    # what the user names wins ties; if there is only text, what it does not name must be seen very clearly
    dets = [{**d, "score": d["score"] + (.12 if men.get(d["label"], 0) > 0 else 0)} for d in dets
            if men.get(d["label"], 0) >= 0 or d["score"] >= .92 or d["label"] in ARQ]
    while True:
        res = _assign(dets, objects, strict=True)
        best: dict[str, float] = {}
        for d in res:
            best[d["label"]] = max(best.get(d["label"], 0), d["score"])
        weak_ = {d["label"] for d in res if not _special(d["obj"]) and best[d["label"]] < DOUBTFUL}
        if not weak_:
            return res
        dets = [d for d in dets if d["label"] not in weak_]


def _special(o: dict) -> bool:
    """Architecture and cabinets: handled by surface, they do not compete for pixels with the furniture."""
    return o["route"] in ("surface", "window") or o["template"] == "cabinet"


def _assign(dets: list[dict], objects: list[dict], strict: bool = False) -> list[dict]:
    """Each region of the photo, for a single object: the detection with the best score wins."""
    by_query: dict[str, dict] = {}
    for o in objects:
        by_query.setdefault(o["query"], o)
    dets = [{**d, "obj": by_query[d["label"]]} for d in dets if d["label"] in by_query]
    apart = lambda o: o["route"] == "surface" or o["template"] == "cabinet"
    res, masks_ = [d for d in dets if apart(d["obj"])], {}
    free_: list[dict] = []
    best: dict[str, float] = {}
    for d in dets:
        best[d["label"]] = max(best.get(d["label"], 0), d["score"])
    for d in sorted((d for d in dets if not apart(d["obj"])), key=lambda d: -d["score"]):
        m = masks_.setdefault(d["mask"], geo.load_mask(d["mask"]))
        repeated = False
        for e in free_:
            me = masks_[e["mask"]]
            overlap_px, smaller, union = (m & me).sum(), min(m.sum(), me.sum()), (m | me).sum()
            if overlap_px > 0.6 * smaller if e["obj"] is d["obj"] else overlap_px > 0.65 * union:
                repeated = True
                break
        if strict and not repeated and not _special(d["obj"]) and best[d["label"]] < CLEAR and free_:
            others = np.any([masks_[e["mask"]] for e in free_ if e["obj"] is not d["obj"]] or [np.zeros_like(m)], axis=0)
            repeated = (m & others).sum() > .35 * m.sum()
        if not repeated and sum(e["obj"] is d["obj"] for e in free_) < d["obj"]["max"]:
            free_.append(d)
    # the bookshelf already carries its books; its mask is only the furniture, with a gap where they are
    shelves = [ndimage.binary_fill_holes(masks_[e["mask"]]) for e in free_ if e["obj"].get("template") == "bookshelf"]
    free_ = [d for d in free_ if not re.search(r"\b(books?|libros?)\b", d["label"], re.I) or d["obj"].get("template") == "bookshelf"
              or not any((masks_[d["mask"]] & x).sum() > .7 * masks_[d["mask"]].sum() for x in shelves)]
    if strict:                                       # a bookshelf or a nightstand also look like a cabinet
        def overlaps(d):
            m = geo.load_mask(d["mask"])
            return any(e["score"] >= max(CLEAR, d["score"]) and (m & masks_[e["mask"]]).sum() > .65 * (m | masks_[e["mask"]]).sum()
                       for e in free_)
        res = [d for d in res if d["obj"].get("template") != "cabinet" or not overlaps(d)]
        inside = [masks_[e["mask"]] for e in free_ if e["obj"].get("template") == "bookshelf"]
        free_ = [d for d in free_ if d["obj"].get("kind") != "picture"          # book covers, not pictures
                  or not any((masks_[d["mask"]] & x).sum() > .7 * masks_[d["mask"]].sum() for x in inside)]
    return res + free_


def _edge(b, W, H, m=3):
    """Which sides of the frame a box touches: the object may be cut off there."""
    return {"left": b[0] <= m, "right": b[2] >= W - m, "top": b[1] <= m, "bottom": b[3] >= H - m}


def _wall_of(m, c) -> str | None:
    """Wall it has its back to: dominant horizontal normal of what is visible, penalizing distance."""
    walls = c["walls"]
    sel = geo.erode(m, 2)
    n, p = c["N"][sel], c["Q"][sel]
    n, p = n[np.isfinite(n).all(1)], p[np.isfinite(p).all(1)]
    if not len(p) or not len(n):
        return None
    votes = {"left": (n[:, 0] > .7).mean(), "right": (n[:, 0] < -.7).mean(), "back": (n[:, 1] < -.7).mean()}
    cen = np.median(p, 0)
    dist = {k: abs(cen[1] - v) if k == "back" else abs(cen[0] - v) for k, v in walls.items()}
    cand = [k for k in walls if dist[k] < 1.3]
    return max(cand, key=lambda k: votes[k] - 0.35 * dist[k]) if cand else None


def ray_plane(u, v, c, axis: int, value: float) -> np.ndarray:
    """Intersection of the pixel rays with the room plane axis=value."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    d = np.stack([(u - c["W"] / 2) / c["f"], (v - c["H"] / 2) / c["f"], np.ones_like(u)], -1) @ np.asarray(c["frame"]["R"]).T
    t = np.asarray(c["frame"]["t"])
    with np.errstate(all="ignore"):
        k = (value - t[axis]) / d[..., axis]
    return t + d * k[..., None]


def min_rect(p2: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Minimum-area rectangle (robust percentiles): center, width, depth, rotation in (-45, 45]."""
    best = None
    for g in np.radians(np.arange(0, 90, 1.5)):
        R = np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]])
        lo, hi = np.percentile(p2 @ R.T, [1, 99], axis=0)
        a = float(np.prod(hi - lo))
        if best is None or a < best[0]:
            best = (a, R.T @ ((lo + hi) / 2), hi[0] - lo[0], hi[1] - lo[1], g)
    _, cen, w, d, g = best
    if g > np.pi / 4:
        g, w, d = g - np.pi / 2, d, w
    return cen, float(w), float(d), float(g)


def on_wall(k, a, b, z0, z1, back, pw, sep=0.0) -> dict:
    """Box of something resting on wall `k`, spanning from `a` to `b` along it, from z0 to z1 and `depth` into the room."""
    cen, s = (a + b) / 2, back / 2 + sep
    x, y = {"back": (cen, pw - s), "left": (pw + s, cen), "right": (pw - s, cen)}[k]
    return {"wall": k, "pos": [float(x), float(y), float(z0)], "rot": WALL_ROT[k],
            "size": [float(b - a), float(back), float(z1 - z0)]}


def _against_wall(d, m, c) -> dict | None:
    """Furniture against a wall: width and front measured; the depth reaches the wall."""
    k, box = _wall_of(m, c), geo.object_box(c["Q"], m)
    if not k or not box:
        return _free_box(d, m, c)
    o, lo, hi = d["obj"], np.array(box["min"]), np.array(box["max"])
    j, pw, tip = _axis(k), c["walls"][k], np.array(o["size_cm"]) / 100
    nf = {"back": -c["N"][..., 1], "left": c["N"][..., 0], "right": -c["N"][..., 0]}[k]
    sel = geo.erode(m, 3) & (nf > 0.8)
    if sel.sum() < 30:
        sel = m
    q = c["Q"][sel]
    q = q[np.isfinite(q).all(1)]
    front = float(np.median(q[:, 1 - j]))
    back = float(np.clip(abs(front - pw), 0.5 * tip[1], 1.6 * tip[1]))
    a, b = np.percentile(q[:, j], [1, 99]) if len(q) > 200 else (lo[j], hi[j])
    edge = _edge(d["bbox"], c["W"], c["H"])
    if b - a < tip[0] * 0.8:                       # cut off by the frame: complete outward
        if edge["right"]:
            a, b = (a, a + tip[0]) if k != "right" else (b - tip[0], b)
        elif edge["left"]:
            a, b = (b - tip[0], b) if k != "right" else (a, a + tip[0])
    z0, z1 = (0.0 if o["support"] == "floor" else float(lo[2])), float(hi[2])
    if edge["top"]:
        z1 = max(z1, z0 + tip[2])
    return on_wall(k, a, b, z0, z1, back, pw)


def _with_pot(dets: list[dict]) -> list[dict]:
    """A plant and its pot detected separately are a single object: otherwise the plant ends up on top of another pot."""
    res = list(dets)
    plants = [d for d in dets if d["obj"]["kind"] == "plant"]
    for b in plants:
        if not re.search(r"\b(pot|planter|maceta|tiesto)\b", f"{b['obj']['query']} {b['obj'].get('name', '')}", re.I):
            continue
        bx0, by0, bx1, by1 = b["bbox"]
        for a in plants:
            ax0, ay0, ax1, ay1 = a["bbox"]
            if (a["obj"] is b["obj"] or a not in res or by1 - by0 > .6 * (ay1 - ay0)
                    or not ax0 < (bx0 + bx1) / 2 < ax1 or by0 < (ay0 + ay1) / 2):
                continue
            ma, mb = geo.load_mask(a["mask"]), geo.load_mask(b["mask"])
            if not (ndimage.binary_dilation(ma, iterations=6) & mb).any():
                continue
            route, m = Path(a["mask"]).with_name(Path(a["mask"]).stem + "_pot.png"), ma | mb
            Image.fromarray((m * 255).astype(np.uint8)).save(route)
            res[res.index(a)] = {**a, "mask": str(route), "area": int(m.sum()),
                                 "bbox": [min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)]}
            res.remove(b)
            break
    return res


def _base_height(m, c) -> float:
    """Height of the lowest visible part. In a plant the crown has almost all the points and hides the pot."""
    ys = np.where(m.any(1))[0]
    z = c["Q"][..., 2][m & (np.arange(m.shape[0])[:, None] >= ys.max() - .06 * (ys.max() - ys.min() + 1))]
    z = z[np.isfinite(z)]
    return float(np.median(z)) if len(z) else 0.0


def _free_box(d, m, c) -> dict | None:
    """Box of an object that is not against a wall. The photo only shows the near face: the rest comes from the catalog."""
    box = geo.object_box(c["Q"], m)
    if not box:
        return None
    o, lo, hi = d["obj"], np.array(box["min"]), np.array(box["max"])
    tip = np.array(o["size_cm"]) / 100
    z0 = 0.0 if o["support"] == "floor" else float(lo[2])
    height = float(np.clip(hi[2] - z0, 0.5 * tip[2], 1.8 * tip[2]))
    if o["template"] == "table":                   # measure the tabletop by its most voted horizontal points
        s = geo.erode(m, 2)
        p, n = c["Q"][s], c["N"][s]
        p = p[np.isfinite(p).all(1) & (n[:, 2] > 0.9)]
        if len(p) > 200:
            h, b = np.histogram(p[:, 2], 80)
            p = p[np.abs(p[:, 2] - b[np.argmax(h)]) < 0.05]
            cen, w, f, g = min_rect(p[:, :2])
            r = {"pos": [float(cen[0]), float(cen[1]), 0.0], "rot": g, "size": [w, f, float(np.median(p[:, 2]))]}
            if re.search(r"\b(round|circular|redond[ao])\b", o.get("description") or "", re.I) or _is_round(m, p[:, :2], c, r["size"][2]):
                cen, add, _ = _circle(m, c, r["size"][2])
                r.update(pos=[*cen, 0.0], rot=0.0, size=[add, add, r["size"][2]], params={"round": True})
            return r
    extra = {}
    if o["kind"] == "plant" and lo[2] > .45 and _base_height(m, c) > .35:      # on a sill or a ledge, not on the floor
        z0, height = float(lo[2]), float(max(hi[2] - lo[2], .08))
        tip, extra = tip * min(1.0, height / tip[2]), {"support": "on"}
    if o["kind"] == "plant":                      # each plant has its crown: the width comes from the silhouette
        b = d["bbox"]
        if not any(_edge(b, c["W"], c["H"]).values()):
            tip[:2] = np.clip(height * (b[2] - b[0]) / max(b[3] - b[1], 1), .05, 2.0)
    cen = (lo + hi) / 2                            # only the near face is seen: push the center back
    v = cen[:2] - np.array(c["frame"]["t"])[:2]
    missing = max(0.0, min(tip[0], tip[1]) - float(np.min((hi - lo)[:2])))
    cen[:2] += v / max(np.linalg.norm(v), 1e-6) * missing / 2
    return {"pos": [float(cen[0]), float(cen[1]), z0], "rot": 0.0, "size": [float(tip[0]), float(tip[1]), height], **extra}


def _top_outline(m, c, z) -> np.ndarray:
    """Top edge of the mask (by columns) brought to the tabletop plane."""
    xs = np.where(m.any(0))[0]
    return ray_plane(xs + .5, m.argmax(0)[xs] + .5, c, 2, z)[:, :2]


def _circle(m, c, z) -> tuple[list[float], float, float]:
    """Tabletop circle (center, diameter, relative error). What is on top covers part of the edge: the worst-fitting part is discarded."""
    q = _top_outline(m, c, z)
    q = q[np.isfinite(q).all(1)]
    v = np.ones(len(q), bool)
    for _ in range(12):
        (a, b, k), *_ = np.linalg.lstsq(np.column_stack([2 * q[v], np.ones(v.sum())]), (q[v] ** 2).sum(1), rcond=None)
        r = float(np.sqrt(max(k + a * a + b * b, 1e-4)))
        e = np.abs(np.linalg.norm(q - [a, b], axis=1) - r)
        v = e <= np.percentile(e, 65)
    return [float(a), float(b)], 2 * r, float(np.percentile(e, 60) / (2 * r))


def _is_round(m, p, c, z) -> bool:
    """The back edge of the tabletop follows a circle clearly better than a corner or a straight line."""
    if m.any(0).sum() < 30:
        return False
    _, add, err = _circle(m, c, z)
    side = float(np.ptp(np.percentile(p, [2, 98], axis=0), axis=0).max())
    return bool(err < .045 and err < _rectangle_error(m, c, z) and .75 * side < add < 1.5 * side)


def _rectangle_error(m, c, z) -> float:
    """The same as the circle error, for the best rectangle: distance from the edge to its sides."""
    q = _top_outline(m, c, z)
    q = q[np.isfinite(q).all(1)]
    best = 1.0
    for g in np.radians(np.arange(0, 90, 2)):
        x = q @ np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]])
        lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        for _ in range(8):                             # the sides are repositioned with the points that touch them
            d = np.abs(np.column_stack([x - lo, x - hi]))
            k, e = d.argmin(1), d.min(1)
            ok = e <= np.percentile(e, 65)
            for i in range(4):
                if (z_ := ok & (k == i)).sum() > 3:
                    (lo if i < 2 else hi)[i % 2] = np.median(x[z_, i % 2])
        best = min(best, float(np.percentile(np.abs(np.column_stack([x - lo, x - hi])).min(1), 60) / max(hi - lo)))
    return best


def _flat(d, m, c) -> dict | None:
    """Placemat, rug or picture: rectangle on its support plane (the texture is read from the photo)."""
    if d["obj"]["support"] == "wall":
        return _fabric(d, m, c, sep=0.01)
    p = c["Q"][geo.erode(m, 1)]
    p = p[np.isfinite(p).all(1)]
    if len(p) < 30:
        return None
    z = float(np.median(p[:, 2]))
    ys, xs = np.where(m)
    cen, w, f, g = min_rect(ray_plane(xs + .5, ys + .5, c, 2, z)[:, :2])
    if f > w:
        g, w, f = g + np.pi / 2, f, w
    return {"pos": [float(cen[0]), float(cen[1]), z], "rot": float(g), "size": [w, f, 0.006]}


def _fabric(d, m, c, sep=0.05) -> dict | None:
    """Curtain or picture: rectangle parallel to the wall, at `sep` meters."""
    k = _wall_of(m, c)
    if not k:
        return None
    pw, j = c["walls"][k], _axis(k)
    sg = 1 if k == "left" else -1
    ys, xs = np.where(m)
    q = ray_plane(xs + .5, ys + .5, c, 1 - j, pw + sg * sep)
    a, b = np.percentile(q[:, j], [0.5, 99.5])
    z0, z1 = np.percentile(q[:, 2], [0.5, 99.5])
    back = min(0.05, 2 * sep) or 0.02
    r = on_wall(k, a, b, z0, z1, back, pw, sep=max(0.0, sep - back / 2))
    r["cut_off"] = _edge(d["bbox"], c["W"], c["H"])
    return r


def _window(d, m, c) -> dict | None:
    """Window opening in its wall: from `a` to `b` and from z0 to z1."""
    r = _fabric(d, m, c, sep=0.0)
    if not r:
        return None
    j, w = _axis(r["wall"]), r["size"][0]
    return {"wall": r["wall"], "a": r["pos"][j] - w / 2, "b": r["pos"][j] + w / 2, "z0": r["pos"][2],
            "z1": r["pos"][2] + r["size"][2], "mask": d["mask"], "bbox": d["bbox"], "score": d["score"]}


def _meta(inst: dict, d: dict) -> dict:
    """Joins the measured box with the object card and its detection data."""
    o = d["obj"]
    return {"kind": o["kind"] or o["id"], "object_id": o["id"], "route": o["route"], "template": o["template"],
            "support": o["support"], "mask": d["mask"], "bbox": d["bbox"], "score": d["score"],
            "area": d.get("area", 0), "unique": o["unique"], "faces_toward": o["faces_toward"], "description": o["description"],
            "query": o.get("query"), **inst}


def _cabinets(dets, c) -> list[dict]:
    """SAM returns cabinets, doors and groups mixed: they are turned into intervals on the wall and merged."""
    faces = []
    for d in dets:
        m = geo.load_mask(d["mask"])
        r, box = _against_wall(d, m, c), geo.object_box(c["Q"], m)
        if not r or not r.get("wall") or not box:
            continue
        j, w = _axis(r["wall"]), r["size"][0]
        z0, z1 = box["min"][2], box["max"][2]
        height = z0 > 1.15
        if not height and z1 > 1.15 and d["obj"]["kind"] != "dresser":
            continue                               # mixes tall and low cabinets
        faces.append({"k": r["wall"], "a": r["pos"][j] - w / 2, "b": r["pos"][j] + w / 2, "z0": z0, "z1": z1,
                      "back": r["size"][1], "height": height, "d": d})
    modules: list[dict] = []
    for f in sorted(faces, key=lambda f: -(f["b"] - f["a"]) * (f["z1"] - f["z0"])):
        for g in modules:
            ia = min(f["b"], g["b"]) - max(f["a"], g["a"])
            iz = min(f["z1"], g["z1"]) - max(f["z0"], g["z0"])
            if g["k"] == f["k"] and g["height"] == f["height"] and ia > 0.5 * (f["b"] - f["a"]) and iz > 0.3 * (f["z1"] - f["z0"]):
                g["parts"].append(f)
                break
        else:
            if f["b"] - f["a"] > 0.1:
                modules.append({**f, "parts": []})
    res = []
    for g in modules:
        width = g["b"] - g["a"]
        doors = _separate([p for p in g["parts"] if p["b"] - p["a"] < 0.75 * width])
        n = max(len(doors), 1 if width < 0.55 else int(round(width / 0.42)))
        dresser = all(x["d"]["obj"]["kind"] == "dresser" for x in [g] + g["parts"])
        kind = "dresser" if dresser else "tall_cabinet" if g["height"] else "base_cabinet"
        tip = 0.32 if g["height"] else 0.60
        z0, z1 = (g["z0"], g["z1"]) if g["height"] else (0.0, g["z1"] if dresser else max(0.84, min(g["z1"], 0.95)))
        inst = on_wall(g["k"], g["a"], g["b"], z0, z1, float(np.clip(g["back"], 0.75 * tip, 1.25 * tip)), c["walls"][g["k"]])
        meta = _meta(inst, g["d"])
        meta.update(kind=kind, object_id=kind, support="wall" if g["height"] else "floor", unique=True,
                    params={"doors": int(min(n, 6)), "drawers": 0 if g["height"] else 3 if dresser else 1,
                            "counter": not g["height"] and not dresser})
        res.append(meta)
    return res


def _separate(parts):
    """Doors that do not overlap, from left to right."""
    res: list[dict] = []
    for p in sorted(parts, key=lambda p: p["a"]):
        if not res or p["a"] > res[-1]["b"] - 0.4 * (p["b"] - p["a"]):
            res.append(p)
    return res


def _supports(objs, c):
    """'On' objects: they rest on the surface (table, countertop...) they have underneath according to the photo."""
    sup = [o for o in objs if o["template"] in ("table", "cabinet", "stove") and o["support"] == "floor"]
    cam = np.array(c["frame"]["t"])
    for o in (o for o in objs if o["support"] == "on"):
        m = geo.load_mask(o["mask"])
        ys, xs = np.where(m)
        y1 = np.percentile(ys, 98)
        u = np.median(xs[ys > y1 - 0.12 * (ys.max() - ys.min() + 1)])
        cands = []
        for s in sup:
            z = 0.9 if s["template"] == "stove" else s["size"][2]
            p = ray_plane([u], [y1], c, 2, z)[0]
            g, dx, dy = -s["rot"], p[0] - s["pos"][0], p[1] - s["pos"][1]
            lx, ly = dx * np.cos(g) - dy * np.sin(g), dx * np.sin(g) + dy * np.cos(g)
            if abs(lx) < s["size"][0] / 2 + .05 and abs(ly) < s["size"][1] / 2 + .05:
                cands.append((abs(z - o["pos"][2]), z, p, s))
        if cands:
            _, z, p, s = min(cands, key=lambda t: t[0])
            if o["route"] != "flat":
                v = p[:2] - cam[:2]
                o["pos"][:2] = (p[:2] + v / np.linalg.norm(v) * 0.35 * min(o["size"][:2])).tolist()
                height = (ys.max() - ys.min()) / c["f"] * np.linalg.norm(p - cam)
                o["size"][2] = float(np.clip(height, 0.4 * o["size"][2], 2.2 * o["size"][2]))
            o["pos"][2], o["on"] = float(z), s["object_id"]
        elif o["pos"][2] < 0.25:
            o["pos"][2] = 0.0


def _number(objs):
    """Name of each instance (chair_2) and model it shares with the others (chair)."""
    n: dict[str, int] = {}
    heights: dict[str, list[float]] = {}
    for o in objs:
        base = slug(o["object_id"])
        n[base] = n.get(base, 0) + 1
        o["instance"] = f"{base}_{n[base]}"
        o["asset"] = o["instance"] if o["unique"] else base
        if not o["unique"]:                             # a table pot and a floor plant are not the same model
            for i, height in enumerate(categories := heights.setdefault(base, [])):
                if max(height, o["size"][2]) < 2 * min(height, o["size"][2]):
                    break
            else:
                i = len(categories)
                categories.append(o["size"][2])
            if i and o["route"] != "flat":
                o["asset"] = f"{base}_kind{i + 1}"


def _lim(o, j):
    """Ends of the furniture along axis `j`."""
    return o["pos"][j] - o["size"][0] / 2, o["pos"][j] + o["size"][0] / 2


def _set_limit(o, j, a, b):
    """Places the furniture between `a` and `b` along axis `j`."""
    o["pos"][j], o["size"][0] = (a + b) / 2, b - a


def _windows_and_fabrics(e):
    """The window opening continues behind the curtains; curtains cut off by the frame are completed."""
    for v in e["windows"]:
        j = _axis(v["wall"])
        mine = [t for t in e["objects"] if t["route"] == "fabric" and t["wall"] == v["wall"]
                and _lim(t, j)[1] > v["a"] - .3 and _lim(t, j)[0] < v["b"] + .3]
        if not mine:
            continue
        v["z1"] = max(v["z1"], max(t["pos"][2] + t["size"][2] for t in mine) - 0.08)
        tall = [t for t in mine if t["size"][2] < 0.8 * t["size"][0]]
        lat = sorted((t for t in mine if t not in tall), key=lambda t: t["pos"][j])
        if len(lat) != 2:
            continue
        w = max(t["size"][0] for t in lat)
        for t, side in zip(lat, (0, 1)):           # symmetric pair: complete the cropped one outward
            a, b = _lim(t, j)
            if b - a < w - 0.02 and (t["cut_off"]["left"] or t["cut_off"]["right"]):
                _set_limit(t, j, *((b - w, b) if side == 0 else (a, a + w)))
        v["a"], v["b"] = min(v["a"], _lim(lat[0], j)[0] + 0.08), max(v["b"], _lim(lat[1], j)[1] - 0.12)
        for t in tall:
            a, b = _lim(t, j)
            _set_limit(t, j, min(a, _lim(lat[0], j)[0]), max(b, _lim(lat[1], j)[1]))


def _fit(e, tol=0.16):
    """Adjacent furniture on a wall: close gaps, remove small overlaps and reach the corner."""
    def is_row(o, k, height):
        return (o.get("wall") == k and o["route"] == "template" and o["template"] not in ("outlet", "hood", "door")
                and (o["support"] == "wall") == height)
    lows = [o for o in e["objects"] if o.get("kind") == "base_cabinet"]
    if lows:                                          # a single countertop height, flush with the stove if there is one
        z = .905 if any(o["template"] == "stove" for o in e["objects"]) else float(np.median([o["size"][2] for o in lows]))
        for o in lows:
            o["size"][2] = z
    for height in (True, False):
        for k in e["walls"]:
            j = _axis(k)
            row = sorted((o for o in e["objects"] if is_row(o, k, height)), key=lambda o: o["pos"][j])
            if row and row[0]["template"] == "cabinet" and k == "back" and "left" in e["walls"]:
                depth_ = max([o["size"][1] for o in e["objects"] if is_row(o, "left", height)] + [0.0])
                a, b = _lim(row[0], j)
                if a < depth_ + 1.5 * tol and b > depth_ + 0.1:
                    _set_limit(row[0], j, depth_, b)
            if row and k == "left" and "back" in e["walls"] and row[-1]["template"] == "cabinet":
                a, b = _lim(row[-1], j)
                if b > -0.75:
                    _set_limit(row[-1], j, a, 0.0)
            for p, q in zip(row, row[1:]):
                (a1, b1), (a2, b2) = _lim(p, j), _lim(q, j)
                if abs(a2 - b1) >= tol:
                    continue
                if p["template"] == "cabinet" and q["template"] != "cabinet":
                    _set_limit(p, j, a1, a2)           # the cabinet gives way; the appliance keeps its width
                elif q["template"] == "cabinet" and p["template"] != "cabinet":
                    _set_limit(q, j, b1, b2)
                else:
                    _set_limit(p, j, a1, (b1 + a2) / 2)
                    _set_limit(q, j, (b1 + a2) / 2, b2)


def _limits(e):
    """Room outline: measured walls and, where they are not seen, what the camera and the objects span."""
    cam, p = e["frame"]["t"], e["walls"]
    r = [(o["pos"], max(o["size"][:2]) / 2) for o in e["objects"]]
    xs = [cam[0] - .6, cam[0] + .6] + [q[0] + s * m for q, m in r for s in (-1, 1)]
    ys = [cam[1] - .6, cam[1] + .6] + [q[1] + s * m for q, m in r for s in (-1, 1)]
    e["limits"] = {"x0": p.get("left", min(xs) - .3), "x1": p.get("right", max(xs) + .3),
                    "y0": min(ys) - .3, "y1": p.get("back", max(ys) + .3)}


def build(P: np.ndarray, f: float, dets: list[dict], cfg: dict, log=print) -> dict:
    """Point map + detections -> room description (scene.json) with each object measured and placed."""
    H, W, _ = P.shape

    def union(kind):
        u = np.zeros((H, W), bool)
        for d in dets:
            if d["obj"]["kind"] == kind:
                u |= geo.load_mask(d["mask"])
        return u
    floor, wall = union("floor"), union("wall")
    frame = geo.room_frame(P, floor, wall)
    Q, N = geo.to_room(P, frame), geo.normals(P) @ frame["R"].T
    walls = geo.find_walls(Q, N, wall if wall.sum() > 2000 else np.isfinite(P).all(2) & ~floor)
    des = np.array([-walls.get("left", 0.0), -walls.get("back", 0.0), 0.0])   # origin: left-back corner
    frame["t"] = frame["t"] + des
    Q = Q + des
    walls = {k: float(v + des[1 - _axis(k)]) for k, v in walls.items()}
    log(f"  room: camera at {frame['t'][2]:.2f} m, walls {({k: round(v, 2) for k, v in walls.items()})}")
    c = dict(Q=Q, N=N, frame=frame, f=f, W=W, H=H, walls=walls)
    e = {"W": W, "H": H, "f": f, "frame": {"R": frame["R"].tolist(), "t": frame["t"].tolist()}, "walls": walls,
         "floor_quality": float(frame["floor_quality"]), "ceiling": cfg["vision"]["ceiling_height_m"], "objects": [], "windows": []}
    for d in _with_pot(dets):
        o = d["obj"]
        if o["route"] == "surface" or o["template"] == "cabinet":
            continue
        m = geo.load_mask(d["mask"])
        if o["route"] == "window":
            v = _window(d, m, c)
            if v:
                e["windows"].append(v)
            continue
        fn = {"fabric": _fabric, "flat": _flat}.get(o["route"]) or (_against_wall if o["against_wall"] and walls else _free_box)
        inst = fn(d, m, c)
        if inst:
            e["objects"].append(_meta(inst, d))
    e["objects"] += _cabinets([d for d in dets if d["obj"]["template"] == "cabinet"], c)
    _supports(e["objects"], c)
    _number(e["objects"])
    _windows_and_fabrics(e)
    _fit(e)
    _limits(e)
    return e
