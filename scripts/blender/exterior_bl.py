"""Terrain, buildings, path and sky of exterior scenes. Used by assemble_scene.py."""
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import templates as pl

PLANT = 3.3                # height between floors


def soft(a, r):
    """Repeated moving average (Blender does not ship scipy)."""
    for _ in range(2):
        for axis in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in (0, 1)], mode="edge"), axis)
            n = a.shape[axis]
            a = (np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis) - np.take(c, range(n), axis)) / (2 * r + 1)
    return a


def _mesh(name, V, F, uv=None):
    """New object from vertices and faces. `uv`, if given, is one coordinate per vertex."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F])
    if uv is not None:
        l = me.uv_layers.new(name="UVMap")
        idx = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", idx)
        l.data.foreach_set("uv", np.asarray(uv, float)[idx].ravel())
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if uv is not None:
        o["uv_list"] = 1
    return o


def terrain(E, arch, mats, boxes):
    """One object per floor category, stitched by the same vertices."""
    T = E["exterior"]["terrain"]
    X, Y, C = np.array(T["x"]), np.array(T["y"]), np.array(T["category"])
    pf = np.array(T["profile"])
    raise_ = np.zeros((len(X), len(Y)))
    a = np.array(T["elevation"])
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):           # the curb lifts its four corners
        raise_[i:i + a.shape[0], j:j + a.shape[1]] = np.maximum(raise_[i:i + a.shape[0], j:j + a.shape[1]], a)
    GX, GY = np.meshgrid(X, Y, indexing="ij")
    Z = np.interp(GY, pf[:, 0], pf[:, 1]) + raise_
    rng = np.random.default_rng(0)
    soil = np.zeros_like(Z)
    for k, n in enumerate(T["categories"]):                     # soil and lawn are not completely flat
        if n in ("soil", "lawn"):
            m = np.zeros_like(Z)
            m[:-1, :-1] = C == k
            soil += m * (.05 if n == "soil" else .025)
    Z += soft(rng.normal(size=Z.shape), 3) * 3 * soft(soil, 2) * np.clip(1.2 - GY / 25, 0, 1)
    V = np.stack([GX, GY, Z], -1).reshape(-1, 3)
    ny = len(Y)
    I = np.arange(len(X) - 1)[:, None] * ny + np.arange(ny - 1)[None]
    F = np.stack([I, I + ny, I + ny + 1, I + 1], -1)
    for k, n in enumerate(T["categories"]):
        f = F[C == k]
        if not len(f):
            continue
        esc = (mats.get(n) or {}).get("scale_m", 2.0)
        parts = [(n, f)]
        if (mats.get(n) or {}).get("camera_uv"):            # a photo texture: only where the camera sees the ground
            seen = _in_photo(E, V)
            inside = seen[f].all(1)
            parts = [(n, f[inside]), (f"{n}_off_photo" if f"{n}_off_photo" in mats else n, f[~inside])]
        for mat, f in parts:
            if not len(f):
                continue
            us, inv = np.unique(f, return_inverse=True)
            uv = _camera_uv(E, V[us]) if mat == n and (mats.get(n) or {}).get("camera_uv") else V[us][:, :2] / (mats.get(mat) or {}).get("scale_m", esc)
            o = _mesh(f"floor_{mat}", V[us], inv.reshape(-1, 4), uv)
            for p in o.data.polygons:
                p.use_smooth = True
            arch(o, f"floor_{mat}", mat)
    for i, l in enumerate(E["exterior"]["slabs"]):
        c = [tuple(q) for q in l["outline"]]
        arch(pl.slab(c, l["z"] - .04, l["z"] + .035, "slab", .008), f"slab_{i}", "slab")


def _in_photo(E, P, margin=.02):
    """Points the reference camera sees: in front of it and inside the frame."""
    R, t = np.array(E["frame"]["R"]), np.array(E["frame"]["t"])
    c = (P - t) @ R
    z = np.maximum(c[:, 2], 1e-3)
    u, v = c[:, 0] / z * E["f"] / E["W"] + .5, c[:, 1] / z * E["f"] / E["H"] + .5
    return (c[:, 2] > .5) & (u > -margin) & (u < 1 + margin) & (v > -margin) & (v < 1 + margin)


def _camera_uv(E, P):
    """World points -> UV of the reference photo (as geometry.project, with v going up)."""
    R, t = np.array(E["frame"]["R"]), np.array(E["frame"]["t"])
    c = (P - t) @ R
    z = np.maximum(c[:, 2], 1e-3)
    u = c[:, 0] / z * E["f"] / E["W"] + .5
    v = c[:, 1] / z * E["f"] / E["H"] + .5
    uv = np.column_stack([u, 1 - v])
    return 1 - np.abs(np.mod(uv, 2) - 1)                   # outside the photo, mirrored: a smear of the edge pixels looks worse


def _local(y):
    """(along, inward, z) -> world."""
    p = y["flat"]
    if y["face"] == "front":
        return Matrix.Translation((0, p, 0))
    if y["face"] == "faces_right":                             # u -> y, inward -> -x
        return Matrix(((0, -1, 0, p), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    return Matrix(((0, 1, 0, p), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))


def _roof_prism(u0, u1, d0, d1, z_low, z_high, opening):
    """Piece with the top edge (and optionally the bottom one) sloped: z at the ends (left, right)."""
    V = [(u0, d0, z_low[0]), (u1, d0, z_low[1]), (u1, d1, z_low[1]), (u0, d1, z_low[0]), (u0, d0, z_high[0]), (u1, d0, z_high[1]), (u1, d1, z_high[1]), (u0, d1, z_high[0])]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = _mesh(opening, V, F)
    o.data.materials.append(pl._mat(opening))
    return o


def buildings(E, arch, put, mats, boxes):
    """Walls split around their openings, interior, windows and roof of each building. The far ones, with their photo."""
    for b in E["exterior"]["buildings"]:
        for k, y in enumerate(b["volumes"]):
            M, pf, G = _local(y), np.array(y["profile"]), .3
            label = f"{b['id']}_v{k}"
            zt = lambda u: float(np.interp(u, pf[:, 0], pf[:, 1]))
            base = y["z0"] if y["z0"] is not None else -1.2
            hs = [h for h in b["openings"] if h["vol"] == k]
            if not b["principal"]:
                _far(y, label, arch, put, M, base, pf, boxes, mats, f"photo_{b['id']}_{k}")
                continue
            segs = y.get("segments") or [{"u0": y["u0"], "u1": y["u1"]}]
            cuts_ = sorted({round(c, 3) for c in [y["u0"], y["u1"], *pf[:, 0], *[s["u0"] for s in segs], *[c for h in hs for c in (h["u0"], h["u1"])]]
                             if y["u0"] - 1e-3 <= c <= y["u1"] + 1e-3})
            for i, (a, c) in enumerate(zip(cuts_, cuts_[1:])):
                if c - a < .01:
                    continue
                cen = (a + c) / 2
                seg = max(j for j, s in enumerate(segs) if s["u0"] <= cen + 1e-6)
                mat, z = f"facade_{k}_{seg}", base
                for n, h in enumerate(sorted((h for h in hs if h["u0"] < cen < h["u1"]), key=lambda h: h["z0"])):
                    if h["z0"] - z > .02:
                        arch(put(_roof_prism(a, c, 0, G, (z, z), (h["z0"], h["z0"]), mat), M), f"{label}_wall{i}_{n}", mat)
                    z = max(z, h["z1"])
                arch(put(_roof_prism(a, c, 0, G, (z, z), (zt(a), zt(c)), mat), M), f"{label}_wall{i}_t", mat)
            ult = f"facade_{k}_{len(segs) - 1}"
            for side, (a, c), mat in (("left", (y["u0"], y["u0"] + G), f"facade_{k}_0"), ("right", (y["u1"] - G, y["u1"]), ult)):
                arch(put(_roof_prism(a, c, G, y["back"], (base, base), (zt(a), zt(c)), mat), M), f"{label}_{side}", mat)
            arch(put(_roof_prism(y["u0"], y["u1"], y["back"] - .1, y["back"], (base, base), (zt(y["u0"]), zt(y["u1"])), ult), M), f"{label}_back", ult)
            # interior: floor slabs and a partition, so the glass shows depth
            ztmax = float(pf[:, 1].max())
            if any(h["kind"] == "window" for h in hs):
                z = .25
                while z < ztmax - 1.5:
                    arch(put(pl.box(y["u0"] + G, y["u1"] - G, G, y["back"] - .15, z - .25, z, "interior_ed", 0), M), f"{label}_slab{z:.0f}", "interior_ed")
                    z += PLANT
                arch(put(pl.box(y["u0"] + G, y["u1"] - G, min(5, y["back"] - .4), min(5.1, y["back"] - .3), base, ztmax - .3, "interior_ed", 0), M), f"{label}_partition", "interior_ed")
            for n, h in enumerate(hs):
                _module(h, f"{label}_{h['kind']}{n}", arch, put, M, G, boxes)
            # roof: a slab that follows the profile and overhangs at the front and the sides
            al, gr = (.9, .28) if y["u1"] - y["u0"] > 6 else (.4, .18)
            P = [(y["u0"] - al, zt(y["u0"])), *[(u, z) for u, z in pf[1:-1]], (y["u1"] + al, zt(y["u1"]))]
            for i, ((a, za), (c, zc)) in enumerate(zip(P, P[1:])):
                arch(put(_roof_prism(a, c, -al, y["back"] + .2, (za - .02, zc - .02), (za + gr, zc + gr), "roof"), M), f"{label}_roof{i}", "roof")


def _far(y, label, arch, put, M, base, pf, boxes, mats, mat):
    """Far building: a box with the photo of its facade."""
    u0, u1, zmin, zmax = y["u0"], y["u1"], 0.0, float(pf[:, 1].max())
    for i, ((a, za), (c, zc)) in enumerate(zip(pf, pf[1:])):
        V = [(a, 0, base), (c, 0, base), (c, 0, zc), (a, 0, za)]
        uv = [((v[0] - u0) / (u1 - u0), (v[2] - zmin) / max(zmax - zmin, .1)) for v in V]
        arch(put(_mesh("f", V, [(0, 1, 2, 3)], uv), M), f"{label}_photo{i}", mat if mat in mats else "back_bld")
    z = float(pf[:, 1].min())
    arch(put(pl.box(u0, u1, .02, y["back"], base, z, "back_bld", 0), M), f"{label}_box", "back_bld")


def _module(h, label, arch, put, M, G, boxes):
    """Window, glazed door or gate, fitted to the opening."""
    u0, u1, z0, z1 = h["u0"], h["u1"], h["z0"], h["z1"]
    f, w, height = .06, u1 - u0, z1 - z0

    def c(a, b, d0, d1, za, zb, mat, n):
        arch(put(pl.box(a, b, d0, d1, za, zb, "a", .004), M), f"{label}_{n}", mat)
    for n, (a, b, za, zb) in enumerate(((u0, u0 + f, z0, z1), (u1 - f, u1, z0, z1), (u0 + f, u1 - f, z0, z0 + f), (u0 + f, u1 - f, z1 - f, z1))):
        c(a, b, -.03, .12, za, zb, "frame_bld", f"frame{n}")
    if h["kind"] == "gate":
        n = max(4, round(height / .45))
        for i in range(n):
            za, zb = z0 + f + i * (height - 2 * f) / n, z0 + f + (i + 1) * (height - 2 * f) / n
            c(u0 + f, u1 - f, .05, .10, za + .008, zb - .008, "gate", f"slat{i}")
        c(u0 + f, u1 - f, .10, .12, z0 + f, z1 - f, "frame_bld", "back")
        return
    m = max(1, round(w / 1.15))
    for i in range(1, m):
        x = u0 + i * w / m
        c(x - .025, x + .025, -.01, .10, z0 + f, z1 - f, "frame_bld", f"mullion{i}")
    if h["kind"] == "window" and height > 1.2:
        z = z0 + height * .3
        c(u0 + f, u1 - f, 0, .09, z - .02, z + .02, "frame_bld", "crossbar")
    if not boxes:
        o = arch(put(pl.box(u0 + f, u1 - f, .04, .05, z0 + f, z1 - f, "a", 0), M), f"{label}_glass", "glass")
        o.visible_shadow = False


def _solid(name, V, F, uv=None):
    """Like _mesh, with the normals facing out."""
    o = _mesh(name, V, F, uv)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


def _sweep(name, rows):
    """Closed cross-sections (same number of points each) one after another along a path -> solid with end caps."""
    R = np.asarray(rows, float)
    n, k = R.shape[:2]
    F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
    F += [tuple(range(k))[::-1], tuple((n - 1) * k + j for j in range(k))]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[:, 0], axis=0), axis=1))])           # along the path
    c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[0], axis=0), axis=1))])              # around the section
    uv = np.stack(np.meshgrid(s, c, indexing="ij"), -1).reshape(-1, 2)
    return _solid(name, R.reshape(-1, 3), F, uv)


def _boxes(name, boxes):
    """Many oriented boxes in one mesh. Each box: centre, along (unit 2D), half sizes (along, across), z0, z1."""
    V, F = [], []
    for c, a, (ha, hc), z0, z1 in boxes:
        a = np.asarray(a, float)
        nrm = np.array([-a[1], a[0]])
        base = len(V)
        for z in (z0, z1):
            for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.asarray(c[:2], float) + sa * ha * a + sc * hc * nrm
                V.append((p[0], p[1], z))
        F += [(base, base + 3, base + 2, base + 1), (base + 4, base + 5, base + 6, base + 7)] + \
             [(base + i, base + (i + 1) % 4, base + 4 + (i + 1) % 4, base + 4 + i) for i in range(4)]
    return _solid(name, V, F)


def _prism(c, r, z0, z1, k=10):
    """Vertices and faces of a vertical round column."""
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    V = [(c[0] + r * math.cos(x), c[1] + r * math.sin(x), z) for z in (z0, z1) for x in a]
    F = [tuple(range(k))[::-1], tuple(range(k, 2 * k))] + [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
    return V, F


DEM_LAYERS = ("water", "gravel", "grass", "forest", "rock")


def terrain_dem(E, arch, mats, boxes):
    """The ground for kilometres around, from the elevation model; under the photo's own terrain it sinks out of the way."""
    g = (E["exterior"].get("dem") or {}).get("grid")
    if not g or boxes:
        return
    X, Y, Z, L = np.array(g["x"]), np.array(g["y"]), np.array(g["z"], float), np.array(g["layer"])
    lim = E.get("limits") or {}
    if lim and not E["exterior"].get("game"):        # the near terrain comes from the photo: the model's ground stays below it
        inside = (X[None, :] > lim["x0"] - 5) & (X[None, :] < lim["x1"] + 5) & (Y[:, None] > lim["y0"] - 5) & (Y[:, None] < lim["y1"] + 5)
        Z = np.where(inside, np.minimum(Z - 2.0, -.6), Z)
    fine = E["exterior"]["dem"].get("fine")
    parts = [(X, Y, Z, L)] + ([(np.array(fine["x"]), np.array(fine["y"]), np.array(fine["z"], float), np.array(fine["layer"]))] if fine else [])
    Vs, Fs, Cs, base = [], [], [], 0
    for j, (x_, y_, z_, l_) in enumerate(parts):
        GX, GY = np.meshgrid(x_, y_)                  # rows: Y, columns: X
        nx = len(x_)
        I = np.arange(len(y_) - 1)[:, None] * nx + np.arange(nx - 1)[None]
        F = np.stack([I, I + 1, I + nx + 1, I + nx], -1).reshape(-1, 4)
        C = l_[:-1, :-1].reshape(-1)
        if j == 0 and fine:                           # the coarse grid leaves a hole where the fine one goes
            fx, fy = (fine["x"][0], fine["x"][-1]), (fine["y"][0], fine["y"][-1])
            cx = (GX.reshape(-1)[F[:, 0]] + GX.reshape(-1)[F[:, 2]]) / 2
            cy = (GY.reshape(-1)[F[:, 0]] + GY.reshape(-1)[F[:, 2]]) / 2
            out = ~((cx > fx[0] + 15) & (cx < fx[1] - 15) & (cy > fy[0] + 15) & (cy < fy[1] - 15))
            F, C = F[out], C[out]
        Vs.append(np.stack([GX, GY, z_], -1).reshape(-1, 3))
        Fs.append(F + base)
        Cs.append(C)
        base += len(Vs[-1])
    V, F, C = np.vstack(Vs), np.vstack(Fs), np.concatenate(Cs)
    wf = E["exterior"]["dem"].get("water_file")
    if wf and Path(wf).exists():                      # the map's river: its own surface, over a gravel bed
        W = np.load(wf)
        if len(W["f"]):
            o = _mesh("water_surface", W["v"], W["f"], W["v"][:, :2] / 20.0)
            arch(o, "water_surface", "dem_water")
    for k, n in enumerate(DEM_LAYERS):
        f = F[C == k]
        if not len(f):
            continue
        us, inv = np.unique(f, return_inverse=True)
        m = "dem_bed" if n == "water" and wf else f"dem_{n}"
        o = _mesh(f"terrain_{n}", V[us], inv.reshape(-1, 4), V[us][:, :2] / (mats.get(m) or {}).get("scale_m", 20.0))
        for p in o.data.polygons:
            p.use_smooth = True
        arch(o, f"terrain_{n}", m)


CONIFERS = {                                         # species of the Rockies: height (m), crown start, crown radius / H, whorls, color
    "spruce": (24.0, .10, .20, 11, (.040, .075, .050)),        # Engelmann spruce: tall narrow cone to the ground
    "fir": (18.0, .06, .24, 9, (.045, .090, .045)),            # subalpine fir: dense spire
    "pine": (22.0, .50, .14, 6, (.075, .100, .040)),           # lodgepole pine: bare trunk, short crown
}


def _conifer(name, kind):
    """A conifer for a game, base at the origin: trunk and drooping whorls of jagged branches (a star outline, not a
    smooth cone), about 600 triangles. Unreal makes the lower LODs on import."""
    import bmesh
    H, c0, rr, n, _ = CONIFERS[kind]
    rng = np.random.default_rng(len(kind))
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=H * .018, radius2=H * .006, depth=H * .96,
                          matrix=Matrix.Translation((0, 0, H * .48)))
    for f in bm.faces:
        f.material_index = 1
    for k in range(n):                               # from the bottom whorl up: wider, lower, more drooping below
        f = k / max(n - 1, 1)
        z_top = H * (c0 + (1 - c0) * (f + 1 / n) * .98)
        R = H * rr * (1 - f) ** .9 + H * .02
        drop = R * (.75 - .25 * f)
        m = 10 if R > 1.5 else 7
        a0 = rng.uniform(0, 6.283)
        top = bm.verts.new((0, 0, z_top))
        ring, inner = [], []
        for i in range(m * 2):
            a = a0 + i * math.pi / m
            r = R * (1.0 if i % 2 == 0 else .62) * rng.uniform(.85, 1.1)     # branch tips and gaps between them
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z_top - drop * (1.0 if i % 2 == 0 else .8) + rng.uniform(-.1, .1) * R)))
            inner.append(bm.verts.new((r * .35 * math.cos(a), r * .35 * math.sin(a), z_top - drop * .55)))
        for i in range(m * 2):
            j = (i + 1) % (m * 2)
            bm.faces.new((top, ring[i], ring[j]))
            bm.faces.new((ring[j], ring[i], inner[i], inner[j]))
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return bpy.data.objects.new(name, me)


def forest(E, mats, col):
    """The trees of the elevation model's forest layer, as instances (geometry nodes): cheap to render by the hundred thousand.
    Three species picked per tree (column 5 of forest.npy). Unreal gets the same instances as foliage (terrain/foliage.json)."""
    f = ((E["exterior"].get("dem") or {}).get("forest") or {}).get("file")
    if not f or not Path(f).exists():
        return None
    T = np.load(f)
    bark = bpy.data.materials.get("conifer_bark") or bpy.data.materials.new("conifer_bark")
    bark.use_nodes = True
    bark.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.12, .08, .05, 1)
    variants = bpy.data.collections.new("conifer_variants")
    col.children.link(variants)
    for kind, (*_, c) in CONIFERS.items():
        tree = _conifer(f"conifer_{kind}", kind)
        m = bpy.data.materials.new(f"conifer_leaves_{kind}")
        m.use_nodes = True
        bs = m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (*c, 1)
        bs.inputs["Roughness"].default_value = .85
        tree.data.materials.append(m)
        tree.data.materials.append(bark)
        variants.objects.link(tree)
    variants.hide_render = True
    me = bpy.data.meshes.new("forest_points")
    me.from_pydata([tuple(map(float, p)) for p in T[:, :3]], [], [])
    var = T[:, 5] if T.shape[1] > 5 else np.arange(len(T)) % len(CONIFERS)
    for n, v in (("yaw", np.radians(T[:, 3])), ("size", T[:, 4]), ("variant", var)):
        a = me.attributes.new(n, "FLOAT", "POINT")
        a.data.foreach_set("value", v.astype(np.float32))
    o = bpy.data.objects.new("forest", me)
    col.objects.link(o)
    ng = bpy.data.node_groups.new("forest_instances", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    inst, info = N.new("GeometryNodeInstanceOnPoints"), N.new("GeometryNodeCollectionInfo")
    info.inputs["Collection"].default_value = variants
    info.inputs["Separate Children"].default_value = True
    info.inputs["Reset Children"].default_value = True
    inst.inputs["Pick Instance"].default_value = True
    attrs = {}
    for n in ("yaw", "size", "variant"):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = "FLOAT"
        a.inputs["Name"].default_value = n
        attrs[n] = a
    rot, e2r = N.new("ShaderNodeCombineXYZ"), N.new("FunctionNodeEulerToRotation")
    L.new(gi.outputs[0], inst.inputs["Points"])
    L.new(info.outputs[0], inst.inputs["Instance"])
    L.new(attrs["variant"].outputs["Attribute"], inst.inputs["Instance Index"])
    L.new(attrs["yaw"].outputs["Attribute"], rot.inputs["Z"])
    L.new(rot.outputs[0], e2r.inputs[0])
    L.new(e2r.outputs[0], inst.inputs["Rotation"])
    L.new(attrs["size"].outputs["Attribute"], inst.inputs["Scale"])
    L.new(inst.outputs[0], go.inputs[0])
    mod = o.modifiers.new("forest", "NODES")
    mod.node_group = ng
    return o


def _stepped(P, IN, deck, bottom):
    """Samples along the bridge with a repeated one where the underside changes level, so the step is a vertical face."""
    out = []
    for i in range(len(P)):
        out.append((P[i], IN[i], deck[i], bottom[i]))
        if i + 1 < len(P) and abs(bottom[i + 1] - bottom[i]) > .05:
            m, mi, md = (P[i] + P[i + 1]) / 2, (IN[i] + IN[i + 1]) / 2, (deck[i] + deck[i + 1]) / 2
            out += [(m, mi, md, bottom[i]), (m, mi, md, bottom[i + 1])]
    return out


def _leaning(name, posts):
    """Posts from (base, top) points, square section `r`: a railing that leans out."""
    V, F = [], []
    for p0, p1, r in posts:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        base = len(V)
        for c in (p0, p1):
            for dx, dy in ((-r, -r), (r, -r), (r, r), (-r, r)):
                V.append((c[0] + dx, c[1] + dy, c[2]))
        F += [(base, base + 3, base + 2, base + 1), (base + 4, base + 5, base + 6, base + 7)] + \
             [(base + i, base + (i + 1) % 4, base + 4 + (i + 1) % 4, base + 4 + i) for i in range(4)]
    return _solid(name, V, F)


def bridges(E, arch):
    """Bridges measured from the photo (or from published dimensions): deck, girders, railings with cables, piers or abutments."""
    for b in E["exterior"].get("bridges", []):
        A, IN = np.array(b["axis"]), np.array(b["inward"])
        P, deck, bottom, w, R = A[:, :2], A[:, 2], A[:, 3], b["width"], b["rail"]
        tan = np.gradient(P, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
        S = _stepped(P, IN, deck, bottom)

        def rows(sec, samples=None):
            """Cross-sections along the bridge (or along the given samples)."""
            if samples is None:
                return [[(*(P[i] + s * IN[i]), z) for s, z in sec(i)] for i in range(len(P))]
            return [[(*(p + s * n), z) for s, z in sec(dk, bt)] for p, n, dk, bt in samples]
        label = b["id"]
        arch(_sweep(f"{label}_deck", rows(lambda i: [(0, deck[i] - .25), (w, deck[i] - .25), (w, deck[i]), (0, deck[i])])), f"{label}_deck", "bridge_deck")
        gw = b.get("girders")
        spans = [(-.06, w + .06)] if not gw else [(-.06, gw), (w - gw, w + .06)]       # one solid girder, or a pair under the deck edges
        for k, (g0, g1) in enumerate(spans):
            arch(_sweep(f"{label}_girder{k}", rows(lambda dk, bt: [(g0, bt), (g1, bt), (g1, dk - .25), (g0, dk - .25)], S)), f"{label}_girder{k}", "bridge_fascia")
        if gw and b.get("bracing"):
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            braces = []
            for L in np.arange(2.0, arc[-1] - 2.0, 4.0):
                i, j = (min(int(np.searchsorted(arc, x)), len(P) - 1) for x in (L, L + 4.0))
                a0, a1 = P[i] + gw * IN[i], P[j] + (w - gw) * IN[j]
                for p0, p1 in ((a0, a1), (P[i] + (w - gw) * IN[i], P[j] + gw * IN[j])):
                    d = p1 - p0
                    z = (deck[i] + deck[j]) / 2 - .25
                    braces.append(((p0 + p1) / 2, d / np.linalg.norm(d), (np.linalg.norm(d) / 2, .05), z - .35, z - .2))
            arch(_boxes(f"{label}_bracing", braces), f"{label}_bracing", "bridge_haunch")
        lean = math.radians(b.get("rail_lean_deg", 0))
        top_mat = "bridge_fascia" if b.get("rail_top") == "wood" else "bridge_rail"
        for side, s0, out in (("near", .05, -1), ("far", w - .05, 1)):
            def at(h, s0=s0, out=out):
                """Across position of the railing at height h."""
                return s0 + out * math.tan(lean) * h            # the posts lean outwards: so do rail and cables
            arch(_sweep(f"{label}_rail", rows(lambda i: [(at(R) - .06, deck[i] + R - .07), (at(R) + .06, deck[i] + R - .07), (at(R) + .06, deck[i] + R),
                                                       (at(R) - .06, deck[i] + R)])), f"{label}_rail_{side}", top_mat)
            for k in range(6):
                h = .14 + k * (R - .24) / 5
                arch(_sweep(f"{label}_cable", rows(lambda i: [(at(h) - .006, deck[i] + h), (at(h) + .006, deck[i] + h), (at(h) + .006, deck[i] + h + .012),
                                                            (at(h) - .006, deck[i] + h + .012)])), f"{label}_cable_{side}{k}", "bridge_rail")
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            posts = []
            for L in np.arange(.5, arc[-1], 1.8):
                i = min(int(np.searchsorted(arc, L)), len(P) - 1)
                posts.append(((*(P[i] + s0 * IN[i]), deck[i]), (*(P[i] + at(R - .07) * IN[i]), deck[i] + R - .07), .03))
            arch(_leaning(f"{label}_posts", posts), f"{label}_posts_{side}", "bridge_rail")
        V, F, caps = [], [], []
        for p in b["piers"]:                         # columns measured in the photo, joined on top by a cap under the girder
            C = p["columns"]
            for c in C:
                v, f = _prism(c["xy"], c["r"], c["z0"], p["cap_z0"] + .05)
                F += [tuple(x + len(V) for x in q) for q in f]
                V += v
            a, z = np.array(C[0]["xy"]), np.array(C[-1]["xy"])
            d = z - a
            L = float(np.linalg.norm(d))
            along = d / L if L > .3 else IN[p["i"]]
            caps.append(((a + z) / 2, along, (L / 2 + C[0]["r"] + .3, .5), p["cap_z0"], p["cap_z1"] + .05))
        for ab in b.get("abutments", []):            # pile cap on large piles at each bank
            caps.append((ab["xy"], ab["along"], tuple(ab["half"]), ab["z0"], ab["z1"]))
            for c in ab["piles"]:
                v, f = _prism(c["xy"], c["r"], c["z0"], ab["z0"] + .05, 14)
                F += [tuple(x + len(V) for x in q) for q in f]
                V += v
        if V:
            arch(_solid(f"{label}_piers", V, F), f"{label}_piers", "bridge_pier")
        if caps:
            arch(_boxes(f"{label}_caps", caps), f"{label}_caps", "bridge_pier")
        for k, h in enumerate(b.get("haunches", [])):   # tapered steel shoes between the abutment and each girder
            idx = list(range(h["i0"], h["i1"] + 1))
            n = max(len(idx) - 1, 1)
            for g, (g0, g1) in enumerate(spans):
                sec = []
                for m, i in enumerate(idx):
                    f = (m / n) if h["end"] == h["i0"] else 1 - m / n      # 0 at the abutment, 1 where the haunch ends
                    z_low = h["z0"] + f * (bottom[i] - .05 - h["z0"])
                    sec.append([(*(P[i] + s * IN[i]), z) for s, z in ((g0 + .1, z_low), (g1 - .1, z_low), (g1 - .1, bottom[i] + .02), (g0 + .1, bottom[i] + .02))])
                arch(_sweep(f"{label}_haunch{k}_{g}", sec), f"{label}_haunch{k}_{g}", "bridge_haunch")
        if gw:                                       # the pair is closed at both ends and over each support by a cross beam
            ends = []
            for i in sorted({0, len(P) - 1, *b.get("supports", [])}):
                ends.append(((P[i] + IN[i] * w / 2), IN[i], (w / 2, .15), bottom[i] + .02, deck[i] - .25))
            arch(_boxes(f"{label}_diaphragms", ends), f"{label}_diaphragms", "bridge_fascia")


def backdrops(E, arch, boxes):
    """Mountains and forest far away: a card with the photo, which only has to look right from the camera."""
    if boxes:
        return
    for b in E["exterior"].get("backdrops", []):
        if "ridge" in b:                               # relief: from the ground up to the crest, leaning back
            R, y = np.array(b["ridge"]), b["depth"]
            back = y + .25 * max(R[:, 1].max(), 10)
            V = [(x, y, -1.0) for x, _ in R] + [(x, back, z) for x, z in R]
            k = len(R)
            F = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
            arch(_solid(b["id"], V, F, [(x / 20, z / 20) for x, z in [(x, 0) for x, _ in R] + list(map(tuple, R))]), b["id"], f"far_{b['id']}")
            continue
        o = _mesh(b["id"], b["corners"], [(3, 2, 1, 0)], [(0, 1), (1, 1), (1, 0), (0, 0)])
        o = arch(o, b["id"], f"exterior_{b['id']}")
        o.visible_shadow = False


def sky(S, ext, light, col_lights):
    """Poly Haven HDRI (without its sun disc) + a sun light in the same direction."""
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    nt, L = w.node_tree, w.node_tree.links
    N = nt.nodes
    N.clear()
    out, mix = N.new("ShaderNodeOutputWorld"), N.new("ShaderNodeMixShader")
    lightb, vis, lp = N.new("ShaderNodeBackground"), N.new("ShaderNodeBackground"), N.new("ShaderNodeLightPath")
    lightb.name, vis.name = "Background", "Visible"
    lightb.inputs[1].default_value = light.get("sky", 1.0)
    vis.inputs[1].default_value = light.get("visible_sky", 1.0)
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    L.new(lightb.outputs[0], mix.inputs[1])
    L.new(vis.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    h = ext.get("hdri")
    if h:
        tc, mp, im, mn = (N.new(x) for x in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexEnvironment", "ShaderNodeVectorMath"))
        im.image = bpy.data.images.load(h["route"], check_existing=True)
        # the image's sun is rotated to where the scene's one goes
        W, H = im.image.size
        px = np.empty(W * H * 4, np.float32)
        im.image.pixels.foreach_get(px)
        j, i = np.unravel_index(px.reshape(H, W, 4)[..., :3].sum(-1).argmax(), (H, W))
        ext["sun_elevation"] = math.degrees(((j + .5) / H - .5) * math.pi)
        mp.inputs["Rotation"].default_value[2] = (.5 - (i + .5) / W) * 2 * math.pi - math.radians(ext.get("sun_azimuth", -130))
        mn.operation, mn.inputs[1].default_value = "MINIMUM", (6, 6, 6)
        L.new(tc.outputs["Generated"], mp.inputs[0])
        L.new(mp.outputs[0], im.inputs[0])
        L.new(im.outputs[0], mn.inputs[0])
        L.new(mn.outputs[0], lightb.inputs[0])
        tint_ = N.new("ShaderNodeVectorMath")
        tint_.operation, tint_.inputs[1].default_value = "MULTIPLY", light.get("sky_tone", [1, 1, 1])
        L.new(mn.outputs[0], tint_.inputs[0])
        L.new(tint_.outputs[0], vis.inputs[0])
    else:
        for b in (lightb, vis):
            b.inputs[0].default_value = (.45, .65, 1, 1)
    S.world = w
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    az, the = math.radians(ext.get("sun_azimuth", -130)), math.radians(ext.get("sun_elevation", 48))
    d = Vector((math.cos(az) * math.cos(the), math.sin(az) * math.cos(the), math.sin(the)))
    sun.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    sun.data.energy, sun.data.angle, sun.data.color = 3.5 * light.get("sun", 1.0), .02, light.get("window_color", [1, .95, .88])
    if ext.get("overcast"):                         # grey sky: the sun only gives a soft, weak shadow
        sun.data.energy, sun.data.angle = sun.data.energy * .35, math.radians(40)
    col_lights.objects.link(sun)
    return lightb.inputs[1]
