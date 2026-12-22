"""Terrain, buildings, path and sky of exterior scenes. Used by assemble_scene.py."""
import math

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


def bridges(E, arch):
    """Bridges measured from the photo: deck, girder, railings with cables, and piers."""
    for b in E["exterior"].get("bridges", []):
        A, IN = np.array(b["axis"]), np.array(b["inward"])
        P, deck, bottom, w, R = A[:, :2], A[:, 2], A[:, 3], b["width"], b["rail"]
        tan = np.gradient(P, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]

        def rows(sec):
            return [[(*(P[i] + s * IN[i]), z) for s, z in sec(i)] for i in range(len(P))]
        label = b["id"]
        arch(_sweep(f"{label}_deck", rows(lambda i: [(0, deck[i] - .25), (w, deck[i] - .25), (w, deck[i]), (0, deck[i])])), f"{label}_deck", "bridge_deck")
        arch(_sweep(f"{label}_girder", rows(lambda i: [(-.06, bottom[i]), (w + .06, bottom[i]), (w + .06, deck[i] - .25), (-.06, deck[i] - .25)])),
             f"{label}_girder", "bridge_fascia")
        for side, s0 in (("near", .05), ("far", w - .05)):
            arch(_sweep(f"{label}_rail", rows(lambda i: [(s0 - .035, deck[i] + R - .06), (s0 + .035, deck[i] + R - .06), (s0 + .035, deck[i] + R),
                                                       (s0 - .035, deck[i] + R)])), f"{label}_rail_{side}", "bridge_rail")
            for k in range(6):
                h = .14 + k * (R - .24) / 5
                arch(_sweep(f"{label}_cable", rows(lambda i: [(s0 - .006, deck[i] + h), (s0 + .006, deck[i] + h), (s0 + .006, deck[i] + h + .012),
                                                            (s0 - .006, deck[i] + h + .012)])), f"{label}_cable_{side}{k}", "bridge_rail")
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            posts = []
            for L in np.arange(.5, arc[-1], 1.8):
                i = min(int(np.searchsorted(arc, L)), len(P) - 1)
                posts.append((P[i] + s0 * IN[i], tan[i], (.03, .03), deck[i], deck[i] + R))
            arch(_boxes(f"{label}_posts", posts), f"{label}_posts_{side}", "bridge_rail")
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
        if V:
            arch(_solid(f"{label}_piers", V, F), f"{label}_piers", "bridge_pier")
            arch(_boxes(f"{label}_caps", caps), f"{label}_caps", "bridge_pier")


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
