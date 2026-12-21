"""Exterior templates: trees, bushes, clumps, rocks and signs. Pure geometry (no transparency), so that
Unreal receives it as is and it works with Nanite. Same convention as templates.py: centered base, Z up, meters.

Material slots: leaf0..2 (three tones of the same plant), flower, bark, interior (dark core), body.
"""
import bpy
import numpy as np


def _mesh(name, V, F, opening):
    """V (n,3), F (m,3|4): one object with a single material. Simple per-face UV so that the glTF comes out complete."""
    from templates import _mat
    V, F = np.asarray(V, float), np.asarray(F, int)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    k = F.shape[1]
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, k))
    me.update(calc_edges=True)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]][:k], float), (len(F), 1)).ravel())
    me.materials.append(_mat(opening))
    me.validate()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o["uv_list"] = 1
    o["foliage"] = 1
    return o


def _unit(v):
    """Vectors of length 1."""
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _leaves(P, D, N, length, width):
    """One leaf (rhombus folded along the vein) per point. P base, D direction, N approximate normal."""
    D = _unit(D)
    L = _unit(np.cross(D, N))
    N = np.cross(L, D)
    l, a = np.broadcast_to(length, len(P))[:, None], np.broadcast_to(width, len(P))[:, None]
    middle = P + D * l * .5 - N * a * .18
    V = np.stack([P, middle + L * a / 2 + N * a * .25, P + D * l, middle - L * a / 2 + N * a * .25], 1).reshape(-1, 3)
    return V, np.arange(len(V)).reshape(-1, 4)


def _by_tones(rng, V, F, name, tones=3, weights=None):
    """Spreads the leaves among the tones leaf0..2."""
    t = rng.choice(tones, len(F), p=weights)
    r = []
    for i in range(tones):
        f = F[t == i]
        if len(f):
            r.append(_mesh(f"{name}{i}", V[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), f"leaf{i}"))
    return r


def _branches(segs, opening="bark", sides=6):
    """Conical stretches [(a, b, ra, rb)]."""
    V, F = [], []
    q = 2 * np.pi * np.arange(sides) / sides
    for a, b, ra, rb in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = _unit(b - a)
        u = _unit(np.cross(d, [1, 0, 0] if abs(d[0]) < .8 else [0, 1, 0]))
        w = np.cross(d, u)
        c = np.cos(q)[:, None] * u + np.sin(q)[:, None] * w
        n = len(V) * sides * 2
        V.append(np.concatenate([a + c * ra, b + c * rb]))
        F += [(n + i, n + (i + 1) % sides, n + sides + (i + 1) % sides, n + sides + i) for i in range(sides)]
    return _mesh("branches", np.concatenate(V), F, opening)


def _core(w, d, h, scale=.8, square=2.0):
    """Dark interior of the bush: covers the gaps between leaves without spending geometry."""
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 21)[:-1], np.linspace(0, np.pi / 2, 7))
    p = np.stack([np.cos(th) * np.cos(ph), np.sin(th) * np.cos(ph), np.sin(ph)], -1)
    p = np.sign(p) * np.abs(p) ** (2 / square)
    V = (p * np.array([w / 2, d / 2, h]) * scale).reshape(-1, 3)
    F = [(i * 20 + j, i * 20 + (j + 1) % 20, (i + 1) * 20 + (j + 1) % 20, (i + 1) * 20 + j) for i in range(6) for j in range(20)]
    return _mesh("core", V, F, "interior")


def _dome(rng, n, w, d, h, square=2.0, lumps=.12):
    """Points and normals spread over a half ellipse (square > 2: more square, like a hedge), with lumps."""
    u = _unit(rng.normal(size=(n, 3)))
    u[:, 2] = np.abs(u[:, 2])
    s = np.sign(u) * np.abs(u) ** (2 / square)
    c = _unit(rng.normal(size=(14, 3)) * [1, 1, .7] + [0, 0, .3])
    r = 1 - lumps + 2 * lumps * np.clip((u @ c.T).max(1) * 4 - 3, 0, 1)
    r *= 1 - .22 * rng.random(n) ** 2
    e = np.array([w / 2, d / 2, h])
    return s * e * r[:, None], _unit(u / e * e.max())


def bush(w, d, h, p):
    """Leafy bush: round, hedge (tall square) or flowering (flower = fraction of leaves that are flowers)."""
    rng = np.random.default_rng(p.get("seed", 0))
    sq, flower = p.get("square", 2.2), float(p.get("flower", 0))
    area = 2 * np.pi * ((w * d / 4) ** 1.6 / 3 + (w * h / 2) ** 1.6 / 3 + (d * h / 2) ** 1.6 / 3) ** (1 / 1.6)
    leaf = float(np.clip(p.get("leaf", .05), .02, .2))
    n = int(np.clip(area / leaf ** 2 * 5, 900, p.get("max_leaves", 8000)))
    leaf = max(leaf, (area * 4.2 / n) ** .5)                # fewer, bigger leaves: it always covers
    P, N = _dome(rng, n, w * .92, d * .92, h * .93, sq, .22 if sq < 3 else .1)
    D = _unit(N * .7 + rng.normal(size=(n, 3)) * .55 + [0, 0, .35])
    V, F = _leaves(P, D, _unit(N + rng.normal(size=(n, 3)) * .5), leaf * rng.uniform(.8, 1.5, n), leaf * rng.uniform(.5, .8, n))
    res = [_core(w, d, h, .74 if sq < 3 else .84, sq)]
    es = rng.random(n) < flower * np.clip(.4 + 1.2 * P[:, 2] / h, 0, 1.3)
    res += _by_tones(rng, V, F[~es], "leaves", weights=[.3, .45, .25])
    if es.any():
        f = F[es]
        res.append(_mesh("flores", V[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), "flower"))
    return res


def clump(w, d, h, p):
    """Clump of long leaves (grasses, agapanthus) or thin spikes (lavender: tips in 'flower')."""
    rng = np.random.default_rng(p.get("seed", 0))
    lav = bool(p.get("spikes"))
    n = int(p.get("leaves", 3200 if lav else 520))
    a = rng.uniform(0, 2 * np.pi, n)
    if lav:                                                 # grows out of a dense dome
        B, N = _dome(rng, n, w * .8, d * .8, h * .68, 2.2)
        D = _unit(N * .8 + [0, 0, .75] + rng.normal(size=(n, 3)) * .2)
        length, width, curve = h * rng.uniform(.14, .32, n), np.full(n, max(.006, h * .013)), .10
    else:
        r = rng.random(n) ** .6
        B = np.stack([np.cos(a) * r * w * .16, np.sin(a) * r * d * .16, np.zeros(n)], 1)
        inc = .15 + .85 * r
        D = np.stack([np.cos(a) * np.sin(inc) * w / h * .9, np.sin(a) * np.sin(inc) * d / h * .9, np.cos(inc * .8)], 1)
        D = _unit(D + rng.normal(size=(n, 3)) * .08)
        length, width, curve = np.hypot(h, r * w / 2) * rng.uniform(.8, 1.1, n), np.full(n, max(.012, h * .035)), .45
    L = _unit(np.cross(D, [0, 0, 1]) + rng.normal(size=(n, 3)) * .25)
    t = np.linspace(0, 1, 5)
    row = [B + D * (length * s)[:, None] - np.array([0, 0, 1]) * (curve * length * s * s * (1 - np.abs(D[:, 2]) * .6))[:, None] for s in t]
    anc = [width * x for x in (.7, 1.0, .9, .55, .06)]
    for f in row:
        f[:, 2] = np.maximum(f[:, 2], .003)
    V = np.stack([x for f, g in zip(row, anc) for x in (f - L * g[:, None] / 2, f + L * g[:, None] / 2)], 1)
    # normalize to the requested height
    V[..., 2] *= h / max(V[..., 2].max(), 1e-3)
    for i, m in enumerate((w, d)):
        V[..., i] *= m / max(np.percentile(np.abs(V[..., i]), 98) * 2, 1e-3)
    F = np.array([[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(4)])
    Vt, res = V.reshape(-1, 3), []
    tone = rng.choice(3, n, p=[.3, .45, .25])
    tip = lav and float(p.get("flower", .5)) > 0
    flower = rng.random(n) < p.get("flower", .5) if tip else np.zeros(n, bool)
    for i in range(3):
        k = np.where(tone == i)[0]
        f = (F[None] + 10 * k[:, None, None])
        f = np.concatenate([f[~flower[k]].reshape(-1, 4), f[flower[k]][:, :2].reshape(-1, 4)])
        if len(f):
            res.append(_mesh(f"leaves{i}", Vt[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), f"leaf{i}"))
    if flower.any():
        f = (F[None, 2:] + 10 * np.where(flower)[0][:, None, None]).reshape(-1, 4)
        res.append(_mesh("flores", Vt[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), "flower"))
    if lav:
        res.append(_core(w * .8, d * .8, h * .66, .9, 2.2))
    return res


def conifer(w, d, h, p):
    """Fir or spruce: whorls of drooping branches, each with twigs covered in needles."""
    rng = np.random.default_rng(p.get("seed", 0))
    R, z0 = (w + d) / 4, h * p.get("trunk", .04)
    segs = [((0, 0, 0), (0, 0, h * .97), max(.05, h * .014), .008)]
    PP, DD, NN, LL = [], [], [], []
    z = z0
    while z < h * .985:
        t = (z - z0) / (h - z0)
        L0 = R * (1 - t) ** 1.05 * (.78 + .22 * min(1, t * 12))
        m = int(rng.integers(6, 9)) if t < .85 else 4
        phase = rng.uniform(0, 6.28)
        for k in range(m):
            L = max(L0 * rng.uniform(.72, 1.12), .06)
            a = phase + 2 * np.pi * (k + rng.uniform(-.25, .25)) / m
            u = np.array([np.cos(a), np.sin(a), 0.0])
            drop = -.30 + .75 * t                           # low ones droop, high ones point to the sky
            n = max(4, int(L / .085))
            s = np.linspace(.06, 1, n)
            c = np.outer(s, u) * L
            c[:, 2] = z + L * (drop * s + .22 * s ** 2.5)
            c[:, 2] = np.maximum(c[:, 2], .06)
            segs += [(c[i], c[min(i + n // 2, n - 1)], .016 * L * (1 - s[i]) + .004, .016 * L * (1 - s[min(i + n // 2, n - 1)]) + .003) for i in (0, n // 2)]
            lat = np.cross(u, [0, 0, 1.0])
            for side in (-1, 1, 0):
                ln = (.36 * L * (1 - s * .72) + .07) * rng.uniform(.75, 1.2, n) if side else np.full(n, .16)
                d1 = _unit(u * (.75 if side else .9) + lat * side * .85 + rng.normal(size=(n, 3)) * .12 + [0, 0, -.16 if side else .35])
                q = max(1, int(np.ceil(ln.max() / .16)))
                for j in range(q):                            # each twig, several chained needle scales
                    v = ln > j * .16
                    if not v.any():
                        break
                    PP.append(c[v] + d1[v] * j * .15 + rng.normal(size=(v.sum(), 3)) * .012)
                    DD.append(d1[v] + [0, 0, -.12 * j])
                    NN.append(np.tile([0, 0, 1.0], (v.sum(), 1)) + rng.normal(size=(v.sum(), 3)) * .7)
                    LL.append(np.full(v.sum(), .235))
        z += h * (.026 - .010 * t)
    PP, DD, NN, LL = (np.concatenate(x) for x in (PP, DD, NN, LL))
    cap = int(p.get("max_leaves", 42000))
    if len(PP) > cap:
        k = rng.choice(len(PP), cap, replace=False)
        PP, DD, NN, LL = PP[k], DD[k], NN[k], LL[k] * 1.15
    r = 3                                                   # each twig, a fan of thin needles
    PP, NN, LL = (np.repeat(x, r, 0) for x in (PP, NN, LL))
    DD = _unit(np.repeat(_unit(DD), r, 0) + rng.normal(size=PP.shape) * .42)
    V, F = _leaves(PP, DD, _unit(NN), LL * rng.uniform(.55, .95, len(PP)), .026)
    return _by_tones(rng, V, F, "needle", weights=[.38, .42, .2]) + [_branches(segs)]


def tree(w, d, h, p):
    """Broadleaf tree: branches that fork inside an ellipsoidal crown and leaves at the tips."""
    rng = np.random.default_rng(p.get("seed", 0))
    dens = float(np.clip(p.get("density", .6), .05, 1))
    z0 = h * p.get("trunk", .3)
    cen, rad = np.array([0, 0, (z0 + h) / 2]), np.array([w / 2, d / 2, (h - z0) / 2])
    # simple colonization: crown points joined to the nearest node growing from the trunk
    n = 420
    q = _unit(rng.normal(size=(n, 3))) * rng.random((n, 1)) ** (1 / 2.4)
    q = cen + q * rad
    tr = [np.array([0, 0, z]) + np.append(rng.normal(size=2) * .012 * h * (z / h), 0) for z in np.linspace(0, z0 + (h - z0) * .55, 9)]
    nod, pad = list(tr), [-1] + list(range(8))
    for c in q[np.argsort(np.linalg.norm((q - [0, 0, z0]) / rad, axis=1))]:
        N = np.array(nod)
        dist = np.linalg.norm(N - c, axis=1) + .35 * np.maximum(0, N[:, 2] - c[2]) + (np.arange(len(N)) < 4) * h
        i = int(dist.argmin())
        steps = max(1, int(dist[i] / (h * .07)))
        for k in range(1, steps + 1):
            x = N[i] + (c - N[i]) * k / steps + rng.normal(size=3) * h * .004
            nod.append(x)
            pad.append(i if k == 1 else len(nod) - 2)
    N, pad = np.array(nod), np.array(pad)
    weight = np.ones(len(N))
    for i in range(len(N) - 1, 0, -1):
        weight[pad[i]] += weight[i]
    r0 = max(.04, h * .018)
    r = np.maximum(r0 * (weight / weight[0]) ** .48, .004)
    segs = [(N[pad[i]], N[i], r[pad[i]] if weight[pad[i]] < 2.5 * weight[i] else r[i] * 1.15, r[i]) for i in range(1, len(N))]
    leaves = np.setdiff1d(np.arange(len(N)), pad)
    m = int(np.clip(26000 * dens, 800, p.get("max_leaves", 26000)))
    b = N[rng.choice(leaves, m)] + rng.normal(size=(m, 3)) * h * .032
    leaf = float(np.clip(h * .018, .045, .12))
    V, F = _leaves(b, rng.normal(size=(m, 3)) + [0, 0, -.2], _unit(rng.normal(size=(m, 3)) + [0, 0, .8]), leaf * rng.uniform(.8, 1.5, m), leaf * .7)
    return _by_tones(rng, V, F, "leaves", weights=[.3, .4, .3]) + [_branches(segs)]


def rock(w, d, h, p):
    """Stone block: sphere cut by random planes, with worn edges."""
    import bmesh
    from templates import _obj
    rng = np.random.default_rng(p.get("seed", 0))
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1)
    V = np.array([v.co[:] for v in bm.verts])
    V /= np.abs(V).max(1, keepdims=True) ** .85               # between sphere and cube
    for n, c in zip(_unit(rng.normal(size=(16, 3))), rng.uniform(.86, 1.2, 16)):
        e = V @ n - c
        V -= np.outer(np.where(e > 0, e * .88, 0), n)
    f = rng.normal(size=(6, 3)) * 2.2
    V *= 1 + .022 * np.sin(V @ f.T + rng.uniform(0, 6, 6)).sum(1, keepdims=True) / 2
    lo, hi = V.min(0), V.max(0)
    V = ((V - lo) / (hi - lo) - [.5, .5, .08]) * [w, d, h / .92]
    for v, c in zip(bm.verts, V):
        v.co = c
    return [_obj(bm, "body")]


def signal(w, d, h, p):
    """Post with a plate."""
    import templates as pl
    r = max(.02, min(.04, h * .015))
    a = min(h * .35, max(w, .25) * 1.3)
    return [pl.cylinder(0, 0, 0, h, r, "metal", seg=16), pl.box(-w / 2, w / 2, -r - .012, -r, h - a, h, "body", .002)]


def slabs(w, d, h, p):
    """Flat pieces with an irregular outline (p['outlines']: [[x, y]...] relative to the origin, z of each one in p['z'])."""
    import templates as pl
    return [pl.slab([tuple(q) for q in c], z - .05, z + h, "body", .008) for c, z in zip(p["outlines"], p["z"])]


TEMPLATES = {f.__name__: f for f in (bush, clump, conifer, tree, rock, signal, slabs)}
