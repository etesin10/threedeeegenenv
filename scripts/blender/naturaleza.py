"""Plantillas de exterior: arboles, arbustos, matas, rocas y senales. Geometria pura (sin transparencias), para que
Unreal la reciba tal cual y sirva para Nanite. Misma convencion que plantillas.py: base centrada, Z arriba, metros.

Huecos de material: hoja0..2 (tres tonos de la misma planta), flor, corteza, interior (nucleo oscuro), cuerpo.
"""
import math

import bpy
import numpy as np


def _malla(nombre, V, F, hueco):
    """V (n,3), F (m,3|4): un objeto con un solo material. UV simple por cara para que el glTF salga completo."""
    from plantillas import _mat
    V, F = np.asarray(V, float), np.asarray(F, int)
    me = bpy.data.meshes.new(nombre)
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
    me.materials.append(_mat(hueco))
    me.validate()
    o = bpy.data.objects.new(nombre, me)
    bpy.context.scene.collection.objects.link(o)
    o["uv_lista"] = 1
    o["follaje"] = 1
    return o


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _hojas(P, D, N, largo, ancho):
    """Una hoja (rombo doblado por el nervio) por punto. P base, D direccion, N normal aproximada."""
    D = _unit(D)
    L = _unit(np.cross(D, N))
    N = np.cross(L, D)
    l, a = np.broadcast_to(largo, len(P))[:, None], np.broadcast_to(ancho, len(P))[:, None]
    medio = P + D * l * .5 - N * a * .18
    V = np.stack([P, medio + L * a / 2 + N * a * .25, P + D * l, medio - L * a / 2 + N * a * .25], 1).reshape(-1, 3)
    return V, np.arange(len(V)).reshape(-1, 4)


def _por_tonos(rng, V, F, nombre, tonos=3, pesos=None):
    """Reparte las hojas entre los tonos hoja0..2."""
    t = rng.choice(tonos, len(F), p=pesos)
    r = []
    for i in range(tonos):
        f = F[t == i]
        if len(f):
            r.append(_malla(f"{nombre}{i}", V[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), f"hoja{i}"))
    return r


def _ramas(segs, hueco="corteza", lados=6):
    """Tramos conicos [(a, b, ra, rb)]."""
    V, F = [], []
    q = 2 * np.pi * np.arange(lados) / lados
    for a, b, ra, rb in segs:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = _unit(b - a)
        u = _unit(np.cross(d, [1, 0, 0] if abs(d[0]) < .8 else [0, 1, 0]))
        w = np.cross(d, u)
        c = np.cos(q)[:, None] * u + np.sin(q)[:, None] * w
        n = len(V) * lados * 2
        V.append(np.concatenate([a + c * ra, b + c * rb]))
        F += [(n + i, n + (i + 1) % lados, n + lados + (i + 1) % lados, n + lados + i) for i in range(lados)]
    return _malla("ramas", np.concatenate(V), F, hueco)


def _nucleo(w, d, h, escala=.8, cuadrado=2.0):
    """Interior oscuro del arbusto: tapa los huecos entre hojas sin gastar geometria."""
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, 21)[:-1], np.linspace(0, np.pi / 2, 7))
    p = np.stack([np.cos(th) * np.cos(ph), np.sin(th) * np.cos(ph), np.sin(ph)], -1)
    p = np.sign(p) * np.abs(p) ** (2 / cuadrado)
    V = (p * np.array([w / 2, d / 2, h]) * escala).reshape(-1, 3)
    F = [(i * 20 + j, i * 20 + (j + 1) % 20, (i + 1) * 20 + (j + 1) % 20, (i + 1) * 20 + j) for i in range(6) for j in range(20)]
    return _malla("nucleo", V, F, "interior")


def _cupula(rng, n, w, d, h, cuadrado=2.0, bultos=.12):
    """Puntos y normales repartidos por una media elipse (cuadrado > 2: mas cuadrada, como un seto), con bultos."""
    u = _unit(rng.normal(size=(n, 3)))
    u[:, 2] = np.abs(u[:, 2])
    s = np.sign(u) * np.abs(u) ** (2 / cuadrado)
    c = _unit(rng.normal(size=(14, 3)) * [1, 1, .7] + [0, 0, .3])
    r = 1 - bultos + 2 * bultos * np.clip((u @ c.T).max(1) * 4 - 3, 0, 1)
    r *= 1 - .22 * rng.random(n) ** 2
    e = np.array([w / 2, d / 2, h])
    return s * e * r[:, None], _unit(u / e * e.max())


def arbusto(w, d, h, p):
    """Arbusto de hoja: redondo, seto (cuadrado alto) o en flor (flor = fraccion de hojas que son flor)."""
    rng = np.random.default_rng(p.get("semilla", 0))
    sq, flor = p.get("cuadrado", 2.2), float(p.get("flor", 0))
    area = 2 * np.pi * ((w * d / 4) ** 1.6 / 3 + (w * h / 2) ** 1.6 / 3 + (d * h / 2) ** 1.6 / 3) ** (1 / 1.6)
    hoja = float(np.clip(p.get("hoja", .05), .02, .2))
    n = int(np.clip(area / hoja ** 2 * 5, 900, p.get("max_hojas", 8000)))
    hoja = max(hoja, (area * 4.2 / n) ** .5)                # menos hojas, mas grandes: siempre cubre
    P, N = _cupula(rng, n, w * .92, d * .92, h * .93, sq, .22 if sq < 3 else .1)
    D = _unit(N * .7 + rng.normal(size=(n, 3)) * .55 + [0, 0, .35])
    V, F = _hojas(P, D, _unit(N + rng.normal(size=(n, 3)) * .5), hoja * rng.uniform(.8, 1.5, n), hoja * rng.uniform(.5, .8, n))
    res = [_nucleo(w, d, h, .74 if sq < 3 else .84, sq)]
    es = rng.random(n) < flor * np.clip(.4 + 1.2 * P[:, 2] / h, 0, 1.3)
    res += _por_tonos(rng, V, F[~es], "hojas", pesos=[.3, .45, .25])
    if es.any():
        f = F[es]
        res.append(_malla("flores", V[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), "flor"))
    return res


def mata(w, d, h, p):
    """Mata de hojas largas (gramineas, agapantos) o espigas finas (lavanda: puntas en 'flor')."""
    rng = np.random.default_rng(p.get("semilla", 0))
    lav = bool(p.get("espigas"))
    n = int(p.get("hojas", 3200 if lav else 520))
    a = rng.uniform(0, 2 * np.pi, n)
    if lav:                                                 # sale de una cupula tupida
        B, N = _cupula(rng, n, w * .8, d * .8, h * .68, 2.2)
        D = _unit(N * .8 + [0, 0, .75] + rng.normal(size=(n, 3)) * .2)
        largo, ancho, curva = h * rng.uniform(.14, .32, n), np.full(n, max(.006, h * .013)), .10
    else:
        r = rng.random(n) ** .6
        B = np.stack([np.cos(a) * r * w * .16, np.sin(a) * r * d * .16, np.zeros(n)], 1)
        inc = .15 + .85 * r
        D = np.stack([np.cos(a) * np.sin(inc) * w / h * .9, np.sin(a) * np.sin(inc) * d / h * .9, np.cos(inc * .8)], 1)
        D = _unit(D + rng.normal(size=(n, 3)) * .08)
        largo, ancho, curva = np.hypot(h, r * w / 2) * rng.uniform(.8, 1.1, n), np.full(n, max(.012, h * .035)), .45
    L = _unit(np.cross(D, [0, 0, 1]) + rng.normal(size=(n, 3)) * .25)
    t = np.linspace(0, 1, 5)
    fila = [B + D * (largo * s)[:, None] - np.array([0, 0, 1]) * (curva * largo * s * s * (1 - np.abs(D[:, 2]) * .6))[:, None] for s in t]
    anc = [ancho * x for x in (.7, 1.0, .9, .55, .06)]
    for f in fila:
        f[:, 2] = np.maximum(f[:, 2], .003)
    V = np.stack([x for f, g in zip(fila, anc) for x in (f - L * g[:, None] / 2, f + L * g[:, None] / 2)], 1)
    # normalizar a la altura pedida
    V[..., 2] *= h / max(V[..., 2].max(), 1e-3)
    for i, m in enumerate((w, d)):
        V[..., i] *= m / max(np.percentile(np.abs(V[..., i]), 98) * 2, 1e-3)
    F = np.array([[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(4)])
    Vt, res = V.reshape(-1, 3), []
    tono = rng.choice(3, n, p=[.3, .45, .25])
    punta = lav and float(p.get("flor", .5)) > 0
    flor = rng.random(n) < p.get("flor", .5) if punta else np.zeros(n, bool)
    for i in range(3):
        k = np.where(tono == i)[0]
        f = (F[None] + 10 * k[:, None, None])
        f = np.concatenate([f[~flor[k]].reshape(-1, 4), f[flor[k]][:, :2].reshape(-1, 4)])
        if len(f):
            res.append(_malla(f"hojas{i}", Vt[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), f"hoja{i}"))
    if flor.any():
        f = (F[None, 2:] + 10 * np.where(flor)[0][:, None, None]).reshape(-1, 4)
        res.append(_malla("flores", Vt[f].reshape(-1, 3), np.arange(f.size).reshape(f.shape), "flor"))
    if lav:
        res.append(_nucleo(w * .8, d * .8, h * .66, .9, 2.2))
    return res


def conifera(w, d, h, p):
    """Abeto o picea: verticilos de ramas caidas, cada una con ramillas cubiertas de acicula."""
    rng = np.random.default_rng(p.get("semilla", 0))
    R, z0 = (w + d) / 4, h * p.get("tronco", .04)
    segs = [((0, 0, 0), (0, 0, h * .97), max(.05, h * .014), .008)]
    PP, DD, NN, LL = [], [], [], []
    z, nivel = z0, 0
    while z < h * .985:
        t = (z - z0) / (h - z0)
        L0 = R * (1 - t) ** 1.05 * (.78 + .22 * min(1, t * 12))
        m = int(rng.integers(6, 9)) if t < .85 else 4
        fase = rng.uniform(0, 6.28)
        for k in range(m):
            L = max(L0 * rng.uniform(.72, 1.12), .06)
            a = fase + 2 * np.pi * (k + rng.uniform(-.25, .25)) / m
            u = np.array([np.cos(a), np.sin(a), 0.0])
            caida = -.30 + .75 * t                           # abajo caen, arriba apuntan al cielo
            n = max(4, int(L / .085))
            s = np.linspace(.06, 1, n)
            c = np.outer(s, u) * L
            c[:, 2] = z + L * (caida * s + .22 * s ** 2.5)
            c[:, 2] = np.maximum(c[:, 2], .06)
            segs += [(c[i], c[min(i + n // 2, n - 1)], .016 * L * (1 - s[i]) + .004, .016 * L * (1 - s[min(i + n // 2, n - 1)]) + .003) for i in (0, n // 2)]
            lat = np.cross(u, [0, 0, 1.0])
            for lado in (-1, 1, 0):
                ln = (.36 * L * (1 - s * .72) + .07) * rng.uniform(.75, 1.2, n) if lado else np.full(n, .16)
                d1 = _unit(u * (.75 if lado else .9) + lat * lado * .85 + rng.normal(size=(n, 3)) * .12 + [0, 0, -.16 if lado else .35])
                q = max(1, int(np.ceil(ln.max() / .16)))
                for j in range(q):                            # cada ramilla, varias escamas de acicula encadenadas
                    v = ln > j * .16
                    if not v.any():
                        break
                    PP.append(c[v] + d1[v] * j * .15 + rng.normal(size=(v.sum(), 3)) * .012)
                    DD.append(d1[v] + [0, 0, -.12 * j])
                    NN.append(np.tile([0, 0, 1.0], (v.sum(), 1)) + rng.normal(size=(v.sum(), 3)) * .7)
                    LL.append(np.full(v.sum(), .235))
        nivel += 1
        z += h * (.026 - .010 * t)
    PP, DD, NN, LL = (np.concatenate(x) for x in (PP, DD, NN, LL))
    tope = int(p.get("max_hojas", 42000))
    if len(PP) > tope:
        k = rng.choice(len(PP), tope, replace=False)
        PP, DD, NN, LL = PP[k], DD[k], NN[k], LL[k] * 1.15
    r = 3                                                   # cada ramilla, un abanico de agujas finas
    PP, NN, LL = (np.repeat(x, r, 0) for x in (PP, NN, LL))
    DD = _unit(np.repeat(_unit(DD), r, 0) + rng.normal(size=PP.shape) * .42)
    V, F = _hojas(PP, DD, _unit(NN), LL * rng.uniform(.55, .95, len(PP)), .026)
    return _por_tonos(rng, V, F, "acicula", pesos=[.38, .42, .2]) + [_ramas(segs)]


def arbol(w, d, h, p):
    """Arbol de hoja ancha: ramas que se bifurcan dentro de una copa elipsoidal y hojas en las puntas."""
    rng = np.random.default_rng(p.get("semilla", 0))
    dens = float(np.clip(p.get("densidad", .6), .05, 1))
    z0 = h * p.get("tronco", .3)
    cen, rad = np.array([0, 0, (z0 + h) / 2]), np.array([w / 2, d / 2, (h - z0) / 2])
    # colonizacion sencilla: puntos de la copa unidos al nodo mas cercano que crece desde el tronco
    n = 420
    q = _unit(rng.normal(size=(n, 3))) * rng.random((n, 1)) ** (1 / 2.4)
    q = cen + q * rad
    tr = [np.array([0, 0, z]) + np.append(rng.normal(size=2) * .012 * h * (z / h), 0) for z in np.linspace(0, z0 + (h - z0) * .55, 9)]
    nod, pad = list(tr), [-1] + list(range(8))
    for c in q[np.argsort(np.linalg.norm((q - [0, 0, z0]) / rad, axis=1))]:
        N = np.array(nod)
        dist = np.linalg.norm(N - c, axis=1) + .35 * np.maximum(0, N[:, 2] - c[2]) + (np.arange(len(N)) < 4) * h
        i = int(dist.argmin())
        pasos = max(1, int(dist[i] / (h * .07)))
        for k in range(1, pasos + 1):
            x = N[i] + (c - N[i]) * k / pasos + rng.normal(size=3) * h * .004
            nod.append(x)
            pad.append(i if k == 1 else len(nod) - 2)
    N, pad = np.array(nod), np.array(pad)
    peso = np.ones(len(N))
    for i in range(len(N) - 1, 0, -1):
        peso[pad[i]] += peso[i]
    r0 = max(.04, h * .018)
    r = np.maximum(r0 * (peso / peso[0]) ** .48, .004)
    segs = [(N[pad[i]], N[i], r[pad[i]] if peso[pad[i]] < 2.5 * peso[i] else r[i] * 1.15, r[i]) for i in range(1, len(N))]
    hojas = np.setdiff1d(np.arange(len(N)), pad)
    m = int(np.clip(26000 * dens, 800, p.get("max_hojas", 26000)))
    b = N[rng.choice(hojas, m)] + rng.normal(size=(m, 3)) * h * .032
    hoja = float(np.clip(h * .018, .045, .12))
    V, F = _hojas(b, rng.normal(size=(m, 3)) + [0, 0, -.2], _unit(rng.normal(size=(m, 3)) + [0, 0, .8]), hoja * rng.uniform(.8, 1.5, m), hoja * .7)
    return _por_tonos(rng, V, F, "hojas", pesos=[.3, .4, .3]) + [_ramas(segs)]


def roca(w, d, h, p):
    """Bloque de piedra: esfera recortada por planos al azar, con aristas gastadas."""
    import bmesh
    from plantillas import _obj
    rng = np.random.default_rng(p.get("semilla", 0))
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1)
    V = np.array([v.co[:] for v in bm.verts])
    V /= np.abs(V).max(1, keepdims=True) ** .85               # entre esfera y cubo
    for n, c in zip(_unit(rng.normal(size=(16, 3))), rng.uniform(.86, 1.2, 16)):
        e = V @ n - c
        V -= np.outer(np.where(e > 0, e * .88, 0), n)
    f = rng.normal(size=(6, 3)) * 2.2
    V *= 1 + .022 * np.sin(V @ f.T + rng.uniform(0, 6, 6)).sum(1, keepdims=True) / 2
    lo, hi = V.min(0), V.max(0)
    V = ((V - lo) / (hi - lo) - [.5, .5, .08]) * [w, d, h / .92]
    for v, c in zip(bm.verts, V):
        v.co = c
    return [_obj(bm, "cuerpo")]


def senal(w, d, h, p):
    """Poste con placa."""
    import plantillas as pl
    r = max(.02, min(.04, h * .015))
    a = min(h * .35, max(w, .25) * 1.3)
    return [pl.cilindro(0, 0, 0, h, r, "metal", seg=16), pl.caja(-w / 2, w / 2, -r - .012, -r, h - a, h, "cuerpo", .002)]


def losas(w, d, h, p):
    """Piezas planas de contorno irregular (p['contornos']: [[x, y]...] respecto al origen, z de cada una en p['z'])."""
    import plantillas as pl
    return [pl.losa([tuple(q) for q in c], z - .05, z + h, "cuerpo", .008) for c, z in zip(p["contornos"], p["z"])]


PLANTILLAS = {f.__name__: f for f in (arbusto, mata, conifera, arbol, roca, senal, losas)}
