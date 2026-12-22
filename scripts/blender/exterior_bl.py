"""Terreno, edificios, sendero y cielo de las escenas de exterior. Lo usa montar_escena.py."""
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

import plantillas as pl

PLANTA = 3.3                # altura entre forjados


def suave(a, r):
    """Media movil repetida (Blender no trae scipy)."""
    for _ in range(2):
        for eje in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if i == eje else (0, 0) for i in (0, 1)], mode="edge"), eje)
            n = a.shape[eje]
            a = (np.take(c, range(2 * r + 1, 2 * r + 1 + n), eje) - np.take(c, range(n), eje)) / (2 * r + 1)
    return a


def _malla(nombre, V, F, uv=None):
    """Objeto nuevo a partir de vertices y caras. `uv`, si se da, es una coordenada por vertice."""
    me = bpy.data.meshes.new(nombre)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F])
    if uv is not None:
        l = me.uv_layers.new(name="UVMap")
        idx = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", idx)
        l.data.foreach_set("uv", np.asarray(uv, float)[idx].ravel())
    o = bpy.data.objects.new(nombre, me)
    bpy.context.scene.collection.objects.link(o)
    if uv is not None:
        o["uv_lista"] = 1
    return o


def terreno(E, arq, mats, cajas):
    """Un objeto por clase de suelo, cosidos por los mismos vertices."""
    T = E["exterior"]["terreno"]
    X, Y, C = np.array(T["x"]), np.array(T["y"]), np.array(T["clase"])
    pf = np.array(T["perfil"])
    alza = np.zeros((len(X), len(Y)))
    a = np.array(T["alza"])
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):           # el bordillo levanta sus cuatro esquinas
        alza[i:i + a.shape[0], j:j + a.shape[1]] = np.maximum(alza[i:i + a.shape[0], j:j + a.shape[1]], a)
    GX, GY = np.meshgrid(X, Y, indexing="ij")
    Z = np.interp(GY, pf[:, 0], pf[:, 1]) + alza
    rng = np.random.default_rng(0)
    tierra = np.zeros_like(Z)
    for k, n in enumerate(T["clases"]):                     # la tierra y el cesped no son planos del todo
        if n in ("tierra", "cesped"):
            m = np.zeros_like(Z)
            m[:-1, :-1] = C == k
            tierra += m * (.05 if n == "tierra" else .025)
    Z += suave(rng.normal(size=Z.shape), 3) * 3 * suave(tierra, 2) * np.clip(1.2 - GY / 25, 0, 1)
    V = np.stack([GX, GY, Z], -1).reshape(-1, 3)
    ny = len(Y)
    I = np.arange(len(X) - 1)[:, None] * ny + np.arange(ny - 1)[None]
    F = np.stack([I, I + ny, I + ny + 1, I + 1], -1)
    for k, n in enumerate(T["clases"]):
        f = F[C == k]
        if not len(f):
            continue
        esc = (mats.get(n) or {}).get("escala_m", 2.0)
        partes = [(n, f)]
        if (mats.get(n) or {}).get("uv_camara"):            # textura de la foto: solo donde la camara ve el suelo
            visto = _en_foto(E, V)
            dentro = visto[f].all(1)
            partes = [(n, f[dentro]), (f"{n}_fuera_foto" if f"{n}_fuera_foto" in mats else n, f[~dentro])]
        for mat, f in partes:
            if not len(f):
                continue
            us, inv = np.unique(f, return_inverse=True)
            uv = _uv_camara(E, V[us]) if mat == n and (mats.get(n) or {}).get("uv_camara") else V[us][:, :2] / (mats.get(mat) or {}).get("escala_m", esc)
            o = _malla(f"suelo_{mat}", V[us], inv.reshape(-1, 4), uv)
            for p in o.data.polygons:
                p.use_smooth = True
            arq(o, f"suelo_{mat}", mat)
    for i, l in enumerate(E["exterior"]["losas"]):
        c = [tuple(q) for q in l["contorno"]]
        arq(pl.losa(c, l["z"] - .04, l["z"] + .035, "losa", .008), f"losa_{i}", "losa")


def _en_foto(E, P, margen=.02):
    """Puntos que ve la camara de la foto: delante de ella y dentro del encuadre."""
    R, t = np.array(E["marco"]["R"]), np.array(E["marco"]["t"])
    c = (P - t) @ R
    z = np.maximum(c[:, 2], 1e-3)
    u, v = c[:, 0] / z * E["f"] / E["W"] + .5, c[:, 1] / z * E["f"] / E["H"] + .5
    return (c[:, 2] > .5) & (u > -margen) & (u < 1 + margen) & (v > -margen) & (v < 1 + margen)


def _uv_camara(E, P):
    """Puntos del mundo -> UV de la foto de referencia (como geometria.proyectar, con v hacia arriba)."""
    R, t = np.array(E["marco"]["R"]), np.array(E["marco"]["t"])
    c = (P - t) @ R
    z = np.maximum(c[:, 2], 1e-3)
    u = c[:, 0] / z * E["f"] / E["W"] + .5
    v = c[:, 1] / z * E["f"] / E["H"] + .5
    uv = np.column_stack([u, 1 - v])
    return 1 - np.abs(np.mod(uv, 2) - 1)                   # fuera de la foto, en espejo: estirar los pixeles del borde queda peor


def _local(y):
    """(a lo largo, hacia dentro, z) -> mundo."""
    p = y["plano"]
    if y["cara"] == "frente":
        return Matrix.Translation((0, p, 0))
    if y["cara"] == "mira_der":                             # u -> y, dentro -> -x
        return Matrix(((0, -1, 0, p), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    return Matrix(((0, 1, 0, p), (1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))


def _prisma_techo(u0, u1, d0, d1, zinf, zsup, hueco):
    """Pieza con el borde de arriba (y opcionalmente el de abajo) inclinado: z por extremos (izq, der)."""
    V = [(u0, d0, zinf[0]), (u1, d0, zinf[1]), (u1, d1, zinf[1]), (u0, d1, zinf[0]), (u0, d0, zsup[0]), (u1, d0, zsup[1]), (u1, d1, zsup[1]), (u0, d1, zsup[0])]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = _malla(hueco, V, F)
    o.data.materials.append(pl._mat(hueco))
    return o


def edificios(E, arq, poner, mats, cajas):
    """Muros partidos alrededor de sus huecos, interior, ventanas y tejado de cada edificio. Los lejanos, con su foto."""
    for b in E["exterior"]["edificios"]:
        for k, y in enumerate(b["volumenes"]):
            M, pf, G = _local(y), np.array(y["perfil"]), .3
            nom = f"{b['id']}_v{k}"
            zt = lambda u: float(np.interp(u, pf[:, 0], pf[:, 1]))
            base = y["z0"] if y["z0"] is not None else -1.2
            hs = [h for h in b["huecos"] if h["vol"] == k]
            if not b["principal"]:
                _fondo(y, nom, arq, poner, M, base, pf, cajas, mats, f"foto_{b['id']}_{k}")
                continue
            segs = y.get("segmentos") or [{"u0": y["u0"], "u1": y["u1"]}]
            cortes = sorted({round(c, 3) for c in [y["u0"], y["u1"], *pf[:, 0], *[s["u0"] for s in segs], *[c for h in hs for c in (h["u0"], h["u1"])]]
                             if y["u0"] - 1e-3 <= c <= y["u1"] + 1e-3})
            for i, (a, c) in enumerate(zip(cortes, cortes[1:])):
                if c - a < .01:
                    continue
                cen = (a + c) / 2
                seg = max(j for j, s in enumerate(segs) if s["u0"] <= cen + 1e-6)
                mat, z = f"fachada_{k}_{seg}", base
                for n, h in enumerate(sorted((h for h in hs if h["u0"] < cen < h["u1"]), key=lambda h: h["z0"])):
                    if h["z0"] - z > .02:
                        arq(poner(_prisma_techo(a, c, 0, G, (z, z), (h["z0"], h["z0"]), mat), M), f"{nom}_muro{i}_{n}", mat)
                    z = max(z, h["z1"])
                arq(poner(_prisma_techo(a, c, 0, G, (z, z), (zt(a), zt(c)), mat), M), f"{nom}_muro{i}_t", mat)
            ult = f"fachada_{k}_{len(segs) - 1}"
            for lado, (a, c), mat in (("izq", (y["u0"], y["u0"] + G), f"fachada_{k}_0"), ("der", (y["u1"] - G, y["u1"]), ult)):
                arq(poner(_prisma_techo(a, c, G, y["fondo"], (base, base), (zt(a), zt(c)), mat), M), f"{nom}_{lado}", mat)
            arq(poner(_prisma_techo(y["u0"], y["u1"], y["fondo"] - .1, y["fondo"], (base, base), (zt(y["u0"]), zt(y["u1"])), ult), M), f"{nom}_atras", ult)
            # interior: forjados y un tabique, para que el cristal ensene profundidad
            ztmax = float(pf[:, 1].max())
            if any(h["tipo"] == "ventana" for h in hs):
                z = .25
                while z < ztmax - 1.5:
                    arq(poner(pl.caja(y["u0"] + G, y["u1"] - G, G, y["fondo"] - .15, z - .25, z, "interior_ed", 0), M), f"{nom}_forjado{z:.0f}", "interior_ed")
                    z += PLANTA
                arq(poner(pl.caja(y["u0"] + G, y["u1"] - G, min(5, y["fondo"] - .4), min(5.1, y["fondo"] - .3), base, ztmax - .3, "interior_ed", 0), M), f"{nom}_tabique", "interior_ed")
            for n, h in enumerate(hs):
                _modulo(h, f"{nom}_{h['tipo']}{n}", arq, poner, M, G, cajas)
            # tejado: una losa que sigue el perfil y vuela por delante y por los lados
            al, gr = (.9, .28) if y["u1"] - y["u0"] > 6 else (.4, .18)
            P = [(y["u0"] - al, zt(y["u0"])), *[(u, z) for u, z in pf[1:-1]], (y["u1"] + al, zt(y["u1"]))]
            for i, ((a, za), (c, zc)) in enumerate(zip(P, P[1:])):
                arq(poner(_prisma_techo(a, c, -al, y["fondo"] + .2, (za - .02, zc - .02), (za + gr, zc + gr), "tejado"), M), f"{nom}_tejado{i}", "tejado")


def _fondo(y, nom, arq, poner, M, base, pf, cajas, mats, mat):
    """Edificio lejano: un cajon con la foto de su fachada."""
    u0, u1, zmin, zmax = y["u0"], y["u1"], 0.0, float(pf[:, 1].max())
    for i, ((a, za), (c, zc)) in enumerate(zip(pf, pf[1:])):
        V = [(a, 0, base), (c, 0, base), (c, 0, zc), (a, 0, za)]
        uv = [((v[0] - u0) / (u1 - u0), (v[2] - zmin) / max(zmax - zmin, .1)) for v in V]
        arq(poner(_malla("f", V, [(0, 1, 2, 3)], uv), M), f"{nom}_foto{i}", mat if mat in mats else "fondo_ed")
    z = float(pf[:, 1].min())
    arq(poner(pl.caja(u0, u1, .02, y["fondo"], base, z, "fondo_ed", 0), M), f"{nom}_caja", "fondo_ed")


def _modulo(h, nom, arq, poner, M, G, cajas):
    """Ventana, puerta acristalada o porton, a medida del hueco."""
    u0, u1, z0, z1 = h["u0"], h["u1"], h["z0"], h["z1"]
    f, w, alto = .06, u1 - u0, z1 - z0

    def c(a, b, d0, d1, za, zb, mat, n):
        arq(poner(pl.caja(a, b, d0, d1, za, zb, "a", .004), M), f"{nom}_{n}", mat)
    for n, (a, b, za, zb) in enumerate(((u0, u0 + f, z0, z1), (u1 - f, u1, z0, z1), (u0 + f, u1 - f, z0, z0 + f), (u0 + f, u1 - f, z1 - f, z1))):
        c(a, b, -.03, .12, za, zb, "marco_ed", f"marco{n}")
    if h["tipo"] == "porton":
        n = max(4, round(alto / .45))
        for i in range(n):
            za, zb = z0 + f + i * (alto - 2 * f) / n, z0 + f + (i + 1) * (alto - 2 * f) / n
            c(u0 + f, u1 - f, .05, .10, za + .008, zb - .008, "porton", f"lama{i}")
        c(u0 + f, u1 - f, .10, .12, z0 + f, z1 - f, "marco_ed", "fondo")
        return
    m = max(1, round(w / 1.15))
    for i in range(1, m):
        x = u0 + i * w / m
        c(x - .025, x + .025, -.01, .10, z0 + f, z1 - f, "marco_ed", f"montante{i}")
    if h["tipo"] == "ventana" and alto > 1.2:
        z = z0 + alto * .3
        c(u0 + f, u1 - f, 0, .09, z - .02, z + .02, "marco_ed", "travesano")
    if not cajas:
        o = arq(poner(pl.caja(u0 + f, u1 - f, .04, .05, z0 + f, z1 - f, "a", 0), M), f"{nom}_vidrio", "vidrio")
        o.visible_shadow = False


def _solido(nombre, V, F, uv=None):
    """Como _malla, con las normales hacia fuera."""
    o = _malla(nombre, V, F, uv)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    return o


def _barrido(nombre, filas):
    """Secciones cerradas (mismo numero de puntos cada una) una tras otra a lo largo de un camino -> solido con tapas."""
    R = np.asarray(filas, float)
    n, k = R.shape[:2]
    F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
    F += [tuple(range(k))[::-1], tuple((n - 1) * k + j for j in range(k))]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[:, 0], axis=0), axis=1))])           # a lo largo del camino
    c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R[0], axis=0), axis=1))])              # alrededor de la seccion
    uv = np.stack(np.meshgrid(s, c, indexing="ij"), -1).reshape(-1, 2)
    return _solido(nombre, R.reshape(-1, 3), F, uv)


def _bloques(nombre, cajas):
    """Muchas cajas orientadas en una malla. Cada una: centro, direccion (unitaria 2D), semimedidas (a lo largo, a lo ancho), z0, z1."""
    V, F = [], []
    for c, a, (ha, hc), z0, z1 in cajas:
        a = np.asarray(a, float)
        nrm = np.array([-a[1], a[0]])
        base = len(V)
        for z in (z0, z1):
            for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.asarray(c[:2], float) + sa * ha * a + sc * hc * nrm
                V.append((p[0], p[1], z))
        F += [(base, base + 3, base + 2, base + 1), (base + 4, base + 5, base + 6, base + 7)] + \
             [(base + i, base + (i + 1) % 4, base + 4 + (i + 1) % 4, base + 4 + i) for i in range(4)]
    return _solido(nombre, V, F)


def _prisma(c, r, z0, z1, k=10):
    """Vertices y caras de una columna redonda vertical."""
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    V = [(c[0] + r * math.cos(x), c[1] + r * math.sin(x), z) for z in (z0, z1) for x in a]
    F = [tuple(range(k))[::-1], tuple(range(k, 2 * k))] + [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
    return V, F


CAPAS_DEM = ("agua", "grava", "hierba", "bosque", "roca")


def terreno_dem(E, arq, mats, boxes):
    """El suelo de kilometros alrededor, del modelo de elevacion; bajo el terreno de la propia foto se hunde para no estorbar."""
    g = (E["exterior"].get("dem") or {}).get("rejilla")
    if not g or boxes:
        return
    X, Y, Z, L = np.array(g["x"]), np.array(g["y"]), np.array(g["z"], float), np.array(g["capa"])
    lim = E.get("limites") or {}
    if lim and not E["exterior"].get("juego"):        # el terreno cercano viene de la foto: el suelo del modelo queda por debajo
        inside = (X[None, :] > lim["x0"] - 5) & (X[None, :] < lim["x1"] + 5) & (Y[:, None] > lim["y0"] - 5) & (Y[:, None] < lim["y1"] + 5)
        Z = np.where(inside, np.minimum(Z - 2.0, -.6), Z)
    fina = E["exterior"]["dem"].get("fina")
    parts = [(X, Y, Z, L)] + ([(np.array(fina["x"]), np.array(fina["y"]), np.array(fina["z"], float), np.array(fina["capa"]))] if fina else [])
    Vs, Fs, Cs, base = [], [], [], 0
    for j, (x_, y_, z_, l_) in enumerate(parts):
        GX, GY = np.meshgrid(x_, y_)                  # rows: Y, columns: X
        nx = len(x_)
        I = np.arange(len(y_) - 1)[:, None] * nx + np.arange(nx - 1)[None]
        F = np.stack([I, I + 1, I + nx + 1, I + nx], -1).reshape(-1, 4)
        C = l_[:-1, :-1].reshape(-1)
        if j == 0 and fina:                           # la rejilla gruesa deja un hueco donde va la fina
            fx, fy = (fina["x"][0], fina["x"][-1]), (fina["y"][0], fina["y"][-1])
            cx = (GX.reshape(-1)[F[:, 0]] + GX.reshape(-1)[F[:, 2]]) / 2
            cy = (GY.reshape(-1)[F[:, 0]] + GY.reshape(-1)[F[:, 2]]) / 2
            out = ~((cx > fx[0] + 15) & (cx < fx[1] - 15) & (cy > fy[0] + 15) & (cy < fy[1] - 15))
            F, C = F[out], C[out]
        Vs.append(np.stack([GX, GY, z_], -1).reshape(-1, 3))
        Fs.append(F + base)
        Cs.append(C)
        base += len(Vs[-1])
    V, F, C = np.vstack(Vs), np.vstack(Fs), np.concatenate(Cs)
    wf = E["exterior"]["dem"].get("archivo_agua")
    if wf and Path(wf).exists():                      # el rio del mapa: su propia superficie, sobre un lecho de grava
        W = np.load(wf)
        if len(W["f"]):
            o = _malla("superficie_agua", W["v"], W["f"], W["v"][:, :2] / 20.0)
            arq(o, "superficie_agua", "dem_agua")
    for k, n in enumerate(CAPAS_DEM):
        f = F[C == k]
        if not len(f):
            continue
        us, inv = np.unique(f, return_inverse=True)
        m = "dem_lecho" if n == "agua" and wf else f"dem_{n}"
        o = _malla(f"terreno_{n}", V[us], inv.reshape(-1, 4), V[us][:, :2] / (mats.get(m) or {}).get("escala_m", 20.0))
        for p in o.data.polygons:
            p.use_smooth = True
        arq(o, f"terreno_{n}", m)


CONIFERAS = {                                         # especies de las Rocosas: altura (m), arranque de copa, radio de copa / H, verticilos, color
    "picea": (24.0, .10, .20, 11, (.040, .075, .050)),        # picea de Engelmann: cono alto y estrecho hasta el suelo
    "abeto": (18.0, .06, .24, 9, (.045, .090, .045)),            # abeto subalpino: aguja densa
    "pino": (22.0, .50, .14, 6, (.075, .100, .040)),           # pino contorta: tronco desnudo, copa corta
}


def _conifera(name, kind):
    """Una conifera para un juego, con la base en el origen: tronco y verticilos caidos de ramas dentadas (silueta de
    estrella, no un cono liso), unos 600 triangulos. Unreal hace los LOD bajos al importar."""
    import bmesh
    H, c0, rr, n, _ = CONIFERAS[kind]
    rng = np.random.default_rng(len(kind))
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=7, radius1=H * .018, radius2=H * .006, depth=H * .96,
                          matrix=Matrix.Translation((0, 0, H * .48)))
    for f in bm.faces:
        f.material_index = 1
    for k in range(n):                               # del verticilo de abajo hacia arriba: abajo mas anchos, mas bajos y mas caidos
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
            r = R * (1.0 if i % 2 == 0 else .62) * rng.uniform(.85, 1.1)     # puntas de las ramas y huecos entre ellas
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


def bosque(E, mats, col):
    """Los arboles de la capa de bosque del modelo de elevacion, como instancias (nodos de geometria): baratos de renderizar
    por cientos de miles. Tres especies, una por arbol (columna 5 de bosque.npy). Unreal recibe las mismas instancias como
    follaje (terreno/follaje.json)."""
    f = ((E["exterior"].get("dem") or {}).get("bosque") or {}).get("archivo")
    if not f or not Path(f).exists():
        return None
    T = np.load(f)
    bark = bpy.data.materials.get("conifera_corteza") or bpy.data.materials.new("conifera_corteza")
    bark.use_nodes = True
    bark.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (.12, .08, .05, 1)
    variantes = bpy.data.collections.new("variantes_conifera")
    col.children.link(variantes)
    for kind, (*_, c) in CONIFERAS.items():
        tree = _conifera(f"conifera_{kind}", kind)
        m = bpy.data.materials.new(f"conifer_leaves_{kind}")
        m.use_nodes = True
        bs = m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (*c, 1)
        bs.inputs["Roughness"].default_value = .85
        tree.data.materials.append(m)
        tree.data.materials.append(bark)
        variantes.objects.link(tree)
    variantes.hide_render = True
    me = bpy.data.meshes.new("bosque_puntos")
    me.from_pydata([tuple(map(float, p)) for p in T[:, :3]], [], [])
    var = T[:, 5] if T.shape[1] > 5 else np.arange(len(T)) % len(CONIFERAS)
    for n, v in (("yaw", np.radians(T[:, 3])), ("medidas", T[:, 4]), ("variante", var)):
        a = me.attributes.new(n, "FLOAT", "POINT")
        a.data.foreach_set("value", v.astype(np.float32))
    o = bpy.data.objects.new("bosque", me)
    col.objects.link(o)
    ng = bpy.data.node_groups.new("bosque_instancias", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    inst, info = N.new("GeometryNodeInstanceOnPoints"), N.new("GeometryNodeCollectionInfo")
    info.inputs["Collection"].default_value = variantes
    info.inputs["Separate Children"].default_value = True
    info.inputs["Reset Children"].default_value = True
    inst.inputs["Pick Instance"].default_value = True
    attrs = {}
    for n in ("yaw", "medidas", "variante"):
        a = N.new("GeometryNodeInputNamedAttribute")
        a.data_type = "FLOAT"
        a.inputs["Name"].default_value = n
        attrs[n] = a
    rot, e2r = N.new("ShaderNodeCombineXYZ"), N.new("FunctionNodeEulerToRotation")
    L.new(gi.outputs[0], inst.inputs["Points"])
    L.new(info.outputs[0], inst.inputs["Instance"])
    L.new(attrs["variante"].outputs["Attribute"], inst.inputs["Instance Index"])
    L.new(attrs["yaw"].outputs["Attribute"], rot.inputs["Z"])
    L.new(rot.outputs[0], e2r.inputs[0])
    L.new(e2r.outputs[0], inst.inputs["Rotation"])
    L.new(attrs["medidas"].outputs["Attribute"], inst.inputs["Scale"])
    L.new(inst.outputs[0], go.inputs[0])
    mod = o.modifiers.new("bosque", "NODES")
    mod.node_group = ng
    return o


def _escalonado(P, IN, tablero, bottom):
    """Muestras a lo largo del puente, con una repetida donde la cara inferior cambia de nivel, para que el escalon sea una cara vertical."""
    out = []
    for i in range(len(P)):
        out.append((P[i], IN[i], tablero[i], bottom[i]))
        if i + 1 < len(P) and abs(bottom[i + 1] - bottom[i]) > .05:
            m, mi, md = (P[i] + P[i + 1]) / 2, (IN[i] + IN[i + 1]) / 2, (tablero[i] + tablero[i + 1]) / 2
            out += [(m, mi, md, bottom[i]), (m, mi, md, bottom[i + 1])]
    return out


def _inclinados(name, postes):
    """Postes desde puntos (base, arriba), seccion cuadrada `r`: una barandilla inclinada hacia fuera."""
    V, F = [], []
    for p0, p1, r in postes:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        base = len(V)
        for c in (p0, p1):
            for dx, dy in ((-r, -r), (r, -r), (r, r), (-r, r)):
                V.append((c[0] + dx, c[1] + dy, c[2]))
        F += [(base, base + 3, base + 2, base + 1), (base + 4, base + 5, base + 6, base + 7)] + \
             [(base + i, base + (i + 1) % 4, base + 4 + (i + 1) % 4, base + 4 + i) for i in range(4)]
    return _solido(name, V, F)


def puentes(E, arq):
    """Puentes medidos en la foto: tablero, viga, barandillas con cables y pilas."""
    for b in E["exterior"].get("puentes", []):
        A, IN = np.array(b["eje"]), np.array(b["hacia_dentro"])
        P, tablero, aba, w, R = A[:, :2], A[:, 2], A[:, 3], b["ancho"], b["barandilla"]
        tan = np.gradient(P, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
        S = _escalonado(P, IN, tablero, aba)

        def filas(sec, samples=None):
            """Secciones a lo largo del puente (o de las muestras dadas)."""
            if samples is None:
                return [[(*(P[i] + s * IN[i]), z) for s, z in sec(i)] for i in range(len(P))]
            return [[(*(p + s * n), z) for s, z in sec(dk, bt)] for p, n, dk, bt in samples]
        nom = b["id"]
        arq(_barrido(f"{nom}_tablero", filas(lambda i: [(0, tablero[i] - .25), (w, tablero[i] - .25), (w, tablero[i]), (0, tablero[i])])), f"{nom}_tablero", "puente_tablero")
        gw = b.get("vigas")
        spans = [(-.06, w + .06)] if not gw else [(-.06, gw), (w - gw, w + .06)]       # una viga maciza, o una pareja bajo los bordes del tablero
        for k, (g0, g1) in enumerate(spans):
            arq(_barrido(f"{nom}_viga{k}", filas(lambda dk, bt: [(g0, bt), (g1, bt), (g1, dk - .25), (g0, dk - .25)], S)), f"{nom}_viga{k}", "puente_viga")
        if gw and b.get("arriostrado"):
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            riostras = []
            for L in np.arange(2.0, arc[-1] - 2.0, 4.0):
                i, j = (min(int(np.searchsorted(arc, x)), len(P) - 1) for x in (L, L + 4.0))
                a0, a1 = P[i] + gw * IN[i], P[j] + (w - gw) * IN[j]
                for p0, p1 in ((a0, a1), (P[i] + (w - gw) * IN[i], P[j] + gw * IN[j])):
                    d = p1 - p0
                    z = (tablero[i] + tablero[j]) / 2 - .25
                    riostras.append(((p0 + p1) / 2, d / np.linalg.norm(d), (np.linalg.norm(d) / 2, .05), z - .35, z - .2))
            arq(_bloques(f"{nom}_arriostrado", riostras), f"{nom}_arriostrado", "puente_cartela")
        lean = math.radians(b.get("inclinacion_barandilla_deg", 0))
        top_mat = "puente_viga" if b.get("pasamanos") == "madera" else "puente_barandilla"
        for side, s0, out in (("cerca", .05, -1), ("lejos", w - .05, 1)):
            def at(h, s0=s0, out=out):
                """Posicion transversal de la barandilla a la altura h."""
                return s0 + out * math.tan(lean) * h            # los postes se inclinan hacia fuera: el pasamanos y los cables tambien
            arq(_barrido(f"{nom}_barandilla", filas(lambda i: [(at(R) - .06, tablero[i] + R - .07), (at(R) + .06, tablero[i] + R - .07), (at(R) + .06, tablero[i] + R),
                                                       (at(R) - .06, tablero[i] + R)])), f"{nom}_barandilla_{side}", top_mat)
            for k in range(6):
                h = .14 + k * (R - .24) / 5
                arq(_barrido(f"{nom}_cable", filas(lambda i: [(at(h) - .006, tablero[i] + h), (at(h) + .006, tablero[i] + h), (at(h) + .006, tablero[i] + h + .012),
                                                            (at(h) - .006, tablero[i] + h + .012)])), f"{nom}_cable_{side}{k}", "puente_barandilla")
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            postes = []
            for L in np.arange(.5, arc[-1], 1.8):
                i = min(int(np.searchsorted(arc, L)), len(P) - 1)
                postes.append(((*(P[i] + s0 * IN[i]), tablero[i]), (*(P[i] + at(R - .07) * IN[i]), tablero[i] + R - .07), .03))
            arq(_inclinados(f"{nom}_postes", postes), f"{nom}_postes_{side}", "puente_barandilla")
        V, F, cabezales = [], [], []
        for p in b["pilas"]:                         # columnas medidas en la foto, unidas arriba por un cabezal bajo la viga
            C = p["columnas"]
            for c in C:
                v, f = _prisma(c["xy"], c["r"], c["z0"], p["cabezal_z0"] + .05)
                F += [tuple(x + len(V) for x in q) for q in f]
                V += v
            a, z = np.array(C[0]["xy"]), np.array(C[-1]["xy"])
            d = z - a
            L = float(np.linalg.norm(d))
            along = d / L if L > .3 else IN[p["i"]]
            cabezales.append(((a + z) / 2, along, (L / 2 + C[0]["r"] + .3, .5), p["cabezal_z0"], p["cabezal_z1"] + .05))
        for ab in b.get("estribos", []):            # encepado sobre pilotes grandes en cada orilla
            cabezales.append((ab["xy"], ab["along"], tuple(ab["half"]), ab["z0"], ab["z1"]))
            for c in ab["pilotes"]:
                v, f = _prisma(c["xy"], c["r"], c["z0"], ab["z0"] + .05, 14)
                F += [tuple(x + len(V) for x in q) for q in f]
                V += v
        if V:
            arq(_solido(f"{nom}_pilas", V, F), f"{nom}_pilas", "puente_pila")
        if cabezales:
            arq(_bloques(f"{nom}_cabezales", cabezales), f"{nom}_cabezales", "puente_pila")
        for k, h in enumerate(b.get("cartelas", [])):   # apoyos de acero en cuna entre el estribo y cada viga
            idx = list(range(h["i0"], h["i1"] + 1))
            n = max(len(idx) - 1, 1)
            for g, (g0, g1) in enumerate(spans):
                sec = []
                for m, i in enumerate(idx):
                    f = (m / n) if h["fin"] == h["i0"] else 1 - m / n      # 0 en el estribo, 1 donde acaba la cartela
                    zinf = h["z0"] + f * (aba[i] - .05 - h["z0"])
                    sec.append([(*(P[i] + s * IN[i]), z) for s, z in ((g0 + .1, zinf), (g1 - .1, zinf), (g1 - .1, aba[i] + .02), (g0 + .1, aba[i] + .02))])
                arq(_barrido(f"{nom}_cartela{k}_{g}", sec), f"{nom}_cartela{k}_{g}", "puente_cartela")
        if gw:                                       # la pareja se cierra en los dos extremos y sobre cada apoyo con una viga transversal
            ends = []
            for i in sorted({0, len(P) - 1, *b.get("apoyos", [])}):
                ends.append(((P[i] + IN[i] * w / 2), IN[i], (w / 2, .15), aba[i] + .02, tablero[i] - .25))
            arq(_bloques(f"{nom}_diafragmas", ends), f"{nom}_diafragmas", "puente_viga")


def fondos(E, arq, cajas):
    """Montanas y bosques lejanos: una ficha con la foto, que solo tiene que verse bien desde la camara."""
    if cajas:
        return
    for b in E["exterior"].get("fondos", []):
        if "cresta" in b:                               # relieve: del suelo a la cresta, inclinado hacia atras
            R, y = np.array(b["cresta"]), b["prof"]
            fondo = y + .25 * max(R[:, 1].max(), 10)
            V = [(x, y, -1.0) for x, _ in R] + [(x, fondo, z) for x, z in R]
            k = len(R)
            F = [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)]
            arq(_solido(b["id"], V, F, [(x / 20, z / 20) for x, z in [(x, 0) for x, _ in R] + list(map(tuple, R))]), b["id"], f"relieve_{b['id']}")
            continue
        o = _malla(b["id"], b["esquinas"], [(3, 2, 1, 0)], [(0, 1), (1, 1), (1, 0), (0, 0)])
        o = arq(o, b["id"], f"exterior_{b['id']}")
        o.visible_shadow = False


def cielo(S, ext, luz, col_luces):
    """HDRI de Poly Haven (sin su disco solar) + una luz de sol en la misma direccion."""
    w = bpy.data.worlds.new("mundo")
    w.use_nodes = True
    nt, L = w.node_tree, w.node_tree.links
    N = nt.nodes
    N.clear()
    out, mix = N.new("ShaderNodeOutputWorld"), N.new("ShaderNodeMixShader")
    luzb, vis, lp = N.new("ShaderNodeBackground"), N.new("ShaderNodeBackground"), N.new("ShaderNodeLightPath")
    luzb.name, vis.name = "Background", "Visible"
    luzb.inputs[1].default_value = luz.get("cielo", 1.0)
    vis.inputs[1].default_value = luz.get("cielo_visible", 1.0)
    L.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    L.new(luzb.outputs[0], mix.inputs[1])
    L.new(vis.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    h = ext.get("hdri")
    if h:
        tc, mp, im, mn = (N.new(x) for x in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexEnvironment", "ShaderNodeVectorMath"))
        im.image = bpy.data.images.load(h["ruta"], check_existing=True)
        # el sol de la imagen se gira hasta donde va el de la escena
        W, H = im.image.size
        px = np.empty(W * H * 4, np.float32)
        im.image.pixels.foreach_get(px)
        j, i = np.unravel_index(px.reshape(H, W, 4)[..., :3].sum(-1).argmax(), (H, W))
        ext["sol_altura"] = math.degrees(((j + .5) / H - .5) * math.pi)
        mp.inputs["Rotation"].default_value[2] = (.5 - (i + .5) / W) * 2 * math.pi - math.radians(ext.get("sol_azimut", -130))
        mn.operation, mn.inputs[1].default_value = "MINIMUM", (6, 6, 6)
        L.new(tc.outputs["Generated"], mp.inputs[0])
        L.new(mp.outputs[0], im.inputs[0])
        L.new(im.outputs[0], mn.inputs[0])
        L.new(mn.outputs[0], luzb.inputs[0])
        tinte = N.new("ShaderNodeVectorMath")
        tinte.operation, tinte.inputs[1].default_value = "MULTIPLY", luz.get("tono_cielo", [1, 1, 1])
        L.new(mn.outputs[0], tinte.inputs[0])
        L.new(tinte.outputs[0], vis.inputs[0])
    else:
        for b in (luzb, vis):
            b.inputs[0].default_value = (.45, .65, 1, 1)
    S.world = w
    sol = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    az, el = math.radians(ext.get("sol_azimut", -130)), math.radians(ext.get("sol_altura", 48))
    d = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
    sol.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    sol.data.energy, sol.data.angle, sol.data.color = 3.5 * luz.get("sol", 1.0), .02, luz.get("color_ventana", [1, .95, .88])
    if ext.get("nublado"):                         # cielo gris: el sol solo da una sombra suave y debil
        sol.data.energy, sol.data.angle = sol.data.energy * .35, math.radians(40)
    col_luces.objects.link(sol)
    return luzb.inputs[1]
