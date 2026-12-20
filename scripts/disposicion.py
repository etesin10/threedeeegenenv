"""Etapa 3: de mascaras + mapa de puntos a una escena a escala real: habitacion, ventanas y la caja de cada objeto.

Convencion: cada objeto se construye con la base centrada en el origen, ancho en X y el frente hacia -Y.
"pos" es la base del objeto en metros, "giro" en radianes alrededor de Z, "medidas" [ancho, fondo, alto].
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import geometria as geo
from comun import slug

GIRO_PARED = {"fondo": 0.0, "izquierda": np.pi / 2, "derecha": -np.pi / 2}


def _eje(k: str) -> int:
    """Eje que corre a lo largo de la pared."""
    return 0 if k == "fondo" else 1


CATALOGO_SUB = {"figura": ["rooster", "owl", "bird", "cat", "dog", "rabbit", "elephant", "horse", "angel", "buddha", "human bust"],
                "florero": ["clear glass vase", "ceramic vase"]}
ARQ = ("wall", "floor", "ceiling", "window")
CLARO, DUDOSO = .82, .74      # sin LLM: a partir de CLARO el tipo se acepta; entre ambos, solo si no pisa a otro objeto


def filtrar(dets: list[dict], objetos: list[dict], vocabulario: bool, umbral: float) -> list[dict]:
    """Un tipo existe si su mejor deteccion es clara; a partir de ahi se aceptan instancias mas dudosas.
    Sin LLM se prueba un vocabulario entero, asi que se exige mas para dar por bueno un tipo."""
    ruta = {o["consulta"]: o for o in objetos}
    mejor: dict[str, float] = {}
    for d in dets:
        mejor[d["etiqueta"]] = max(mejor.get(d["etiqueta"], 0), d["puntuacion"])
    res = []
    for d in dets:
        o = ruta.get(d["etiqueta"])
        if not o:
            continue
        especial = o["ruta"] == "superficie" or o["plantilla"] == "armario"
        existe = DUDOSO if vocabulario and not especial and o["ruta"] != "ventana" else umbral
        minimo = umbral if especial or o["max"] == 1 else (.45 if vocabulario else .35)
        if mejor[d["etiqueta"]] >= existe and d["puntuacion"] >= min(minimo, mejor[d["etiqueta"]]):
            res.append(d)
    return res


def depurar(dets: list[dict], objetos: list[dict], vocabulario: bool = False) -> list[dict]:
    """Quita duplicados: mascaras contenidas en otra del mismo tipo y la misma region vista como dos tipos.

    Con el vocabulario, varios nombres compiten por lo mismo (silla y sillon): un tipo se queda solo si conserva
    alguna instancia clara despues de repartir; si no, se descarta y lo suyo vuelve a estar libre para los demas."""
    if not vocabulario:
        return _repartir(dets, objetos)
    men = {o["consulta"]: o.get("mencion", 0) for o in objetos}
    # lo que nombra el usuario gana los empates; si solo hay texto, lo que no nombra tiene que verse muy claro
    dets = [{**d, "puntuacion": d["puntuacion"] + (.12 if men.get(d["etiqueta"], 0) > 0 else 0)} for d in dets
            if men.get(d["etiqueta"], 0) >= 0 or d["puntuacion"] >= .92 or d["etiqueta"] in ARQ]
    while True:
        res = _repartir(dets, objetos, estricto=True)
        mejor: dict[str, float] = {}
        for d in res:
            mejor[d["etiqueta"]] = max(mejor.get(d["etiqueta"], 0), d["puntuacion"])
        flojos = {d["etiqueta"] for d in res if not _especial(d["obj"]) and mejor[d["etiqueta"]] < DUDOSO}
        if not flojos:
            return res
        dets = [d for d in dets if d["etiqueta"] not in flojos]


def _especial(o: dict) -> bool:
    """Arquitectura y armarios: se tratan por superficie, no compiten por pixeles con los muebles."""
    return o["ruta"] in ("superficie", "ventana") or o["plantilla"] == "armario"


def _repartir(dets: list[dict], objetos: list[dict], estricto: bool = False) -> list[dict]:
    """Cada region de la foto, para un solo objeto: gana la deteccion con mejor puntuacion."""
    por_consulta: dict[str, dict] = {}
    for o in objetos:
        por_consulta.setdefault(o["consulta"], o)
    dets = [{**d, "obj": por_consulta[d["etiqueta"]]} for d in dets if d["etiqueta"] in por_consulta]
    aparte = lambda o: o["ruta"] == "superficie" or o["plantilla"] == "armario"
    res, masc = [d for d in dets if aparte(d["obj"])], {}
    libres: list[dict] = []
    mejor: dict[str, float] = {}
    for d in dets:
        mejor[d["etiqueta"]] = max(mejor.get(d["etiqueta"], 0), d["puntuacion"])
    for d in sorted((d for d in dets if not aparte(d["obj"])), key=lambda d: -d["puntuacion"]):
        m = masc.setdefault(d["mascara"], geo.cargar_mascara(d["mascara"]))
        repetido = False
        for e in libres:
            me = masc[e["mascara"]]
            inter, menor, union = (m & me).sum(), min(m.sum(), me.sum()), (m | me).sum()
            if inter > 0.6 * menor if e["obj"] is d["obj"] else inter > 0.65 * union:
                repetido = True
                break
        if estricto and not repetido and not _especial(d["obj"]) and mejor[d["etiqueta"]] < CLARO and libres:
            otros = np.any([masc[e["mascara"]] for e in libres if e["obj"] is not d["obj"]] or [np.zeros_like(m)], axis=0)
            repetido = (m & otros).sum() > .35 * m.sum()
        if not repetido and sum(e["obj"] is d["obj"] for e in libres) < d["obj"]["max"]:
            libres.append(d)
    # la estanteria ya lleva sus libros; su mascara es solo el mueble, con un hueco donde estan ellos
    baldas = [ndimage.binary_fill_holes(masc[e["mascara"]]) for e in libres if e["obj"].get("plantilla") == "estanteria"]
    libres = [d for d in libres if not re.search(r"\b(books?|libros?)\b", d["etiqueta"], re.I) or d["obj"].get("plantilla") == "estanteria"
              or not any((masc[d["mascara"]] & x).sum() > .7 * masc[d["mascara"]].sum() for x in baldas)]
    if estricto:                                       # una estanteria o una mesita tambien parecen un armario
        def pisa(d):
            m = geo.cargar_mascara(d["mascara"])
            return any(e["puntuacion"] >= max(CLARO, d["puntuacion"]) and (m & masc[e["mascara"]]).sum() > .65 * (m | masc[e["mascara"]]).sum()
                       for e in libres)
        res = [d for d in res if d["obj"].get("plantilla") != "armario" or not pisa(d)]
        dentro = [masc[e["mascara"]] for e in libres if e["obj"].get("plantilla") == "estanteria"]
        libres = [d for d in libres if d["obj"].get("tipo") != "cuadro"          # portadas de libros, no cuadros
                  or not any((masc[d["mascara"]] & x).sum() > .7 * masc[d["mascara"]].sum() for x in dentro)]
    return res + libres


def _borde(b, W, H, m=3):
    """Que lados del encuadre toca una caja: el objeto puede estar cortado por ahi."""
    return {"izq": b[0] <= m, "der": b[2] >= W - m, "arr": b[1] <= m, "aba": b[3] >= H - m}


def _pared_de(m, c) -> str | None:
    """Pared a la que da la espalda: normal horizontal dominante de lo visible, penalizando la distancia."""
    paredes = c["paredes"]
    sel = geo.erosionar(m, 2)
    n, p = c["N"][sel], c["Q"][sel]
    n, p = n[np.isfinite(n).all(1)], p[np.isfinite(p).all(1)]
    if not len(p) or not len(n):
        return None
    votos = {"izquierda": (n[:, 0] > .7).mean(), "derecha": (n[:, 0] < -.7).mean(), "fondo": (n[:, 1] < -.7).mean()}
    cen = np.median(p, 0)
    dist = {k: abs(cen[1] - v) if k == "fondo" else abs(cen[0] - v) for k, v in paredes.items()}
    cand = [k for k in paredes if dist[k] < 1.3]
    return max(cand, key=lambda k: votos[k] - 0.35 * dist[k]) if cand else None


def rayo_plano(u, v, c, eje: int, valor: float) -> np.ndarray:
    """Interseccion de los rayos de los pixeles con el plano eje=valor de la habitacion."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    d = np.stack([(u - c["W"] / 2) / c["f"], (v - c["H"] / 2) / c["f"], np.ones_like(u)], -1) @ np.asarray(c["marco"]["R"]).T
    t = np.asarray(c["marco"]["t"])
    with np.errstate(all="ignore"):
        k = (valor - t[eje]) / d[..., eje]
    return t + d * k[..., None]


def rect_minimo(p2: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Rectangulo de area minima (percentiles robustos): centro, ancho, fondo, giro en (-45, 45]."""
    mejor = None
    for g in np.radians(np.arange(0, 90, 1.5)):
        R = np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]])
        lo, hi = np.percentile(p2 @ R.T, [1, 99], axis=0)
        a = float(np.prod(hi - lo))
        if mejor is None or a < mejor[0]:
            mejor = (a, R.T @ ((lo + hi) / 2), hi[0] - lo[0], hi[1] - lo[1], g)
    _, cen, w, d, g = mejor
    if g > np.pi / 4:
        g, w, d = g - np.pi / 2, d, w
    return cen, float(w), float(d), float(g)


def en_pared(k, a, b, z0, z1, fondo, pw, sep=0.0) -> dict:
    """Caja de algo apoyado en la pared `k`, que ocupa de `a` a `b` a lo largo, de z0 a z1 y `fondo` hacia la habitacion."""
    cen, s = (a + b) / 2, fondo / 2 + sep
    x, y = {"fondo": (cen, pw - s), "izquierda": (pw + s, cen), "derecha": (pw - s, cen)}[k]
    return {"pared": k, "pos": [float(x), float(y), float(z0)], "giro": GIRO_PARED[k],
            "medidas": [float(b - a), float(fondo), float(z1 - z0)]}


def _adosado(d, m, c) -> dict | None:
    """Mueble contra una pared: ancho y frente medidos; el fondo llega hasta la pared."""
    k, caja = _pared_de(m, c), geo.caja_objeto(c["Q"], m)
    if not k or not caja:
        return _libre(d, m, c)
    o, lo, hi = d["obj"], np.array(caja["min"]), np.array(caja["max"])
    j, pw, tip = _eje(k), c["paredes"][k], np.array(o["medidas_cm"]) / 100
    nf = {"fondo": -c["N"][..., 1], "izquierda": c["N"][..., 0], "derecha": -c["N"][..., 0]}[k]
    sel = geo.erosionar(m, 3) & (nf > 0.8)
    if sel.sum() < 30:
        sel = m
    q = c["Q"][sel]
    q = q[np.isfinite(q).all(1)]
    frente = float(np.median(q[:, 1 - j]))
    fondo = float(np.clip(abs(frente - pw), 0.5 * tip[1], 1.6 * tip[1]))
    a, b = np.percentile(q[:, j], [1, 99]) if len(q) > 200 else (lo[j], hi[j])
    borde = _borde(d["bbox"], c["W"], c["H"])
    if b - a < tip[0] * 0.8:                       # cortado por el encuadre: completar hacia fuera
        if borde["der"]:
            a, b = (a, a + tip[0]) if k != "derecha" else (b - tip[0], b)
        elif borde["izq"]:
            a, b = (b - tip[0], b) if k != "derecha" else (a, a + tip[0])
    z0, z1 = (0.0 if o["apoyo"] == "suelo" else float(lo[2])), float(hi[2])
    if borde["arr"]:
        z1 = max(z1, z0 + tip[2])
    return en_pared(k, a, b, z0, z1, fondo, pw)


def _con_maceta(dets: list[dict]) -> list[dict]:
    """Una planta y su maceta detectadas por separado son un solo objeto: si no, la planta acaba encima de otra maceta."""
    res = list(dets)
    plantas = [d for d in dets if d["obj"]["tipo"] == "planta"]
    for b in plantas:
        if not re.search(r"\b(pot|planter|maceta|tiesto)\b", f"{b['obj']['consulta']} {b['obj'].get('nombre', '')}", re.I):
            continue
        bx0, by0, bx1, by1 = b["bbox"]
        for a in plantas:
            ax0, ay0, ax1, ay1 = a["bbox"]
            if (a["obj"] is b["obj"] or a not in res or by1 - by0 > .6 * (ay1 - ay0)
                    or not ax0 < (bx0 + bx1) / 2 < ax1 or by0 < (ay0 + ay1) / 2):
                continue
            ma, mb = geo.cargar_mascara(a["mascara"]), geo.cargar_mascara(b["mascara"])
            if not (ndimage.binary_dilation(ma, iterations=6) & mb).any():
                continue
            ruta, m = Path(a["mascara"]).with_name(Path(a["mascara"]).stem + "_maceta.png"), ma | mb
            Image.fromarray((m * 255).astype(np.uint8)).save(ruta)
            res[res.index(a)] = {**a, "mascara": str(ruta), "area": int(m.sum()),
                                 "bbox": [min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)]}
            res.remove(b)
            break
    return res


def _altura_base(m, c) -> float:
    """Altura de la parte mas baja que se ve. En una planta la copa tiene casi todos los puntos y esconde a la maceta."""
    ys = np.where(m.any(1))[0]
    z = c["Q"][..., 2][m & (np.arange(m.shape[0])[:, None] >= ys.max() - .06 * (ys.max() - ys.min() + 1))]
    z = z[np.isfinite(z)]
    return float(np.median(z)) if len(z) else 0.0


def _libre(d, m, c) -> dict | None:
    """Caja de un objeto que no esta contra una pared. La foto solo ensena la cara cercana: el resto sale del catalogo."""
    caja = geo.caja_objeto(c["Q"], m)
    if not caja:
        return None
    o, lo, hi = d["obj"], np.array(caja["min"]), np.array(caja["max"])
    tip = np.array(o["medidas_cm"]) / 100
    z0 = 0.0 if o["apoyo"] == "suelo" else float(lo[2])
    alto = float(np.clip(hi[2] - z0, 0.5 * tip[2], 1.8 * tip[2]))
    if o["plantilla"] == "mesa":                   # medir el tablero por sus puntos horizontales mas votados
        s = geo.erosionar(m, 2)
        p, n = c["Q"][s], c["N"][s]
        p = p[np.isfinite(p).all(1) & (n[:, 2] > 0.9)]
        if len(p) > 200:
            h, b = np.histogram(p[:, 2], 80)
            p = p[np.abs(p[:, 2] - b[np.argmax(h)]) < 0.05]
            cen, w, f, g = rect_minimo(p[:, :2])
            r = {"pos": [float(cen[0]), float(cen[1]), 0.0], "giro": g, "medidas": [w, f, float(np.median(p[:, 2]))]}
            if re.search(r"\b(round|circular|redond[ao])\b", o.get("descripcion") or "", re.I) or _es_redonda(m, p[:, :2], c, r["medidas"][2]):
                cen, di, _ = _circulo(m, c, r["medidas"][2])
                r.update(pos=[*cen, 0.0], giro=0.0, medidas=[di, di, r["medidas"][2]], params={"redonda": True})
            return r
    extra = {}
    if o["tipo"] == "planta" and lo[2] > .45 and _altura_base(m, c) > .35:      # en un alfeizar o una repisa, no en el suelo
        z0, alto = float(lo[2]), float(max(hi[2] - lo[2], .08))
        tip, extra = tip * min(1.0, alto / tip[2]), {"apoyo": "sobre"}
    if o["tipo"] == "planta":                      # cada planta tiene su copa: el ancho sale de la silueta
        b = d["bbox"]
        if not any(_borde(b, c["W"], c["H"]).values()):
            tip[:2] = np.clip(alto * (b[2] - b[0]) / max(b[3] - b[1], 1), .05, 2.0)
    cen = (lo + hi) / 2                            # solo se ve la cara cercana: empujar el centro hacia atras
    v = cen[:2] - np.array(c["marco"]["t"])[:2]
    falta = max(0.0, min(tip[0], tip[1]) - float(np.min((hi - lo)[:2])))
    cen[:2] += v / max(np.linalg.norm(v), 1e-6) * falta / 2
    return {"pos": [float(cen[0]), float(cen[1]), z0], "giro": 0.0, "medidas": [float(tip[0]), float(tip[1]), alto], **extra}


def _contorno_tablero(m, c, z) -> np.ndarray:
    """Borde superior de la mascara (por columnas) llevado al plano del tablero."""
    xs = np.where(m.any(0))[0]
    return rayo_plano(xs + .5, m.argmax(0)[xs] + .5, c, 2, z)[:, :2]


def _circulo(m, c, z) -> tuple[list[float], float, float]:
    """Circulo del tablero (centro, diametro, error relativo). Lo que hay encima tapa parte del borde: se descarta lo que peor encaja."""
    q = _contorno_tablero(m, c, z)
    q = q[np.isfinite(q).all(1)]
    v = np.ones(len(q), bool)
    for _ in range(12):
        (a, b, k), *_ = np.linalg.lstsq(np.column_stack([2 * q[v], np.ones(v.sum())]), (q[v] ** 2).sum(1), rcond=None)
        r = float(np.sqrt(max(k + a * a + b * b, 1e-4)))
        e = np.abs(np.linalg.norm(q - [a, b], axis=1) - r)
        v = e <= np.percentile(e, 65)
    return [float(a), float(b)], 2 * r, float(np.percentile(e, 60) / (2 * r))


def _es_redonda(m, p, c, z) -> bool:
    """El borde de atras del tablero sigue un circulo claramente mejor que una esquina o una recta."""
    if m.any(0).sum() < 30:
        return False
    _, di, err = _circulo(m, c, z)
    lado = float(np.ptp(np.percentile(p, [2, 98], axis=0), axis=0).max())
    return bool(err < .045 and err < _error_rectangulo(m, c, z) and .75 * lado < di < 1.5 * lado)


def _error_rectangulo(m, c, z) -> float:
    """Lo mismo que el error del circulo, para el mejor rectangulo: distancia del borde a sus lados."""
    q = _contorno_tablero(m, c, z)
    q = q[np.isfinite(q).all(1)]
    mejor = 1.0
    for g in np.radians(np.arange(0, 90, 2)):
        x = q @ np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]])
        lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        for _ in range(8):                             # los lados se recolocan con los puntos que les tocan
            d = np.abs(np.column_stack([x - lo, x - hi]))
            k, e = d.argmin(1), d.min(1)
            ok = e <= np.percentile(e, 65)
            for i in range(4):
                if (z_ := ok & (k == i)).sum() > 3:
                    (lo if i < 2 else hi)[i % 2] = np.median(x[z_, i % 2])
        mejor = min(mejor, float(np.percentile(np.abs(np.column_stack([x - lo, x - hi])).min(1), 60) / max(hi - lo)))
    return mejor


def _plano(d, m, c) -> dict | None:
    """Mantel, alfombra o cuadro: rectangulo sobre su plano de apoyo (la textura se lee de la foto)."""
    if d["obj"]["apoyo"] == "pared":
        return _tela(d, m, c, sep=0.01)
    p = c["Q"][geo.erosionar(m, 1)]
    p = p[np.isfinite(p).all(1)]
    if len(p) < 30:
        return None
    z = float(np.median(p[:, 2]))
    ys, xs = np.where(m)
    cen, w, f, g = rect_minimo(rayo_plano(xs + .5, ys + .5, c, 2, z)[:, :2])
    if f > w:
        g, w, f = g + np.pi / 2, f, w
    return {"pos": [float(cen[0]), float(cen[1]), z], "giro": float(g), "medidas": [w, f, 0.006]}


def _tela(d, m, c, sep=0.05) -> dict | None:
    """Cortina o cuadro: rectangulo paralelo a la pared, a `sep` metros."""
    k = _pared_de(m, c)
    if not k:
        return None
    pw, j = c["paredes"][k], _eje(k)
    sg = 1 if k == "izquierda" else -1
    ys, xs = np.where(m)
    q = rayo_plano(xs + .5, ys + .5, c, 1 - j, pw + sg * sep)
    a, b = np.percentile(q[:, j], [0.5, 99.5])
    z0, z1 = np.percentile(q[:, 2], [0.5, 99.5])
    fondo = min(0.05, 2 * sep) or 0.02
    r = en_pared(k, a, b, z0, z1, fondo, pw, sep=max(0.0, sep - fondo / 2))
    r["cortado"] = _borde(d["bbox"], c["W"], c["H"])
    return r


def _ventana(d, m, c) -> dict | None:
    """Hueco de una ventana en su pared: de `a` a `b` y de z0 a z1."""
    r = _tela(d, m, c, sep=0.0)
    if not r:
        return None
    j, w = _eje(r["pared"]), r["medidas"][0]
    return {"pared": r["pared"], "a": r["pos"][j] - w / 2, "b": r["pos"][j] + w / 2, "z0": r["pos"][2],
            "z1": r["pos"][2] + r["medidas"][2], "mascara": d["mascara"], "bbox": d["bbox"], "puntuacion": d["puntuacion"]}


def _meta(inst: dict, d: dict) -> dict:
    """Une la caja medida con la ficha del objeto y los datos de su deteccion."""
    o = d["obj"]
    return {"tipo": o["tipo"] or o["id"], "objeto": o["id"], "ruta": o["ruta"], "plantilla": o["plantilla"],
            "apoyo": o["apoyo"], "mascara": d["mascara"], "bbox": d["bbox"], "puntuacion": d["puntuacion"],
            "area": d.get("area", 0), "unico": o["unico"], "mira_a": o["mira_a"], "descripcion": o["descripcion"],
            "consulta": o.get("consulta"), **inst}


def _armarios(dets, c) -> list[dict]:
    """SAM devuelve armarios, puertas y conjuntos mezclados: se llevan a intervalos sobre la pared y se funden."""
    caras = []
    for d in dets:
        m = geo.cargar_mascara(d["mascara"])
        r, caja = _adosado(d, m, c), geo.caja_objeto(c["Q"], m)
        if not r or not r.get("pared") or not caja:
            continue
        j, w = _eje(r["pared"]), r["medidas"][0]
        z0, z1 = caja["min"][2], caja["max"][2]
        alto = z0 > 1.15
        if not alto and z1 > 1.15 and d["obj"]["tipo"] != "comoda":
            continue                               # mezcla muebles altos y bajos
        caras.append({"k": r["pared"], "a": r["pos"][j] - w / 2, "b": r["pos"][j] + w / 2, "z0": z0, "z1": z1,
                      "fondo": r["medidas"][1], "alto": alto, "d": d})
    modulos: list[dict] = []
    for f in sorted(caras, key=lambda f: -(f["b"] - f["a"]) * (f["z1"] - f["z0"])):
        for g in modulos:
            ia = min(f["b"], g["b"]) - max(f["a"], g["a"])
            iz = min(f["z1"], g["z1"]) - max(f["z0"], g["z0"])
            if g["k"] == f["k"] and g["alto"] == f["alto"] and ia > 0.5 * (f["b"] - f["a"]) and iz > 0.3 * (f["z1"] - f["z0"]):
                g["partes"].append(f)
                break
        else:
            if f["b"] - f["a"] > 0.1:
                modulos.append({**f, "partes": []})
    res = []
    for g in modulos:
        ancho = g["b"] - g["a"]
        puertas = _separar([p for p in g["partes"] if p["b"] - p["a"] < 0.75 * ancho])
        n = max(len(puertas), 1 if ancho < 0.55 else int(round(ancho / 0.42)))
        comoda = all(x["d"]["obj"]["tipo"] == "comoda" for x in [g] + g["partes"])
        tipo = "comoda" if comoda else "armario_alto" if g["alto"] else "armario_bajo"
        tip = 0.32 if g["alto"] else 0.60
        z0, z1 = (g["z0"], g["z1"]) if g["alto"] else (0.0, g["z1"] if comoda else max(0.84, min(g["z1"], 0.95)))
        inst = en_pared(g["k"], g["a"], g["b"], z0, z1, float(np.clip(g["fondo"], 0.75 * tip, 1.25 * tip)), c["paredes"][g["k"]])
        meta = _meta(inst, g["d"])
        meta.update(tipo=tipo, objeto=tipo, apoyo="pared" if g["alto"] else "suelo", unico=True,
                    params={"puertas": int(min(n, 6)), "cajones": 0 if g["alto"] else 3 if comoda else 1,
                            "encimera": not g["alto"] and not comoda})
        res.append(meta)
    return res


def _separar(partes):
    """Puertas que no se solapan, de izquierda a derecha."""
    res: list[dict] = []
    for p in sorted(partes, key=lambda p: p["a"]):
        if not res or p["a"] > res[-1]["b"] - 0.4 * (p["b"] - p["a"]):
            res.append(p)
    return res


def _apoyos(objs, c):
    """Objetos 'sobre': se apoyan en la superficie (mesa, encimera...) que tienen debajo segun la foto."""
    sup = [o for o in objs if o["plantilla"] in ("mesa", "armario", "cocina") and o["apoyo"] == "suelo"]
    cam = np.array(c["marco"]["t"])
    for o in (o for o in objs if o["apoyo"] == "sobre"):
        m = geo.cargar_mascara(o["mascara"])
        ys, xs = np.where(m)
        y1 = np.percentile(ys, 98)
        u = np.median(xs[ys > y1 - 0.12 * (ys.max() - ys.min() + 1)])
        cands = []
        for s in sup:
            z = 0.9 if s["plantilla"] == "cocina" else s["medidas"][2]
            p = rayo_plano([u], [y1], c, 2, z)[0]
            g, dx, dy = -s["giro"], p[0] - s["pos"][0], p[1] - s["pos"][1]
            lx, ly = dx * np.cos(g) - dy * np.sin(g), dx * np.sin(g) + dy * np.cos(g)
            if abs(lx) < s["medidas"][0] / 2 + .05 and abs(ly) < s["medidas"][1] / 2 + .05:
                cands.append((abs(z - o["pos"][2]), z, p, s))
        if cands:
            _, z, p, s = min(cands, key=lambda t: t[0])
            if o["ruta"] != "plano":
                v = p[:2] - cam[:2]
                o["pos"][:2] = (p[:2] + v / np.linalg.norm(v) * 0.35 * min(o["medidas"][:2])).tolist()
                alto = (ys.max() - ys.min()) / c["f"] * np.linalg.norm(p - cam)
                o["medidas"][2] = float(np.clip(alto, 0.4 * o["medidas"][2], 2.2 * o["medidas"][2]))
            o["pos"][2], o["sobre"] = float(z), s["objeto"]
        elif o["pos"][2] < 0.25:
            o["pos"][2] = 0.0


def _numerar(objs):
    """Nombre de cada instancia (silla_2) y modelo que comparte con las demas (silla)."""
    n: dict[str, int] = {}
    altos: dict[str, list[float]] = {}
    for o in objs:
        base = slug(o["objeto"])
        n[base] = n.get(base, 0) + 1
        o["instancia"] = f"{base}_{n[base]}"
        o["asset"] = o["instancia"] if o["unico"] else base
        if not o["unico"]:                             # una maceta de mesa y una planta de suelo no son el mismo modelo
            for i, alto in enumerate(clases := altos.setdefault(base, [])):
                if max(alto, o["medidas"][2]) < 2 * min(alto, o["medidas"][2]):
                    break
            else:
                i = len(clases)
                clases.append(o["medidas"][2])
            if i and o["ruta"] != "plano":
                o["asset"] = f"{base}_tipo{i + 1}"


def _lim(o, j):
    """Extremos del mueble a lo largo del eje `j`."""
    return o["pos"][j] - o["medidas"][0] / 2, o["pos"][j] + o["medidas"][0] / 2


def _fijar(o, j, a, b):
    """Coloca el mueble entre `a` y `b` a lo largo del eje `j`."""
    o["pos"][j], o["medidas"][0] = (a + b) / 2, b - a


def _ventanas_y_telas(e):
    """El hueco de la ventana sigue por detras de las cortinas; las cortinas cortadas por el encuadre se completan."""
    for v in e["ventanas"]:
        j = _eje(v["pared"])
        mias = [t for t in e["objetos"] if t["ruta"] == "tela" and t["pared"] == v["pared"]
                and _lim(t, j)[1] > v["a"] - .3 and _lim(t, j)[0] < v["b"] + .3]
        if not mias:
            continue
        v["z1"] = max(v["z1"], max(t["pos"][2] + t["medidas"][2] for t in mias) - 0.08)
        altas = [t for t in mias if t["medidas"][2] < 0.8 * t["medidas"][0]]
        lat = sorted((t for t in mias if t not in altas), key=lambda t: t["pos"][j])
        if len(lat) != 2:
            continue
        w = max(t["medidas"][0] for t in lat)
        for t, lado in zip(lat, (0, 1)):           # par simetrico: completar el recortado hacia fuera
            a, b = _lim(t, j)
            if b - a < w - 0.02 and (t["cortado"]["izq"] or t["cortado"]["der"]):
                _fijar(t, j, *((b - w, b) if lado == 0 else (a, a + w)))
        v["a"], v["b"] = min(v["a"], _lim(lat[0], j)[0] + 0.08), max(v["b"], _lim(lat[1], j)[1] - 0.12)
        for t in altas:
            a, b = _lim(t, j)
            _fijar(t, j, min(a, _lim(lat[0], j)[0]), max(b, _lim(lat[1], j)[1]))


def _encajar(e, tol=0.16):
    """Muebles contiguos de una pared: cerrar rendijas, quitar solapes pequenos y llegar a la esquina."""
    def es_fila(o, k, alto):
        return (o.get("pared") == k and o["ruta"] == "plantilla" and o["plantilla"] not in ("enchufe", "campana", "puerta")
                and (o["apoyo"] == "pared") == alto)
    bajos = [o for o in e["objetos"] if o.get("tipo") == "armario_bajo"]
    if bajos:                                          # una sola altura de encimera, a ras de la cocina si la hay
        z = .905 if any(o["plantilla"] == "cocina" for o in e["objetos"]) else float(np.median([o["medidas"][2] for o in bajos]))
        for o in bajos:
            o["medidas"][2] = z
    for alto in (True, False):
        for k in e["paredes"]:
            j = _eje(k)
            fila = sorted((o for o in e["objetos"] if es_fila(o, k, alto)), key=lambda o: o["pos"][j])
            if fila and fila[0]["plantilla"] == "armario" and k == "fondo" and "izquierda" in e["paredes"]:
                prof = max([o["medidas"][1] for o in e["objetos"] if es_fila(o, "izquierda", alto)] + [0.0])
                a, b = _lim(fila[0], j)
                if a < prof + 1.5 * tol and b > prof + 0.1:
                    _fijar(fila[0], j, prof, b)
            if fila and k == "izquierda" and "fondo" in e["paredes"] and fila[-1]["plantilla"] == "armario":
                a, b = _lim(fila[-1], j)
                if b > -0.75:
                    _fijar(fila[-1], j, a, 0.0)
            for p, q in zip(fila, fila[1:]):
                (a1, b1), (a2, b2) = _lim(p, j), _lim(q, j)
                if abs(a2 - b1) >= tol:
                    continue
                if p["plantilla"] == "armario" and q["plantilla"] != "armario":
                    _fijar(p, j, a1, a2)           # el armario cede; el electrodomestico conserva su ancho
                elif q["plantilla"] == "armario" and p["plantilla"] != "armario":
                    _fijar(q, j, b1, b2)
                else:
                    _fijar(p, j, a1, (b1 + a2) / 2)
                    _fijar(q, j, (b1 + a2) / 2, b2)


def _limites(e):
    """Contorno de la habitacion: paredes medidas y, donde no se ven, lo que abarcan la camara y los objetos."""
    cam, p = e["marco"]["t"], e["paredes"]
    r = [(o["pos"], max(o["medidas"][:2]) / 2) for o in e["objetos"]]
    xs = [cam[0] - .6, cam[0] + .6] + [q[0] + s * m for q, m in r for s in (-1, 1)]
    ys = [cam[1] - .6, cam[1] + .6] + [q[1] + s * m for q, m in r for s in (-1, 1)]
    e["limites"] = {"x0": p.get("izquierda", min(xs) - .3), "x1": p.get("derecha", max(xs) + .3),
                    "y0": min(ys) - .3, "y1": p.get("fondo", max(ys) + .3)}


def construir(P: np.ndarray, f: float, dets: list[dict], cfg: dict, log=print) -> dict:
    """Mapa de puntos + detecciones -> descripcion de la habitacion (escena.json) con cada objeto medido y colocado."""
    H, W, _ = P.shape

    def union(tipo):
        u = np.zeros((H, W), bool)
        for d in dets:
            if d["obj"]["tipo"] == tipo:
                u |= geo.cargar_mascara(d["mascara"])
        return u
    suelo, pared = union("suelo"), union("pared")
    marco = geo.marco_habitacion(P, suelo, pared)
    Q, N = geo.a_habitacion(P, marco), geo.normales(P) @ marco["R"].T
    paredes = geo.buscar_paredes(Q, N, pared if pared.sum() > 2000 else np.isfinite(P).all(2) & ~suelo)
    des = np.array([-paredes.get("izquierda", 0.0), -paredes.get("fondo", 0.0), 0.0])   # origen: esquina izq-fondo
    marco["t"] = marco["t"] + des
    Q = Q + des
    paredes = {k: float(v + des[1 - _eje(k)]) for k, v in paredes.items()}
    log(f"  habitacion: camara a {marco['t'][2]:.2f} m, paredes {({k: round(v, 2) for k, v in paredes.items()})}")
    c = dict(Q=Q, N=N, marco=marco, f=f, W=W, H=H, paredes=paredes)
    e = {"W": W, "H": H, "f": f, "marco": {"R": marco["R"].tolist(), "t": marco["t"].tolist()}, "paredes": paredes,
         "calidad_suelo": float(marco["calidad_suelo"]), "techo": cfg["vision"]["altura_techo_m"], "objetos": [], "ventanas": []}
    for d in _con_maceta(dets):
        o = d["obj"]
        if o["ruta"] == "superficie" or o["plantilla"] == "armario":
            continue
        m = geo.cargar_mascara(d["mascara"])
        if o["ruta"] == "ventana":
            v = _ventana(d, m, c)
            if v:
                e["ventanas"].append(v)
            continue
        fn = {"tela": _tela, "plano": _plano}.get(o["ruta"]) or (_adosado if o["adosado"] and paredes else _libre)
        inst = fn(d, m, c)
        if inst:
            e["objetos"].append(_meta(inst, d))
    e["objetos"] += _armarios([d for d in dets if d["obj"]["plantilla"] == "armario"], c)
    _apoyos(e["objetos"], c)
    _numerar(e["objetos"])
    _ventanas_y_telas(e)
    _encajar(e)
    _limites(e)
    return e
