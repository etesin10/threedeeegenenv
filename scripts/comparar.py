"""Comparacion render <-> foto con la misma camara, e igualado automatico de luz y colores (sin LLM)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import geometria as geo
import materiales as mt
from comun import ARMARIOS


def lado_a_lado(ref: Path, render: Path, dst: Path, superponer=False) -> Path:
    """Imagen con la foto y el render juntos; con `superponer`, tambien la mezcla de los dos."""
    a, b = Image.open(ref).convert("RGB"), Image.open(render).convert("RGB")
    b = b.resize(a.size, Image.LANCZOS)
    vs = [a, b] + ([Image.blend(a, b, .5)] if superponer else [])
    h = Image.new("RGB", (sum(v.width for v in vs) + 8 * (len(vs) - 1), a.height), "white")
    x = 0
    for v in vs:
        h.paste(v, (x, 0))
        x += v.width + 8
    dst.parent.mkdir(parents=True, exist_ok=True)
    h.save(dst)
    return dst


def leer_ids(ruta: Path, tam) -> np.ndarray:
    """ids.png (un color plano por objeto) -> matriz con el numero de objeto de cada pixel; 0 es el fondo."""
    a = np.asarray(Image.open(ruta).convert("RGB").resize(tam, Image.NEAREST)).astype(float)
    d = np.rint(a / 255 * 15).astype(int)
    return d[..., 0] + 16 * d[..., 1] + 256 * d[..., 2]


def _sat(a: np.ndarray) -> np.ndarray:
    """Saturacion (0..1) de cada pixel."""
    return (a.max(-1) - a.min(-1)) / np.maximum(a.max(-1), .02)


def medir(ref: Path, render: Path, ids_png: Path, ids: dict, e: dict) -> dict:
    """Por objeto y superficie: color medio en la foto y en el render (zona comun) y solape de siluetas."""
    R = Image.open(render).convert("RGB")
    F = np.asarray(Image.open(ref).convert("RGB").resize(R.size, Image.LANCZOS)).astype(float) / 255
    R = np.asarray(R).astype(float) / 255
    I = leer_ids(ids_png, (R.shape[1], R.shape[0]))
    grupos: dict[str, np.ndarray] = {}
    for i, n in ids.items():
        grupos[n] = grupos.get(n, np.zeros(I.shape, bool)) | (I == int(i))
    por = {o["instancia"]: o for o in e["objetos"]}
    col, solape = {}, {}
    tapado = None
    ext = bool(e.get("exterior"))
    if ext:                                            # fachadas y suelos se comparan solo donde la foto no tiene nada delante
        tapado = np.zeros(I.shape, bool)
        for f in {o["mascara"] for o in e["objetos"]} | {str(f) for f in [Path(ids_png).parent / "cielo.png"] if f.exists()}:
            tapado |= np.asarray(Image.open(f).convert("L").resize((R.shape[1], R.shape[0]))) > 127
    for n, m in grupos.items():
        z = m
        if n in por:
            mf = np.asarray(Image.open(por[n]["mascara"]).convert("L").resize((R.shape[1], R.shape[0]))) > 127
            u = (m | mf).sum()
            solape[n] = round(float((m & mf).sum() / u), 3) if u else 0.0
            z = m & mf
        elif tapado is not None:
            z = m & ~tapado
        z = geo.erosionar(z, 1) if z.any() else z
        if n in por and por[n].get("ruta_real") == "trellis":   # el tinte no toca cromados ni blancos: que no cuenten
            s = z & (_sat(F) > .25) & (_sat(R) > .25)
            z = s if s.sum() > .25 * z.sum() else z
        if z.sum() >= 25:
            media = (lambda x: np.median(x, 0)) if ext and n.startswith("M_arq_") else (lambda x: x.mean(0))   # un rotulo o un reflejo no son la pared
            col[n] = {"foto": media(mt.a_lineal(F[z])), "render": media(mt.a_lineal(R[z])), "px": int(z.sum())}
    err = [(np.abs(mt.a_srgb(c["foto"]) - mt.a_srgb(c["render"])).mean(), c["px"] ** .5) for c in col.values()]
    return {"colores": col, "solape": solape, "solape_medio": round(float(np.mean(list(solape.values()) or [0])), 3),
            "error_color": round(float(np.average([a for a, _ in err], weights=[b for _, b in err])), 4) if err else 1.0,
            "foto": F, "render": R}


def resolver_luces(capas: dict[str, np.ndarray], foto: np.ndarray, zonas: list[tuple[str, np.ndarray]]) -> dict[str, float]:
    """Intensidad relativa de cada grupo de luz para que el REPARTO de luz sea el de la foto.

    El color propio de cada material es una incognita libre: solo cuenta como cambia la luz dentro del mismo material.
    capas: imagen lineal por grupo. zonas: (material, mascara). Todo a la misma resolucion.
    """
    from scipy.optimize import least_squares
    Y = np.array([.2126, .7152, .0722])
    ks = list(capas)
    L = [capas[k] @ Y for k in ks]
    P = mt.a_lineal(foto) @ Y
    H, W = P.shape
    filas, mats, pesos, obj = [], [], [], []
    yy, xx = np.mgrid[:H, :W]
    celda = (yy * 8 // H) * 8 + xx * 8 // W
    for n, m in zonas:
        for c in np.unique(celda[m]):
            z = m & (celda == c)
            if z.sum() >= 25:
                filas.append([float(np.median(l[z])) for l in L])
                obj.append(float(np.log(max(np.median(P[z]), 2e-3))))
                mats.append(n)
                pesos.append(z.sum() ** .25)
    if len(obj) < 8:
        return {k: 1.0 for k in ks}
    A, b, w = np.array(filas), np.array(obj), np.array(pesos)
    _, im = np.unique(mats, return_inverse=True)
    sw = np.bincount(im, w)

    def residuo(x):
        d = np.log(A @ np.exp(x) + 1e-4) - b
        d = d - (np.bincount(im, w * d) / sw)[im]       # fuera la media de cada material: eso es su color
        return np.concatenate([w * d, .12 * w.sum() ** .5 * x])
    x = least_squares(residuo, np.zeros(len(ks)), bounds=(np.log(.15), np.log(6)), loss="soft_l1").x
    a = np.exp(x)
    nivel = np.median(np.log(A.sum(1) + 1e-4) - np.log(A @ a + 1e-4))   # mismo nivel general: la exposicion va aparte
    return {k: float(v) for k, v in zip(ks, a * np.exp(nivel))}


def igualar_luces(c, e: dict, r: dict, ids: dict) -> dict[str, float]:
    """Ajusta en `e['luz']` la fuerza de cada grupo de luz, con las imagenes por grupo que deja montar_escena.py."""
    z = np.load(c.tmp / "luces.npz")
    capas = {k: z[k] for k in z.files}
    h, w = next(iter(capas.values())).shape[:2]
    foto = np.asarray(Image.fromarray((r["foto"] * 255).astype(np.uint8)).resize((w, h), Image.BOX)).astype(float) / 255
    I = leer_ids(c.tmp / "ids.png", (w, h))
    tipo = {o["instancia"]: "armario" if o["tipo"] in ARMARIOS else o["asset"] for o in e["objetos"]}
    por = {o["instancia"]: o for o in e["objetos"]}
    zonas = []
    for i, n in ids.items():
        m = I == int(i)
        if n.startswith("M_arq_exterior") or n == "M_arq_vidrio" or not m.any():
            continue
        if n in por:
            m &= np.asarray(Image.open(por[n]["mascara"]).convert("L").resize((w, h))) > 127
        zonas.append((tipo.get(n, n), m))
    f = resolver_luces(capas, foto, zonas)
    for k, v in f.items():
        lim = {"sol": (.7, 3), "cielo": (.4, 1.6)}.get(k, (.05, 12)) if e.get("exterior") else (.05, 12)   # fuera manda el sol
        e["luz"][k] = float(np.clip(e["luz"].get(k, 1.0) * v, *lim))
    return f


def corregir(c, e: dict, r: dict, primera: bool) -> bool:
    """Un paso de correccion: exposicion y tono global primero; luego el color de cada material por separado."""
    luz, col = e["luz"], r["colores"]
    if not col:
        return False
    w = np.array([v["px"] ** .5 for v in col.values()])
    q = np.array([np.log(np.maximum(v["foto"], 2e-3) / np.maximum(v["render"], 2e-3)) for v in col.values()])
    orden = np.argsort(q.mean(1))
    cw = np.cumsum(w[orden])
    g = float(q.mean(1)[orden][np.searchsorted(cw, cw[-1] / 2)])   # mediana ponderada
    luz["exposicion"] = float(np.clip(luz.get("exposicion", 0) + .8 * g / np.log(2), -4, 5))
    if primera and e.get("exterior"):                  # el sol ya tiene su color
        return True
    if primera:
        tono = np.average(q - q.mean(1, keepdims=True), axis=0, weights=w)
        for k, base in (("color_interior", [1, .93, .82]), ("color_ventana", [1, .90, .74])):
            x = np.array(luz.get(k, base)) * np.exp(.5 * tono)
            luz[k] = np.clip(x / x.max(), .25, 1).tolist()
        return True
    # color por material: lo que queda tras la exposicion global
    grupos, por = {}, {o["instancia"]: o for o in e["objetos"]}
    for n, v in col.items():
        q = np.log(np.maximum(v["foto"], 2e-3) / np.maximum(v["render"], 2e-3)) - g
        if n.startswith("M_arq_"):
            k = n[6:]
            m = e["materiales_arq"].get(k)
            if k.startswith("exterior") and m:          # lo que brilla fuera: se ajusta la emision, sin compensar la exposicion
                q = np.log(np.clip(v["foto"], 2e-3, .55) / np.maximum(v["render"], 2e-3)) - g   # por debajo del blanco, o se pierde el paisaje
                m["emision"] = float(np.clip(m.get("emision", 1) * np.exp(np.clip(q.mean() + .2 * g, -1, .5)), .05, 6))
            elif k not in ("vidrio", "interior_ed") and not k.startswith("dem_"):   # el suelo real no esta donde lo muestra la foto
                f = _factor(q)
                if np.abs(f - 1).max() >= .03:
                    _escalar(c, m, f, c.salida / "objetos" / "arquitectura" / "texturas")
        elif n in por and v["px"] >= 60 and por[n].get("clase") != "coche" and por[n]["plantilla"] != "arbol":   # pintura ya puesta; copas con cielo detras
            o = por[n]                                  # los muebles de un mismo juego comparten correccion
            clave = "armario" if o["tipo"] in ARMARIOS else o["tipo"] if o["ruta_real"] != "trellis" else o["asset"]
            grupos.setdefault(clave, []).append((o["asset"], v))
    cambios = {}
    for xs in grupos.values():
        w = [v["px"] for _, v in xs]                    # primero se promedia la luz y luego se divide: en lo oscuro el cociente es ruido
        foto, rend = (np.average([v[k] for _, v in xs], axis=0, weights=w) for k in ("foto", "render"))
        f = _factor(np.log(np.maximum(foto, 2e-3) / np.maximum(rend, 2e-3)) - g)
        if np.abs(f - 1).max() >= .03:
            cambios.update({a: f for a, *_ in xs})
    if cambios:
        tenir_glbs(c, e, cambios)
    return True


def _factor(q) -> np.ndarray:
    """Factor lineal por canal: la luminosidad se corrige casi entera; el matiz, con mas cautela."""
    return np.clip(np.exp(.8 * q.mean() + .6 * (q - q.mean())), .5, 1.8)


def _escalar(c, m: dict | None, f, d: Path):
    """Multiplica por `f` el color de un material de arquitectura, textura incluida."""
    if not m:
        return
    m["color"] = mt.a_srgb(mt.a_lineal(m["color"][:3]) * f).tolist()
    base = (m.get("tex") or {}).get("base")
    if base:
        p = Path(base)
        raiz = p.stem.split("__")[0]
        n = d / f"{raiz}__{mt._h(m['color'])}.jpg"
        d.mkdir(parents=True, exist_ok=True)
        t = mt.a_lineal(np.asarray(Image.open(p).convert("RGB")).astype(float) / 255) * f
        Image.fromarray((mt.a_srgb(t) * 255).astype(np.uint8)).save(n, quality=94)
        m["tex"]["base"] = str(n)


def tenir_glbs(c, e: dict, factores: dict[str, np.ndarray]):
    """Reexporta los assets con el color corregido. Cada ronda parte del GLB actual de la escena."""
    from comun import ROOT, blender, guardar_json
    lote = []
    for a, f in factores.items():
        o = next(o for o in e["objetos"] if o["asset"] == a)
        ac = np.array(o.get("tinte", [1, 1, 1])) * f
        lim = (.4, 6) if o["ruta_real"] == "trellis" else (.3, 3)
        nuevo = np.clip(ac, *lim)
        lum = float(np.exp(np.log(nuevo).mean()))
        if o["ruta_real"] == "trellis":                # el color ya viene de la foto: solo se matiza
            nuevo = lum * np.clip(nuevo / lum, .8, 1.25)
        f = nuevo / np.array(o.get("tinte", [1, 1, 1]))
        for k in e["objetos"]:
            if k["asset"] == a:
                k["tinte"] = nuevo.tolist()
        lote.append({"glb": o["glb"], "fbx": o["fbx"], "nombre": a, "factor": f.tolist(), "neutros": o["ruta_real"] == "trellis"})
    blender(c.cfg, ROOT / "scripts" / "blender" / "tenir.py", guardar_json(c.tmp / "tinte.json", lote), log_nombre=f"tinte_{c.nombre}")
