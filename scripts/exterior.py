"""Escenas de exterior: de mascaras + mapa de puntos a terreno, edificios, vegetacion, coches y cielo. Sin LLM.

Mismo marco que los interiores (Z arriba, suelo en z=0, +Y hacia el fondo, metros) y el mismo `escena.json`, con
"exterior": {terreno, edificios, losas, cielo}. Lo que se repite (plantas, rocas, coches) son instancias de pocos modelos.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage

import geometria as geo
import materiales as mt
from comun import slug
from disposicion import _borde, rayo_plano

# tipo: (consulta para SAM 3, maximo, clase, modelo, medidas tipicas cm, ventaja al repartir pixeles)
VOCABULARIO = {
    "cielo": ("sky", 1, "zona", None, None, 0), "asfalto": ("asphalt parking lot", 2, "zona", None, None, 0), "calle": ("road", 2, "zona", None, None, 0),
    "cesped": ("grass", 4, "zona", None, None, 0), "tierra": ("soil", 4, "zona", None, None, 0), "acera": ("sidewalk", 2, "zona", None, None, 0),
    "bordillo": ("curb", 4, "zona", None, None, 0), "sendero": ("stone path", 2, "zona", None, None, 0), "grava": ("gravel", 2, "zona", None, None, 0),
    "edificio": ("building", 6, "edificio", None, None, 0), "ventana": ("window", 30, "hueco", None, None, 0),
    "porton": ("garage door", 4, "hueco", None, None, .1), "puerta": ("door", 4, "hueco", None, None, 0),
    "coche": ("car", 24, "coche", "turismo", [182, 455, 146], 0), "suv": ("suv", 12, "coche", "suv", [188, 465, 170], 0),
    "pickup": ("pickup truck", 4, "coche", "pickup", [200, 560, 185], .1),
    "conifera": ("conifer tree", 8, "planta", "conifera", [350, 350, 800], .15), "arbol": ("tree", 12, "planta", "arbol", [400, 400, 600], 0),
    "arbusto": ("bush", 40, "planta", "arbusto", [90, 90, 70], 0), "arbusto_flor": ("flowering shrub", 20, "planta", "arbusto", [70, 70, 50], .08),
    "lavanda": ("lavender", 12, "planta", "mata", [110, 100, 70], .12), "mata": ("ornamental grass", 20, "planta", "mata", [60, 60, 40], .05),
    "seto": ("hedge", 8, "planta", "arbusto", [200, 90, 90], -.05),
    "roca": ("boulder", 40, "roca", "roca", [70, 50, 45], 0), "losa": ("paving stone", 40, "losa", None, None, 0),
    "senal": ("sign post", 6, "poste", "senal", [35, 5, 180], 0),
    "agua": ("water", 3, "zona", None, None, 0),
    "puente": ("bridge", 2, "puente", None, None, .3),
    "montana": ("mountain", 3, "lejos", None, None, .3), "bosque": ("forest", 3, "lejos", None, None, 0),
}
SUELOS = {"calle": "asfalto", "asfalto": "asfalto", "cesped": "cesped", "tierra": "tierra", "acera": "acera", "bordillo": "acera", "sendero": "tierra", "grava": "grava",
          "agua": "agua"}
CLASES = ["asfalto", "cesped", "tierra", "acera", "grava", "agua"]                     # orden de los indices del mapa de terreno
PALABRAS_EXT = re.compile(r"\b(exterior|jardin|jardín|calle|edificio|fachada|parque|bosque|aparcamiento|carretera|plaza|playa|"
                          r"outdoor|street|building|facade|park|forest|parking|road|courtyard)\b", re.I)
PINTURAS = {"blanco": [.80, .80, .79], "plata": [.56, .57, .58], "gris": [.28, .29, .31], "negro": [.05, .05, .055], "rojo": [.55, .05, .06],
            "azul": [.10, .20, .42], "verde": [.10, .26, .16], "beige": [.55, .48, .38]}


def vocabulario() -> list[dict]:
    """Los mismos campos que la lista de interiores, para poder reutilizar la segmentacion."""
    return [{"id": t, "nombre": t, "tipo": t, "consulta": c, "max": n, "clase": cl, "modelo": mo, "ruta": "zona", "plantilla": None,
             "apoyo": "suelo", "medidas_cm": med or [100, 100, 100], "descripcion": c, "ventaja": v, "unico": False, "mira_a": None, "adosado": False}
            for t, (c, n, cl, mo, med, v) in VOCABULARIO.items()]


def es_exterior(dets_cielo: list[dict], H: int, W: int) -> bool:
    """Cielo que toca el borde de arriba a lo ancho y ocupa una buena parte de la foto: no es una ventana."""
    u = np.zeros((H, W), bool)
    for d in dets_cielo:
        if d["puntuacion"] >= .6:
            u |= geo.cargar_mascara(d["mascara"])
    return bool(u.mean() > .08 and u[:4].any(0).mean() > .35)


# ------------------------------------------------------------------ reparto de detecciones
MINIMO = {"zona": .45, "edificio": .45, "hueco": .5, "coche": .5, "planta": .5, "roca": .5, "losa": .5, "poste": .6, "extra": .6,
           "puente": .45, "lejos": .45}
GRUPO = {"coche": 0, "planta": 1, "roca": 2, "losa": 3, "hueco": 4, "edificio": 5, "poste": 6, "extra": 7, "puente": 8, "lejos": 9}


def repartir(dets: list[dict], objs: list[dict]) -> list[dict]:
    """Cada region, un solo objeto: gana la mejor puntuacion (con ventaja para los nombres mas concretos)."""
    por = {o["consulta"]: o for o in objs}
    ds = [{**d, "obj": por[d["etiqueta"]]} for d in dets if d["etiqueta"] in por]
    ds = [d for d in ds if d["puntuacion"] >= MINIMO[d["obj"]["clase"]]]
    res, libres = [d for d in ds if d["obj"]["clase"] == "zona"], []
    masc: dict[str, np.ndarray] = {}
    for d in sorted((d for d in ds if d["obj"]["clase"] != "zona"), key=lambda d: -(d["puntuacion"] + d["obj"]["ventaja"])):
        m = masc[d["mascara"]] = geo.cargar_mascara(d["mascara"])
        a, g = m.sum(), GRUPO[d["obj"]["clase"]]
        malo = False
        for e in libres:
            me, ge = masc[e["mascara"]], GRUPO[e["obj"]["clase"]]
            inter = (m & me).sum()
            if not inter:
                continue
            if (g == ge and inter > .5 * min(a, me.sum())) or ({g, ge} in ({1, 2}, {0, 1}, {0, 4}, {3, 4}, {2, 3}) and inter > .6 * a) \
                    or inter > .75 * (m | me).sum() or (g == 7 and inter > .6 * a):
                malo = True
                break
        if not malo:
            libres.append(d)
    todo = [(d, geo.cargar_mascara(d["mascara"])) for d in ds if d["obj"]["tipo"] == "suv" and d["puntuacion"] >= .55]
    for d in libres:                                   # "car" gana siempre a "suv": si el mismo coche tambien es suv, lo es
        if d["obj"]["tipo"] == "coche" and any((m & masc[d["mascara"]]).sum() > .7 * (m | masc[d["mascara"]]).sum() for _, m in todo):
            d["obj"] = next(o for o in objs if o["tipo"] == "suv")
    return res + libres


# ------------------------------------------------------------------ construccion
class Vista:
    """Foto + puntos en el marco de la escena, con la altura del terreno z(y)."""

    def __init__(self, P, f, marco, img):
        """P: mapa de puntos de la foto; f: focal en pixeles; marco: ejes y posicion de la camara."""
        self.H, self.W = P.shape[:2]
        self.f, self.marco, self.img = f, marco, img
        self.Q, self.N = geo.a_habitacion(P, marco), geo.normales(P) @ marco["R"].T
        self.ok = np.isfinite(self.Q).all(2)
        self.perfil = np.array([[0.0, 0.0], [1000.0, 0.0]])
        self.c = dict(Q=self.Q, N=self.N, marco=marco, f=f, W=self.W, H=self.H, paredes={})

    def medir_perfil(self, suelo, tope):
        """Altura del terreno segun la distancia (la mediana por franjas, suavizada)."""
        q = self.Q[geo.erosionar(suelo, 2) & self.ok]
        bordes = np.concatenate([np.arange(0, 12, .8), np.arange(12, max(tope, 13), 2.5)])
        ys, zs = [], []
        for a, b in zip(bordes, bordes[1:]):
            s = q[(q[:, 1] >= a) & (q[:, 1] < b), 2]
            if len(s) > 60:
                ys.append((a + b) / 2)
                zs.append(float(np.median(s)))
        if len(ys) >= 3:
            zs = ndimage.gaussian_filter1d(np.array(zs), 1.2, mode="nearest")
            self.perfil = np.column_stack([ys, np.where(np.abs(zs) < .05, 0, zs)])

    def z(self, y):
        """Altura del terreno a la distancia `y`."""
        return np.interp(y, self.perfil[:, 0], self.perfil[:, 1])

    def al_suelo(self, u, v) -> np.ndarray:
        """Pixeles -> puntos del terreno."""
        b = rayo_plano(u, v, self.c, 2, 0.0)
        t = np.asarray(self.marco["t"])
        p = b
        for _ in range(6):
            z = self.z(p[..., 1])
            p = t + (b - t) * ((z - t[2]) / -t[2])[..., None]
        return p


def construir(P: np.ndarray, f: float, dets: list[dict], cfg: dict, img: np.ndarray, log=print) -> dict:
    """Mapa de puntos + detecciones -> descripcion del exterior (escena.json): terreno, edificios, losas y objetos."""
    H, W = P.shape[:2]

    def union(*ts):
        u = np.zeros((H, W), bool)
        for d in dets:
            if d["obj"]["tipo"] in ts:
                u |= geo.cargar_mascara(d["mascara"])
        return u
    eds = sorted((d for d in dets if d["obj"]["clase"] == "edificio"), key=lambda d: -d["area"])
    estructura = union(*[t for t, x in VOCABULARIO.items() if x[2] in ("puente", "lejos")])   # el tablero de un puente suele responder a "road"
    suelo = union(*SUELOS) & ~estructura
    ed = geo.cargar_mascara(eds[0]["mascara"]) if eds else None
    marco = geo.marco_habitacion(P, suelo, ed)
    v = Vista(P, f, marco, img)
    tope = float(np.nanpercentile(v.Q[..., 1][ed & v.ok], 5)) if ed is not None else 40.0
    v.medir_perfil(suelo & (np.nan_to_num(v.Q[..., 1], nan=1e9) < tope + 2), tope)
    log(f"  exterior: camara a {marco['t'][2]:.2f} m, {len(eds)} edificio(s), el mas grande a {tope:.0f} m")
    estorbos = union(*[t for t, x in VOCABULARIO.items() if x[2] in ("coche", "planta", "roca", "poste")])
    huecos = [d for d in dets if d["obj"]["clase"] == "hueco"]
    edificios = [b for i, d in enumerate(eds[:6]) if (b := _edificio(d, v, huecos, estorbos, principal=i == 0, n=i))]
    puentes = [b for i, d in enumerate(d for d in dets if d["obj"]["clase"] == "puente") if (b := _puente(d, v, i, cfg.get("params_puente")))]
    estructura = union(*[t for t, x in VOCABULARIO.items() if x[2] == "lejos"])    # un "puente" que no se sostiene como tal vuelve a ser suelo
    for b in puentes:
        estructura |= geo.cargar_mascara(b["mascara"])
    foto = cfg.get("texturas_foto", True)            # False: nada de la escena sale de los pixeles de la propia foto
    objs, lejanos = _objetos(dets, v, edificios, estructura, union(*[t for t, c in SUELOS.items() if c in SUELO_FOTO]) if foto else None,
                              LEJOS_FICHA if foto else float("inf"))
    fondos = [b for i, d in enumerate(d for d in dets if d["obj"]["clase"] == "lejos") if (b := _fondo(d, v, i, relieve=not foto))]
    prof_lejos = float(np.median([b["prof"] for b in fondos])) if fondos else 2 * LEJOS_FICHA
    if foto:
        fondos += [b for i, (d, y) in enumerate(lejanos) if (b := _fondo(d, v, len(fondos) + i, y if y > LEJOS_FICHA else prof_lejos))]
    det_cielo = max((d for d in dets if d["obj"]["tipo"] == "cielo"), key=lambda d: d["area"], default=None)
    nublado = False
    if det_cielo is not None:
        s = img[geo.cargar_mascara(det_cielo["mascara"])].astype(float) / 255
        nublado = bool(len(s) > 500 and (s.max(1) - s.min(1)).mean() < .07 and s.mean() > .5)   # gris y luminoso: luz suave, sin sol
    if puentes or fondos:
        log(f"  {len(puentes)} puente(s), {len(fondos)} fondo(s) lejano(s)")
    e = {"W": W, "H": H, "f": f, "marco": {"R": marco["R"].tolist(), "t": marco["t"].tolist()}, "paredes": {}, "ventanas": [],
         "calidad_suelo": float(marco["calidad_suelo"]), "techo": 0.0, "objetos": objs}
    ter = _terreno(dets, v, edificios, estructura, max([b["prof"] for b in fondos if b["prof"] < 400] + [0.0]))
    L = ter["limites"]
    e["limites"] = {"x0": L[0], "x1": L[1], "y0": L[2], "y1": L[3]}
    e["exterior"] = {"terreno": ter, "edificios": edificios, "losas": _losas(dets, v), "puentes": puentes, "fondos": fondos,
                     "nublado": nublado}
    e["centro"] = [float(np.median([o["pos"][0] for o in objs] or [0])), min(tope * .5, 14.0), 1.5]
    return e


# ------------------------------------------------------------------ edificios
EJES = {"frente": (1, -1), "mira_der": (0, 1), "mira_izq": (0, -1)}            # (eje de la normal, signo)


def _edificio(d, v: Vista, huecos, estorbos, principal: bool, n: int) -> dict | None:
    """Fachadas = planos verticales; cada una da un volumen con el perfil de su borde superior."""
    m = geo.cargar_mascara(d["mascara"])
    me = geo.erosionar(m, 2) & v.ok
    q, nn = v.Q[me], v.N[me]
    if len(q) < 150:
        return None
    vol, total = [], len(q)
    for cara, (eje, sg) in EJES.items():
        s = nn[:, eje] * sg > .75
        if s.sum() < max(120, .06 * total):
            continue
        x = q[s][:, eje]
        paso, sep = (.25, 1.6) if principal else (.6, 6.0)
        h, b = np.histogram(x, np.arange(np.percentile(x, .5) - paso, np.percentile(x, 99.5) + 2 * paso, paso))
        h = ndimage.gaussian_filter1d(h.astype(float), 1.5)
        picos: list[float] = []
        for i in np.argsort(-h):
            if h[i] < .07 * h.max() and picos:
                break
            if all(abs(b[i] - p) > sep for p in picos):
                picos.append(float(b[i] + paso / 2))
        for p in picos[:5 if principal else 2]:
            y = _volumen(v, me, cara, eje, sg, p, sep * .6, principal)
            if y:
                vol.append(y)
    if principal:
        vol = [y for y in vol if y["px"] > .012 * total]
    vol.sort(key=lambda y: -y["px"])
    unicos: list[dict] = []                            # el mismo muro visto como dos planos: queda el que mas se ve
    for y in vol:
        if not any(z["cara"] == y["cara"] and abs(z["plano"] - y["plano"]) < (2.6 if principal else 7)
                   and min(z["u1"], y["u1"]) - max(z["u0"], y["u0"]) > .6 * (y["u1"] - y["u0"]) for z in unicos):
            unicos.append(y)
    vol = unicos
    if not principal:                                  # al fondo: la cara que mas se ve y, si acaso, otra
        vol = vol[:2]
    if not vol:
        return None
    frentes = sorted((y for y in vol if y["cara"] == "frente"), key=lambda y: y["plano"])
    for y in vol:
        y["fondo"] = float(np.clip(.6 * (y["u1"] - y["u0"]), 5, 16))
        if y in frentes:                               # llega hasta la fachada siguiente que lo toca por detras
            sig = [z["plano"] for z in frentes if z["plano"] > y["plano"] + 1 and z["u0"] < y["u1"] and z["u1"] > y["u0"]]
            y["fondo"] = float(sig[0] - y["plano"]) + .05 if sig else y["fondo"]
            if y["plano"] > frentes[0]["plano"] and y["z_base"] > 4:   # planta retranqueada: apoya en el tejado de delante
                y["z0"] = y["z_base"] - .6
    res = {"id": f"edificio_{n + 1}", "principal": principal, "volumenes": vol, "huecos": [], "mascara": d["mascara"]}
    if principal:
        for h in huecos:
            hm = geo.cargar_mascara(h["mascara"])
            if (hm & ndimage.binary_dilation(m, iterations=3)).sum() < .6 * hm.sum():
                continue
            g = _hueco(h, hm, v, vol)
            if g and not any(_solape(g, k) > .35 for k in res["huecos"]):
                res["huecos"].append(g)
        for y in vol:
            _segmentos(y, v, m & ~estorbos, res["huecos"])
        _igualar(res["huecos"])
    return res


def _pix(m, v, eje, plano):
    """Pixeles de la mascara llevados al plano vertical: (a lo largo, z)."""
    ys, xs = np.where(m)
    p = rayo_plano(xs + .5, ys + .5, v.c, eje, plano)
    return p[:, 1 - eje], p[:, 2]


def _volumen(v, me, cara, eje, sg, plano, tol, principal):
    """Un plano de fachada -> cuerpo del edificio: de u0 a u1, con el perfil de su borde superior. None si es muy pequeno."""
    s = me & (np.abs(np.nan_to_num(v.Q[..., eje], nan=1e9) - plano) < tol) & (v.N[..., eje] * sg > .5)
    s = ndimage.binary_opening(s, iterations=1)
    if s.sum() < 100:
        return None
    u, z = _pix(s, v, eje, plano)
    u0, u1 = np.percentile(u, [.4, 99.6])
    if u1 - u0 < 1.2:
        return None
    n = int(np.clip((u1 - u0) / .4, 6, 160))
    k = np.clip(((u - u0) / (u1 - u0) * n).astype(int), 0, n - 1)
    top = np.array([np.percentile(z[k == i], 99) if (k == i).sum() > 3 else np.nan for i in range(n)])
    c = u0 + (np.arange(n) + .5) * (u1 - u0) / n
    hay = np.isfinite(top)
    # un arbol por delante corta el borde: los valles del perfil se saltan
    env = ndimage.maximum_filter1d(np.where(hay, top, -9), max(3, int(5 / ((u1 - u0) / n))))
    hay &= np.where(hay, top, -9) > env - .7
    if hay.sum() < 3:
        return None
    perfil = np.interp(c, c[hay], ndimage.median_filter(top[hay], 5, mode="nearest"))
    pts = _simplificar(np.column_stack([np.r_[u0, c[1:-1], u1], perfil]), .15 if principal else .6)
    return {"cara": cara, "plano": float(plano), "u0": float(u0), "u1": float(u1), "perfil": pts.tolist(), "z0": None,
            "z_base": float(np.percentile(z, 2)), "px": int(s.sum())}


def _simplificar(p, tol):
    """Douglas-Peucker."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    d = np.abs(p[:, 1] - np.interp(p[:, 0], [a[0], b[0]], [a[1], b[1]]))
    i = int(d.argmax())
    if d[i] < tol or i in (0, len(p) - 1):
        return np.array([a, b])
    return np.concatenate([_simplificar(p[:i + 1], tol)[:-1], _simplificar(p[i:], tol)])


def _solape(a, b):
    """Parte del hueco menor que tapa el otro (0 si estan en fachadas distintas)."""
    if a["vol"] != b["vol"]:
        return 0
    i = max(0, min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])) * max(0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]))
    return i / min((a["u1"] - a["u0"]) * (a["z1"] - a["z0"]), (b["u1"] - b["u0"]) * (b["z1"] - b["z0"]))


def _hueco(h, hm, v, vol):
    """Ventana, puerta o porton: rectangulo sobre la fachada a la que pertenece."""
    q = v.Q[geo.erosionar(hm, 1) & v.ok]
    if len(q) < 15:
        return None
    cen, mejor = np.median(q, 0), None
    for k, y in enumerate(vol):
        eje = EJES[y["cara"]][0]
        if y["u0"] - .5 < cen[1 - eje] < y["u1"] + .5:
            dis = abs(cen[eje] - y["plano"])
            if mejor is None or dis < mejor[0]:
                mejor = (dis, k, eje)
    if not mejor or mejor[0] > 2.5:
        return None
    y = vol[mejor[1]]
    u, z = _pix(hm, v, mejor[2], y["plano"])
    (u0, u1), (z0, z1) = np.percentile(u, [2, 98]), np.percentile(z, [2, 98])
    techo = float(np.interp((u0 + u1) / 2, *np.array(y["perfil"]).T))
    u0, u1, z1 = max(u0, y["u0"] + .12), min(u1, y["u1"] - .12), min(z1, techo - .25)
    if u1 - u0 < .4 or z1 - z0 < .4:
        return None
    t = h["obj"]["tipo"]
    return {"vol": mejor[1], "tipo": t, "u0": float(u0), "u1": float(u1), "z0": float(z0), "z1": float(z1),
            "color": mt.color_mascara(v.img, hm), "mascara": h["mascara"]}


def _igualar(hs):
    """Las ventanas de una misma planta comparten alturas, como en un edificio de verdad."""
    for k in {h["vol"] for h in hs}:
        pend = [h for h in hs if h["vol"] == k and h["tipo"] == "ventana"]
        while pend:
            c = (pend[0]["z0"] + pend[0]["z1"]) / 2
            fila = [h for h in pend if abs((h["z0"] + h["z1"]) / 2 - c) < .6]
            z0, z1 = np.median([h["z0"] for h in fila]), np.median([h["z1"] for h in fila])
            for h in fila:
                if abs(h["z0"] - z0) < .5 and abs(h["z1"] - z1) < .5:
                    h["z0"], h["z1"] = float(z0), float(z1)
            pend = [h for h in pend if not any(h is x for x in fila)]


def _segmentos(y, v, mm, huecos):
    """Tramos de fachada con colores claramente distintos (p. ej. madera nueva y madera envejecida)."""
    eje = EJES[y["cara"]][0]
    s = mm & (np.abs(np.nan_to_num(v.Q[..., eje], nan=1e9) - y["plano"]) < 1.2)
    for h in huecos:
        s &= ~ndimage.binary_dilation(geo.cargar_mascara(h["mascara"]), iterations=3)
    s = geo.erosionar(s, 2)
    u, z = _pix(s, v, eje, y["plano"])
    col = v.img[s].astype(float) / 255
    y["segmentos"] = [{"u0": y["u0"], "u1": y["u1"], "color": np.median(col, 0).tolist() if len(col) else [.5, .45, .4]}]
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
    if g > .10:                                        # el corte que mejor separa dos acabados
        c = y["u0"] + i * (y["u1"] - y["u0"]) / n
        y["segmentos"] = [{"u0": a, "u1": b_, "color": np.median(col[(u >= a) & (u < b_)], 0).tolist()} for a, b_ in ((y["u0"], c), (c, y["u1"]))]


# ------------------------------------------------------------------ objetos sueltos
LEJOS_FICHA = 45.0      # m: a partir de aqui un objeto suelto es una ficha con su foto (ocupa pocos pixeles y solo se ve desde la camara)


SUELO_FOTO = ("grava", "tierra", "agua")     # suelos con la propia foto como textura (ver escena._suelo_foto)


def _objetos(dets, v: Vista, edificios, estructura=None, suelo_foto=None, lejos_ficha=LEJOS_FICHA) -> tuple[list[dict], list[tuple[dict, float]]]:
    """Coloca lo que hay suelto sobre el terreno (coches, plantas, rocas, postes...) y reparte los modelos.
    Los lejanos se devuelven aparte, con su distancia, para hacerlos fichas con la foto."""
    objs, lejos = [], []
    muros = [y for b in edificios for y in b["volumenes"] if b["principal"] and y["cara"] == "frente"]
    for d in dets:
        o = d["obj"]
        fn = {"coche": _coche, "planta": _planta, "roca": _roca, "poste": _poste, "extra": _extra}.get(o["clase"])
        if not fn:
            continue
        m = geo.cargar_mascara(d["mascara"])
        q = v.Q[geo.erosionar(m, 2) & v.ok]
        if estructura is not None:                     # un arbol visto a traves de una barandilla: esos puntos no son del arbol
            q_ = v.Q[geo.erosionar(m & ~estructura, 2) & v.ok]
            q = q_ if len(q_) >= max(12, .25 * len(q)) else q
        if len(q) < 12:
            continue
        x0, y0, x1, y1 = d["bbox"]
        yc = float(np.percentile(q[:, 1], 30))
        if o["clase"] == "roca" and suelo_foto is not None and _piedra_pequena(d["bbox"], yc, v, suelo_foto):
            continue                                  # la foto del suelo ya la muestra, a su tamano real
        if o["clase"] != "extra" and (yc > lejos_ficha or _detras(m, estructura, d["bbox"])):
            lejos.append((d, yc))
            continue
        pie = v.al_suelo([(x0 + x1) / 2], [y1 - .5])[0]
        if o["clase"] != "coche" and 0 < pie[1] and abs(pie[1] - yc) < .3 * yc + .4:
            yc = float(pie[1])                         # se ve donde toca el suelo: manda ese pixel
        p = rayo_plano([x0, x1, (x0 + x1) / 2, (x0 + x1) / 2], [(y0 + y1) / 2, (y0 + y1) / 2, y0, y1], v.c, 1, yc)
        ancho, alto = float(p[1, 0] - p[0, 0]), float(p[2, 2] - v.z(yc))
        base = {"tipo": o["tipo"], "objeto": o["id"], "ruta": "plantilla", "plantilla": o["modelo"], "apoyo": "suelo", "mascara": d["mascara"],
                "bbox": d["bbox"], "puntuacion": d["puntuacion"], "area": d["area"], "unico": False, "mira_a": None, "descripcion": o["descripcion"],
                "consulta": o["consulta"], "clase": o["clase"], "giro": 0.0}
        for r in fn(base, o, v, m, q, yc, p, ancho, alto, mt.color_mascara(v.img, m)):
            r["pos"][2] = float(v.z(r["pos"][1]))
            if o["clase"] != "coche" or not any(y["plano"] - .3 < r["pos"][1] < y["plano"] + y["fondo"] and y["u0"] - 1 < r["pos"][0] < y["u1"] + 1 for y in muros):
                objs.append(r)
    _modelos(objs)
    n: dict[str, int] = {}
    for o in objs:
        n[o["asset"]] = n.get(o["asset"], 0) + 1
        o["instancia"] = f"{o['asset']}_{n[o['asset']]}"
    return objs, lejos


def _piedra_pequena(bbox, y, v: Vista, suelo) -> bool:
    """Una piedra de menos de 70 cm sobre grava o tierra: un canto mas del suelo."""
    x0, _, x1, y1 = (int(a) for a in bbox)
    w = (x1 - x0) * y / v.f
    anillo = suelo[min(y1 + 3, suelo.shape[0] - 1), max(x0 - 5, 0):x1 + 5]
    return bool(w < .7 and anillo.size and anillo.mean() > .5)


def _detras(m, estructura, bbox) -> bool:
    """Detras del puente: justo debajo de la mascara esta la estructura, no el suelo."""
    if estructura is None:
        return False
    x0, _, x1, y1 = (int(a) for a in bbox)
    debajo = estructura[min(y1 + 2, estructura.shape[0] - 1), x0:x1]
    return bool(debajo.size and debajo.mean() > .6)


def _planta(base, o, v, m, q, yc, p, ancho, alto, col):
    """Un arbol es una instancia; una masa de arbustos se llena con varias plantas iguales."""
    if alto < .12 or ancho < .1:
        return []
    t, b = o["tipo"], _borde(base["bbox"], v.W, v.H)
    alto = max(alto, .15)
    if t in ("conifera", "arbol"):
        if b["izq"] or b["der"]:
            ancho = max(ancho, .55 * alto)
        cx = float((p[0, 0] + p[1, 0]) / 2)
        if t == "arbol":                               # el tronco dice donde esta, no la copa
            ys, xs = np.where(m)
            bajo = ys > ys.max() - .1 * (ys.max() - ys.min())
            cx = float(rayo_plano([np.median(xs[bajo])], [ys.max()], v.c, 1, yc)[0, 0])
        w = min(ancho, alto)
        return [{**base, "pos": [cx, yc + .12 * w, 0.0], "medidas": [w, w, alto * (1.1 if b["arr"] else 1)], "color": col,
                 "cobertura": float(m.sum() / max(m.any(1).sum() * m.any(0).sum(), 1))}]
    relleno = float(m.sum() / max(m.any(1).sum() * m.any(0).sum(), 1))
    if t in ("arbusto", "arbusto_flor", "seto") and relleno < .7 and alto >= 1.8:
        t, base = "arbolillo", {**base, "tipo": "arbolillo", "plantilla": "arbol"}       # unos tallos finos con hojas: un arbol joven, no una bola
        return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc, 0.0], "medidas": [ancho * .8, ancho * .8, alto], "color": col, "cobertura": relleno}]
    if t == "arbusto" and _hoja_fina(v.img, m):        # hojas largas y de pie (lavanda sin flor, agapantos...)
        t, base = "mata_fina", {**base, "tipo": "mata_fina", "plantilla": "mata"}
    # masas alargadas: varias plantas iguales en fila, con fondo
    prof = float(np.clip(np.percentile(q[:, 1], 92) - yc, .3 * min(ancho, alto), 1.4 * ancho))
    lado = float(np.clip(1.5 * alto, .25, 1.6))
    nx, ny = max(1, round(ancho / lado)), int(np.clip(round(prof / (lado * .9)), 1, 4))
    w = ancho / nx * (1.25 if nx > 1 else 1.0)
    rng = np.random.default_rng(int(base["bbox"][0]))
    xs = np.linspace(p[0, 0] + w / 2, p[1, 0] - w / 2, nx) if nx > 1 else [(p[0, 0] + p[1, 0]) / 2]
    res = []
    for j in range(ny):
        for x in xs:
            y = yc + lado * .45 + j * lado * .85
            uu, vv = geo.proyectar(np.array([[x, y, v.z(y) + alto * .5]]), v.marco, v.f, v.W, v.H)[0, :2]
            uu, vv = int(np.clip(uu, 0, v.W - 1)), int(np.clip(vv, 0, v.H - 1))
            if nx * ny > 1 and not m[max(0, vv - 6):vv + 7, max(0, uu - 6):uu + 7].any():
                continue                               # aqui la foto no ensena planta
            h = alto
            if nx > 1 and m[:, uu].any():              # altura local: borde superior de la mascara en esa columna
                h = float(np.clip(rayo_plano([uu], [np.argmax(m[:, uu])], v.c, 1, y)[0, 2] - v.z(y), .45 * alto, 1.15 * alto))
            k = float(rng.uniform(.92, 1.08))
            res.append({**base, "pos": [float(x), float(y), 0.0], "medidas": [w * k, (max(w, .8 * lado) if nx * ny > 1 else min(w, 1.3 * lado)) * k, h],
                        "giro": float(rng.uniform(0, 6.28)) if t != "seto" else 0.0, "color": col})
    return res


def _hoja_fina(img, m) -> bool:
    """Las hojas verticales dan mas contraste a lo ancho que a lo alto."""
    e = geo.erosionar(m, 3)
    if e.sum() < 900:
        return False
    g = img.astype(float).mean(2)
    return bool(np.abs(ndimage.sobel(g, 1))[e].mean() > .94 * np.abs(ndimage.sobel(g, 0))[e].mean())


def _roca(base, o, v, m, q, yc, p, ancho, alto, col):
    """Una roca medida por su silueta."""
    if ancho < .15:
        return []
    return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc + .3 * ancho, 0.0],
             "medidas": [ancho * 1.04, float(np.clip(.75 * ancho, .2, 1.2)), float(np.clip(alto, .12, 1.4))], "color": col}]


def _poste(base, o, v, m, q, yc, p, ancho, alto, col):
    """Una senal: el ancho sale de su placa, no del poste."""
    if not .8 < alto < 5:
        return []
    y0, y1 = base["bbox"][1], base["bbox"][3]
    placa = m[y0:y0 + max(2, (y1 - y0) // 4)]
    ancho = float(np.percentile(placa.sum(1), 80) / v.f * yc)
    return [{**base, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc, 0.0], "medidas": [float(np.clip(ancho, .2, .8)), .05, alto], "color": col}]


def _extra(base, o, v, m, q, yc, p, ancho, alto, col):
    """Lo que el LLM vio y el vocabulario no conoce."""
    if ancho < .1 or alto < .1:
        return []
    return [{**base, "ruta": "trellis", "plantilla": None, "pos": [float((p[0, 0] + p[1, 0]) / 2), yc + .3 * ancho, 0.0],
             "medidas": [ancho, min(ancho, 2.0), alto], "color": col}]


def _coche(base, o, v, m, q, yc, p, ancho, alto, col):
    """Un coche a tamano real de su tipo, con el color de pintura que se ve."""
    cen = np.median(q, 0)[:2]
    x0, y0, x1, y1 = base["bbox"]
    d = v.f * o["medidas_cm"][2] / 100 / max(y1 - y0, 1)
    if d > 1.8 * cen[1]:                               # visto entre ramas: la profundidad es la del arbol, manda el tamano
        cen = rayo_plano([(x0 + x1) / 2], [(y0 + y1) / 2], v.c, 1, float(d))[0, :2]
    r = cen - np.asarray(v.marco["t"])[:2]
    cen = cen + r / max(np.linalg.norm(r), 1e-6) * .9   # solo se ve la cara cercana
    return [{**base, "ruta": "trellis", "plantilla": None, "pos": [float(cen[0]), float(cen[1]), 0.0],
             "medidas": [x / 100 for x in o["medidas_cm"]], "pintura": color_coche(v.img, m)}]


def color_coche(img, m) -> str:
    """Color de la carroceria, sin ruedas ni cristales."""
    me = geo.erosionar(m, 2)
    ys = np.where(me)[0]
    p = img[me].astype(float)[ys < np.percentile(ys, 78)] / 255
    rojo = (p[:, 0] > 1.25 * p[:, 1]) & (p[:, 0] > 1.25 * p[:, 2]) & (p[:, 0] > .3)
    if rojo.mean() > .28:
        return "rojo"
    l = p.max(1)
    c = np.median(p[l >= np.percentile(l, 50)], 0)
    if (c.max() - c.min()) / max(c.max(), .02) > .38:
        return ("verde", "azul")[int(c.argmax() == 2)] if c.argmax() else "beige"
    v = c.mean()
    return "blanco" if v > .72 else "plata" if v > .50 else "gris" if v > .27 else "negro"


def _modelos(objs):
    """Pocos modelos para muchas instancias: por tipo y por color dominante."""
    from scipy.cluster.vq import kmeans2
    grupos: dict[str, list[dict]] = {}
    for o in objs:
        if o["clase"] == "planta":
            grupos.setdefault(o["tipo"] + ("_bajo" if o["plantilla"] == "arbol" and o["medidas"][2] < 3 else ""), []).append(o)
        elif o["clase"] == "roca":
            i = int(o["bbox"][0] * 7 + o["bbox"][1]) % 4
            o["asset"], o["params"] = f"roca_{'abcd'[i]}", {"semilla": i + 1}
        elif o["clase"] == "coche":
            o["asset"] = f"coche_{VOCABULARIO[o['tipo']][3]}"
        else:
            o["asset"] = slug(o["objeto"])
    for g, xs in grupos.items():
        C = np.array([o["color"] for o in xs])
        if xs[0]["plantilla"] == "conifera":           # cada ejemplar a la vista, con su silueta
            k = min(len(xs), 2)
            et = np.arange(len(xs)) % k
        else:
            k = 1 if len(xs) < 4 or C.std(0).max() < .035 else 3 if len(xs) > 14 and C.std(0).max() > .07 else 2
            et = kmeans2(C, k, minit="++", seed=0)[1] if k > 1 else np.zeros(len(xs), int)
        for o, i in zip(xs, et):
            o["asset"], o["params"] = slug(g) + (f"_{i + 1}" if k > 1 else ""), {"semilla": int(i) + 1}


def _losas(dets, v: Vista) -> list[dict]:
    """Cada losa del sendero, con su contorno real sobre el terreno."""
    res = []
    for d in dets:
        if d["obj"]["clase"] != "losa":
            continue
        m = geo.cargar_mascara(d["mascara"])
        c = _contorno(m)
        if len(c) < 4:
            continue
        p = v.al_suelo(c[:, 0], c[:, 1])[:, :2]
        a = abs(float(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))) / 2
        cen = p.mean(0)
        z = float(v.z(cen[1]))
        if not .02 < a < 4 or np.ptp(p, 0).max() > 3 or abs(float(np.nanpercentile(v.Q[..., 2][m], 85)) - z) > .17:
            continue
        res.append({"contorno": (cen + (p - cen) * .97).tolist(), "z": z, "mascara": d["mascara"], "color": mt.color_mascara(v.img, m)})
    return res


def _contorno(m, n=14) -> np.ndarray:
    """Contorno convexo de la mascara, con pocos vertices."""
    from scipy.spatial import ConvexHull
    ys, xs = np.where(m)
    P = np.column_stack([xs + .5, ys + .5])
    if len(P) < 20 or np.ptp(P, 0).min() < 2:
        return P[:0]
    h = P[ConvexHull(P).vertices]
    while len(h) > n:                                  # quitar el vertice que menos area aporta
        a, b = np.roll(h, 1, 0) - h, np.roll(h, -1, 0) - h
        h = np.delete(h, int(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).argmin()), 0)
    return h


# ------------------------------------------------------------------ terreno
def _ejes(a, b, fino, centro, crece=.045):
    """Cortes de una malla fina junto al centro y mas gruesa al alejarse."""
    r, l = [centro], [centro]
    while r[-1] < b:
        r.append(r[-1] + fino + crece * max(0, r[-1] - centro - 4))
    while l[-1] > a:
        l.append(l[-1] - fino - crece * max(0, centro - l[-1] - 4))
    return np.array(l[:0:-1] + r)


def _terreno(dets, v: Vista, edificios, estructura=None, alcance=0.0) -> dict:
    """Malla del suelo con una clase (asfalto, cesped, tierra, agua...) por celda, leida de la foto.

    `estructura`: pixeles de puentes y fondos lejanos, que no son suelo. `alcance`: el suelo llega al menos hasta ahi (un bosque detras)."""
    H, W = v.H, v.W
    mapa = np.full((H, W), -1)
    for d in sorted((d for d in dets if d["obj"]["tipo"] in SUELOS),
                    key=lambda d: d["puntuacion"] + (.3 if d["obj"]["tipo"] in ("bordillo", "acera", "sendero") else 0)):
        mapa[geo.cargar_mascara(d["mascara"])] = CLASES.index(SUELOS[d["obj"]["tipo"]])
    if estructura is not None:
        mapa[estructura] = -1
    bases = np.full((H, W), -1)                        # bajo una planta hay tierra; bajo un coche, asfalto
    for d in dets:
        if d["obj"]["clase"] in ("planta", "roca", "coche") and d["obj"]["tipo"] not in ("arbol",):
            m = geo.cargar_mascara(d["mascara"])
            y0, y1 = d["bbox"][1], d["bbox"][3]
            m[:int(y1 - max(3, .25 * (y1 - y0)))] = False
            bases[m] = CLASES.index("asfalto" if d["obj"]["clase"] == "coche" else "tierra")
    cota = np.where(v.ok, v.Q[..., 2] - v.z(np.nan_to_num(v.Q[..., 1])), 9)
    mapa[(cota > .5) | (cota < -.8)] = -1              # lo que sobresale no es suelo
    mapa = np.where(mapa < 0, bases, mapa)
    if (mapa >= 0).sum() < 200:
        mapa[-H // 5:] = 0
    _, (iy, ix) = ndimage.distance_transform_edt(mapa < 0, sampling=(1.0, .35), return_indices=True)   # lo tapado se parece a lo que tiene a los lados
    lleno = mapa[iy, ix]
    vols = [y for b in edificios for y in b["volumenes"]]
    lejos = max([y["plano"] + y["fondo"] for y in vols if y["cara"] == "frente"] + [45.0, alcance - 30])
    lado = max([abs(y["plano"]) + 8 if y["cara"] != "frente" else max(abs(y["u0"]), abs(y["u1"])) for y in vols] + [30.0])
    X, Y = _ejes(-lado - 25, lado + 25, .05, 0.0), _ejes(-6.0, lejos + 40, .04, 2.5, .03)
    G = np.stack(np.meshgrid((X[1:] + X[:-1]) / 2, (Y[1:] + Y[:-1]) / 2, indexing="ij"), -1)
    # los lados y lo que queda bajo la camara copian el borde de la foto
    lim = .98 * (W / 2) / v.f
    yy = np.maximum(G[..., 1], 1.02 * v.al_suelo([W / 2], [H - 1])[0][1])
    xx = np.clip(G[..., 0], -lim * yy, lim * yy)
    uvz = geo.proyectar(np.stack([xx, yy, v.z(yy)], -1).reshape(-1, 3), v.marco, v.f, W, H)
    uu, vv = np.clip(uvz[:, 0].astype(int), 0, W - 1), np.clip(uvz[:, 1].astype(int), 0, H - 1)
    C = lleno[vv, uu].reshape(G.shape[:2])
    # lo que queda detras de algo no se ve: se completa en planta con lo conocido a la misma distancia
    tapa = np.where(mapa[vv, uu] >= 0, np.inf, np.nan_to_num(v.Q[vv, uu, 1], nan=np.inf)).reshape(C.shape)
    oculto = (yy > tapa + 1.2) | ((bases[vv, uu].reshape(C.shape) >= 0) & (yy > np.nan_to_num(v.Q[vv, uu, 1], nan=np.inf).reshape(C.shape) + 2.5))
    if oculto.any() and not oculto.all():
        _, (ix_, iy_) = ndimage.distance_transform_edt(oculto, sampling=(.3, 1.0), return_indices=True)
        C = C[ix_, iy_]
    C = np.stack([ndimage.uniform_filter((C == i).astype(float), 5) for i in range(len(CLASES))]).argmax(0)   # bordes sin dientes
    alza = (C == CLASES.index("acera")) * np.where(G[..., 1] < 8, .11, .03)
    colores = {}
    for i, n in enumerate(CLASES):
        s = (mapa == i) & (cota < .3)
        if s.sum() > 150:
            colores[n] = _color_agua(v.img, s) if n == "agua" else mt.color_mascara(v.img, s, (25, 75))
    return {"x": X.round(3).tolist(), "y": Y.round(3).tolist(), "clase": C.astype(int).tolist(), "perfil": v.perfil.tolist(), "alza": alza.round(3).tolist(),
            "clases": CLASES, "colores": colores, "limites": [float(X[0]), float(X[-1]), float(Y[0]), float(Y[-1])]}


# ------------------------------------------------------------------ puentes y fondos lejanos
ANCHO_PUENTE, ALTO_BARANDILLA = 3.6, 1.1          # una pasarela; la vista de lado no muestra su anchura


def _encajar(t, y, deg=2):
    """Polinomio y(t) sin los puntos sueltos (MoGe tiene ruido en estructuras finas y rasantes)."""
    quedan = np.ones(len(t), bool)
    for _ in range(3):
        c = np.polyfit(t[quedan], y[quedan], min(deg, max(0, quedan.sum() - 2)))
        r = np.abs(np.polyval(c, t) - y)
        quedan = r <= max(2.5 * np.median(r[quedan]) * 1.48, .05)
    return c


def _ajustar_arriba(t, z, deg=2):
    """Como _encajar, para la cara inferior de la viga: pilas y cabezales solo cuelgan por debajo, asi que se descartan los puntos bajo la curva."""
    quedan = np.ones(len(t), bool)
    for _ in range(4):
        c = np.polyfit(t[quedan], z[quedan], min(deg, max(0, quedan.sum() - 2)))
        r = z - np.polyval(c, t)
        nueva = r > -max(.25, .5 * np.median(np.abs(r[quedan])))
        if nueva.sum() < max(6, .3 * len(t)) or (nueva == quedan).all():
            break
        quedan = nueva
    return c


def _puente(d, v: Vista, n: int, conocido: dict | None = None) -> dict | None:
    """Puente visto de lado: su borde cercano se mide columna a columna (barandilla arriba, viga abajo, pilas debajo)."""
    m = geo.cargar_mascara(d["mascara"])
    x0, _, x1, _ = (int(a) for a in d["bbox"])
    paso = max(1, (x1 - x0) // 160)
    cols = []
    banda = np.zeros_like(m)
    for u in range(x0, min(x1 + 1, v.W), paso):
        filas = np.flatnonzero(m[:, u])
        if len(filas) < 4:
            continue
        gaps = np.flatnonzero(np.diff(filas) > 2)
        arr, aba = int(filas[0]), int(filas[gaps[0]] if len(gaps) else filas[-1])
        if aba - arr < 3:
            continue
        q = v.Q[arr:aba + 1, u][v.ok[arr:aba + 1, u]]
        if len(q) < 3:
            continue
        yc = float(np.median(q[:, 1]))
        if not 1.0 < yc < 2000:
            continue
        p = rayo_plano([u, u, u], [arr, aba, (arr + aba) / 2], v.c, 1, yc)
        banda[arr + (aba - arr) // 3:aba + 1, u] = True
        bajo = float(rayo_plano([u], [int(filas[-1])], v.c, 1, yc)[0, 2])
        cols.append((u, float(p[2, 0]), yc, float(p[0, 2]), float(p[1, 2]), bajo, int(filas[-1])))
    if len(cols) < 8:
        return None
    A = np.array(cols, float)
    xy = A[:, 1:3]
    mid = np.median(xy, 0)
    _, _, vt = np.linalg.svd(xy - mid)
    e, nrm = vt[0], np.array([-vt[0][1], vt[0][0]])
    t, s = (xy - mid) @ e, (xy - mid) @ nrm
    cs, ct, cb, cu = _encajar(t, s), _encajar(t, A[:, 3]), _encajar(t, A[:, 4]), _ajustar_arriba(t, A[:, 4])
    lo, hi = np.percentile(t, [1, 99])
    N = int(np.clip((hi - lo) / 1.5, 12, 80))
    T = np.linspace(lo, hi, N)
    P = mid + T[:, None] * e + np.polyval(cs, T)[:, None] * nrm
    tablero = np.polyval(ct, T) - ALTO_BARANDILLA
    arriba = np.clip(np.polyval(cu, T), tablero - 3.0, tablero - .4)          # la viga sin lo que cuelga de ella
    aba = np.clip(np.polyval(cb, T), arriba - 1.5, arriba)               # mas alta sobre las pilas, pero una pila no es viga
    tan = np.gradient(P, axis=0)
    hacia_dentro = np.stack([-tan[:, 1], tan[:, 0]], 1) / np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
    cam = np.asarray(v.marco["t"])[:2]
    hacia_dentro *= np.sign(((P - cam) * hacia_dentro).sum(1, keepdims=True) + 1e-9)      # alejandose de la camara
    if np.median(arriba - v.z(P[:, 1])) < 1.2 or hi - lo < 6:
        return None                                   # bajo o corto: un bordillo, una viga o un banco, no un puente
    pilas, px_pilas = _pilas(A, m, v, T, mid, e, arriba, paso)
    for p_ in pilas:
        p_["cabezal_z1"] = round(min(p_["cabezal_z1"], float(aba[p_["i"]])), 2)
        p_["cabezal_z0"] = round(min(p_["cabezal_z0"], p_["cabezal_z1"] - .4), 2)
    color_viga = mt.color_mascara(v.img, banda & m & ~px_pilas) if (banda & m & ~px_pilas).sum() > 100 else [.45, .2, .12]
    color_pilas = mt.color_mascara(v.img, px_pilas) if px_pilas.sum() > 60 else [.55, .55, .53]
    order = np.argsort(t)
    raw = np.clip(np.interp(T, t[order], ndimage.median_filter(A[order, 4], 3, mode="nearest")), arriba - 1.5, arriba)
    intrados = _escalones(raw)
    if intrados is not None:
        bottom = intrados                                # una viga de madera laminada que se hace mas alta a escalones sobre las pilas
    ends = [{"xy": P[i].round(3).tolist(), "out": (-tan[i] / max(np.linalg.norm(tan[i]), 1e-6) * (1 if i == 0 else -1)).round(4).tolist(),
             "suelo": round(float(v.z(P[i, 1])), 2)} for i in (0, len(P) - 1)]
    b = {"id": f"puente{n}", "mascara": d["mascara"], "eje": np.column_stack([P, tablero, bottom]).round(3).tolist(), "hacia_dentro": hacia_dentro.round(4).tolist(),
         "ancho": ANCHO_PUENTE, "barandilla": ALTO_BARANDILLA, "pilas": pilas, "color_viga": color_viga, "color_pilas": color_pilas,
         "escalonada": intrados is not None, "ends": ends}
    return _puente_conocido(b, conocido, v) if conocido else b


def _puente_conocido(b: dict, k: dict, v: Vista) -> dict:
    """Rehace un puente medido con las medidas publicadas (puente.json junto a la foto).

    La foto sigue dando donde esta, su direccion y el extremo cercano; el documento da la forma:
    luz, flecha del arco, canto y escalones de la viga, anchura, estribos. Lo que no venga en el archivo se queda como se midio."""
    A, IN = np.array(b["eje"]), np.array(b["hacia_dentro"])
    P0 = A[:, :2]
    cam = np.asarray(v.marco["t"])[:2]
    near = 0 if np.linalg.norm(P0[0] - cam) <= np.linalg.norm(P0[-1] - cam) else len(P0) - 1    # MoGe acierta mas cerca de la camara
    far = len(P0) - 1 - near
    sup = sorted(p["i"] for p in b["pilas"])          # con una luz libre, lo que lo sostiene en las orillas son los estribos
    conservada = None
    if sup and abs(sup[0 if near == 0 else -1] - near) < .2 * len(P0):
        near = sup[0 if near == 0 else -1]
        conservada = next(p for p in b["pilas"] if p["i"] == near)     # visto de cerca: sus columnas y cabezal medidos se quedan
    if len(sup) >= 2:
        far = sup[-1] if near == sup[0] else sup[0]
    d = P0[far] - P0[near]
    medido = float(np.linalg.norm(d))
    d /= max(medido, 1e-6)
    if k.get("direccion_xy"):                          # dada (por un mapa): el mismo sentido, desde el extremo cercano
        g = np.asarray(k["direccion_xy"], float)
        g /= np.linalg.norm(g)
        d = g if g @ d >= 0 else -g
    span = float(k.get("luz_m", medido))
    start, z_end = P0[near].copy(), float(A[near, 2])
    if k.get("direccion_xy") and far != near:
        # la foto acierta en donde se ve cada extremo (sus rayos) y el mapa en direccion y largo: se deslizan los dos extremos
        # por sus rayos (la profundidad es lo que falla con una sola foto) hasta quedar a `span` en esa direccion
        r1, r2 = P0[near] - cam, P0[far] - cam
        try:
            t1, t2 = np.linalg.solve(np.column_stack([-r1, r2]), span * d)
        except np.linalg.LinAlgError:
            t1 = t2 = -1
        if .4 < t1 < 2.5 and .4 < t2 < 2.5:
            zc = float(v.marco["t"][2])
            start, z_end = cam + t1 * r1, zc + t1 * (z_end - zc)
            if conservada is not None:
                sh = start - P0[near]
                conservada = {**conservada, "columnas": [{**c_, "xy": (np.asarray(c_["xy"]) + sh).round(3).tolist()} for c_ in conservada["columnas"]]}
            b["correccion_prof"] = [round(float(t1), 3), round(float(t2), 3)]
    N = int(np.clip(span / 1.5, 16, 90))
    s = np.linspace(0, 1, N)
    a = start + (s * span)[:, None] * d if k.get("plan", "recta") == "recta" else start + (P0[far] - P0[near]) * (s * span / medido)[:, None]
    rise = span * float(k.get("flecha_luz", 0)) if k.get("flecha_luz") else float(np.ptp(A[:, 2]))
    tablero = z_end + 4 * rise * s * (1 - s)                               # un arco parabolico rebajado
    depth_mid = span / float(k["luz_canto"]) if k.get("luz_canto") else float(np.median(A[:, 2] - A[:, 3]))
    depth_end = depth_mid * float(k.get("factor_canto_extremo", 2.2))
    steps = int(k.get("escalones_viga", 0))
    u = 1 - np.abs(2 * s - 1)                                           # 0 en los extremos, 1 en el centro del vano
    ahusado = depth_end + (depth_mid - depth_end) * np.clip(u / .6, 0, 1)   # mas alta en los estribos
    if steps:
        q = np.ceil(np.clip(u / .6, 0, 1) * steps) / steps            # canto constante entre escalones
        ahusado = depth_end + (depth_mid - depth_end) * q
    espesor = float(k.get("espesor_tablero_m", .25))
    bottom = tablero - espesor - ahusado
    # pasado el estribo cercano la foto aun muestra tablero (el acceso, fuera de la luz medida): sigue, con el canto del extremo
    back = float(np.linalg.norm(P0[0 if near < len(P0) / 2 else -1] - P0[near]))
    back = float(k.get("acceso_m", back))
    nb = int(round(back / 1.5)) if back > 1.0 else 0
    ia, ib = nb, nb + N - 1                                             # las muestras de los estribos
    if nb:
        t_ = np.linspace(back, 0, nb + 1)[:-1]
        a = np.vstack([start - t_[:, None] * d, a])
        tablero = np.concatenate([z_end - .02 * t_, tablero])
        bottom = np.concatenate([z_end - .02 * t_ - espesor - depth_end, bottom])
        s = np.concatenate([-t_ / span, s])
    if near > len(P0) / 2:                                              # se mantiene el orden de la foto a lo largo del puente
        a, s, tablero, bottom = a[::-1], s[::-1], tablero[::-1], bottom[::-1]
        ia, ib = len(a) - 1 - ib, len(a) - 1 - ia
    tan = np.gradient(a, axis=0)
    hacia_dentro = np.stack([-tan[:, 1], tan[:, 0]], 1) / np.maximum(np.linalg.norm(tan, axis=1), 1e-6)[:, None]
    hacia_dentro *= np.sign(((a - cam) * hacia_dentro).sum(1, keepdims=True) + 1e-9)
    w = float(k.get("ancho_m", b["ancho"]))
    estr, cartelas = [], []
    pilas = []
    for i, otra in ((ia, ib), (ib, ia)):
        if conservada is not None and i == (ib if near > len(P0) / 2 else ia):
            p_ = {**conservada, "i": int(i)}
            p_["cabezal_z1"] = round(min(p_["cabezal_z1"], float(bottom[i])), 2)
            p_["cabezal_z0"] = round(min(p_["cabezal_z0"], p_["cabezal_z1"] - .4), 2)
            pilas.append(p_)
            continue
        out = (a[i] - a[otra]) / max(np.linalg.norm(a[i] - a[otra]), 1e-6)
        g = float(v.z(a[i, 1]))
        top = float(bottom[i])
        cap = k.get("estribo", {})
        L, H = float(cap.get("largo_m", 4.0)), float(cap.get("alto_m", 1.6))
        centre = a[i] + hacia_dentro[i] * w / 2 + out * L * .1
        z1 = min(top - float(k.get("alto_cartela_m", 1.2)), g + H)
        estr.append({"xy": centre.round(3).tolist(), "along": hacia_dentro[i].round(4).tolist(), "half": [w / 2 + .6, L / 2], "z0": round(g - 1.0, 2), "z1": round(z1, 2),
                     "pilotes": [{"xy": (centre + hacia_dentro[i] * o).round(3).tolist(), "r": float(cap.get("radio_pilote_m", .45)), "z0": round(g - 2.0, 2)}
                               for o in (-w / 4, w / 4)] if z1 - g > 2.5 else []})
        hl = float(k.get("largo_cartela_m", 6.0))
        arc = np.linalg.norm(a - a[i], axis=1)
        inner = [j for j in range(len(a)) if (j - i) * (otra - i) > 0 and arc[j] <= hl] or [i]
        j = max(inner, key=lambda j: arc[j])
        cartelas.append({"i0": min(i, j), "i1": max(i, j), "fin": i, "z0": round(z1, 2)})
    N = len(a)
    b.update(eje=np.column_stack([a, tablero, bottom]).round(3).tolist(), hacia_dentro=hacia_dentro.round(4).tolist(), ancho=w, pilas=pilas, estribos=estr,
             cartelas=cartelas, vigas=float(k.get("ancho_viga_m", .7)), arriostrado=bool(k.get("arriostrado", True)),
             inclinacion_barandilla_deg=float(k.get("inclinacion_barandilla_deg", 0)), pasamanos=k.get("pasamanos", "acero"), escalonada=bool(steps),
             conocido={"fuente": k.get("fuente", "puente.json"), "luz_m": span, "luz_medida_m": round(medido, 1), "flecha_m": round(rise, 2)},
             ends=[{"xy": a[i].round(3).tolist(), "suelo": round(float(v.z(a[i, 1])), 2)} for i in (0, N - 1)], apoyos=[ia, ib])
    if k.get("color_cartela"):
        b["color_cartela"] = k["color_cartela"]
    return b


def _escalones(z, tol=.18, min_len=2):
    """Ajuste a trozos constantes de la cara inferior de la viga: los escalones de una viga de madera.
    None si la cara inferior es lisa (uno o dos niveles) o ruidosa (demasiados)."""
    segs, cur = [], [0]
    for i in range(1, len(z)):
        if abs(z[i] - np.median(z[cur])) <= tol:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)
    merged = []
    for s in segs:                                     # un salto de una sola muestra es ruido: se une al nivel anterior
        if merged and len(s) < min_len:
            merged[-1] += s
        else:
            merged.append(s)
    out = np.concatenate([np.full(len(s), np.median(z[s])) for s in merged])
    levels = len(merged)
    if levels < 3 or levels > len(z) / 3 or np.ptp(out) < .3:
        return None
    return out


def _cresta(m, v: Vista, prof: float, n: int = 48) -> list[list[float]]:
    """Borde superior de una mascara lejana, como (x, z) a su distancia: la cresta de una montana o de un bosque."""
    cols = np.flatnonzero(m.any(0))
    us = np.linspace(cols.min(), cols.max(), min(n, len(cols))).astype(int)
    arr = np.array([np.argmax(m[:, u]) for u in us])
    p = rayo_plano(us.astype(float), arr.astype(float), v.c, 1, prof)
    z = ndimage.uniform_filter1d(ndimage.median_filter(np.maximum(p[:, 2], 1.0), 9, mode="nearest"), 3, mode="nearest")  # los picos estrechos (una copa metida en la mascara) se van: la cresta de una montana es ancha
    z[[0, -1]] = np.minimum(z[[0, -1]], .3 * z.max())     # los extremos bajan en vez de acabar en un corte
    return np.column_stack([p[:, 0], z]).round(2).tolist()


def _color_agua(img, m) -> list[float]:
    """El agua refleja el cielo: su color propio esta en los pixeles mas saturados (turquesa glaciar, verde, marron)."""
    p = img[geo.erosionar(m, 2)].astype(float) / 255
    if len(p) < 50:
        return mt.color_mascara(img, m)
    s = p.max(1) - p.min(1)
    return np.median(p[s >= np.percentile(s, 85)], 0).tolist()


def _pilas(A, m, v: Vista, T, mid, e, aba, paso) -> tuple[list[dict], np.ndarray]:
    """Lo que cuelga bajo la viga: tramos de columnas cuyo pixel mas bajo queda bien por debajo de la viga.
    En cada tramo, las partes que llegan mas abajo son las columnas; el resto es el cabezal que las une."""
    t = (A[:, 1:3] - mid) @ e
    bajo = A[:, 5] < np.interp(t, T, aba) - .6
    px = np.zeros_like(m)
    pilas, tramo = [], []
    for k in list(np.flatnonzero(bajo)) + [None]:
        if k is not None and (not tramo or A[k, 0] - A[tramo[-1], 0] <= 3 * paso):
            tramo.append(k)
            continue
        if len(tramo) >= 2:
            r = A[tramo]
            g = float(np.interp(np.median(t[tramo]), T, aba))
            hondo = r[:, 5] < r[:, 5].min() + .4 * (g - r[:, 5].min())
            columnas = []
            for grp in np.split(np.arange(len(r)), np.flatnonzero(np.diff(hondo.astype(int)) != 0) + 1):
                if not hondo[grp[0]]:
                    continue
                u0, u1, v1 = int(r[grp, 0].min()), int(r[grp, 0].max()) + paso, int(r[grp, 6].max())
                v0 = int(v1 - .5 * (v1 - r[grp, 6].min()) - 10)
                sub = np.zeros_like(m)
                sub[max(v0, 0):v1, u0:u1] = m[max(v0, 0):v1, u0:u1]
                q = v.Q[sub & v.ok]
                y = float(np.median(q[:, 1])) if len(q) > 20 else float(np.median(r[grp, 2]))
                a, b = rayo_plano([u0, u1], [(v0 + v1) / 2] * 2, v.c, 1, y)
                z0 = float(min(rayo_plano([(u0 + u1) / 2], [v1], v.c, 1, y)[0, 2], v.z(y))) - .5
                columnas.append({"xy": ((a[:2] + b[:2]) / 2).round(3).tolist(), "r": round(float(max(np.linalg.norm(b - a) / 2, .15)), 3), "z0": round(z0, 2)})
                px[max(v0, 0):v1, u0:u1] |= m[max(v0, 0):v1, u0:u1]
            if columnas:
                i = int(np.abs(T - np.median(t[tramo])).argmin())
                cabezal_z = float(np.median(r[~hondo, 5])) if (~hondo).sum() >= 2 else g - 1.0
                pilas.append({"i": i, "columnas": columnas, "cabezal_z0": round(min(cabezal_z, g - .4), 2), "cabezal_z1": round(g, 2)})
        tramo = [k] if k is not None else []
    return pilas, px


def _fondo(d, v: Vista, n: int, prof: float | None = None, relieve: bool = False) -> dict | None:
    """Montana o bosque lejano: una ficha vertical a su distancia con la foto (solo tiene que verse bien desde la camara).
    relieve=True: en vez de la foto, una cresta 3D sencilla con el borde superior de la mascara, para un material."""
    m = geo.cargar_mascara(d["mascara"])
    q = v.Q[geo.erosionar(m, 2) & v.ok]
    if prof is None:
        prof = float(np.clip(np.median(q[:, 1]) if len(q) > 50 else 800.0, 60, 1500))
    x0, y0, x1, y1 = d["bbox"]
    p = rayo_plano([x0 - 2, x1 + 2, x1 + 2, x0 - 2], [y0 - 2, y0 - 2, y1 + 2, y1 + 2], v.c, 1, prof)    # sup-izq, sup-der, inf-der, inf-izq
    if not np.isfinite(p).all():
        return None
    b = {"id": f"lejos{n}", "tipo": d["obj"]["tipo"], "mascara": d["mascara"], "esquinas": p.round(2).tolist(), "prof": round(prof, 1)}
    if relieve:
        if (x1 - x0) < .12 * v.W:
            return None                                   # un trozo suelto de montana: como cresta seria un pincho
        if b["tipo"] == "montana":                       # mismo perfil desde la camara, pero lo bastante lejos para no ser un muro
            prof = max(prof, 400.0)
            b["prof"] = prof
        b["cresta"], b["color"] = _cresta(m, v, prof), mt.color_mascara(v.img, m)
    return b


# ------------------------------------------------------------------ materiales
def materiales_objeto(o: dict, img, bib, destino) -> tuple[dict, dict]:
    """Huecos de material de plantas, rocas y postes a partir del color de la foto."""
    p = img[geo.erosionar(geo.cargar_mascara(o["mascara"]), 1)].astype(float) / 255
    par = dict(o.get("params") or {})
    if o["clase"] == "roca":
        return {"cuerpo": bib.familia("roca", o["color"], destino)}, par
    if o["clase"] == "poste":
        return {"metal": {"color": [.5, .5, .5], "metal": .8, "rug": .5}, "cuerpo": {"color": o["color"], "rug": .6}}, par
    if o["plantilla"] in ("arbol", "conifera"):        # entre las hojas se cuela el cielo: azul o casi blanco
        s = (p[:, 2] < .88 * p.max(1)) | (p.mean(1) < .35)
        p = p[s] if s.sum() > 60 else p
        if o["plantilla"] == "arbol":                  # cada pixel mezcla hoja y cielo: los de mas color son los mas limpios
            sat = (p.max(1) - p.min(1)) / np.maximum(p.max(1), .05)
            p = p[sat >= np.percentile(sat, 60)] * .8
    lum = p.mean(1)
    flor = np.zeros(len(p), bool)
    if o["tipo"] in ("arbusto_flor", "arbusto", "seto", "lavanda"):     # rojos, rosas y morados que no son hoja
        r, g, b = p.T
        flor = (np.maximum(r, b) > 1.18 * g) & (p.max(1) - p.min(1) > (.12 if o["tipo"] != "lavanda" else .04)) & (lum > np.percentile(lum, 30))
    hojas = p[~flor] if (~flor).sum() > 40 else p
    lh = hojas.mean(1)
    tonos = [hojas[(lh >= a) & (lh <= b)].mean(0) for a, b in (np.percentile(lh, q) for q in ((20, 45), (45, 75), (75, 97)))]
    # la foto ya trae la sombra entre hojas: se sube un poco para que la luz de la escena no la ponga dos veces
    aclarar = lambda c, k: mt.a_srgb(mt.a_lineal(c) * k).tolist()
    mats = {f"hoja{i}": {"color": aclarar(t, 1.5), "rug": .62} for i, t in enumerate(tonos)}
    mats["interior"] = {"color": (tonos[0] * .45).tolist(), "rug": .95}
    mats["corteza"] = {"color": [.30, .26, .22], "rug": .9}
    if flor.mean() > .06:
        f = p[flor]
        s = f.max(1) - f.min(1)
        mats["flor"] = {"color": aclarar(f[s >= np.percentile(s, 40)].mean(0), 1.4), "rug": .6}
        par["flor"] = float(np.clip(flor.mean() * 1.3, .1, .95))
    if o["tipo"] == "mata_fina":
        par.update(espigas=True, flor=0, hojas=5000)
    if o["tipo"] == "lavanda":
        par["espigas"] = True
        par.setdefault("flor", .3)
        mats.setdefault("flor", {"color": [.44, .38, .50], "rug": .7})
    if o["tipo"] == "seto":
        par["cuadrado"] = 4.0
    if o["plantilla"] == "arbusto":
        par["hoja"] = float(np.clip(.06 * o["medidas"][2] ** .5, .03, .09))
    if o["plantilla"] == "arbol":
        par["densidad"] = float(np.clip(1.6 * o.get("cobertura", .5) - .45, .1, 1))
    if o["tipo"] == "arbolillo":                     # tallos finos desde el suelo y pocas hojas
        par["tronco"], par["densidad"] = .1, min(par["densidad"], .2)
    return mats, par


def escalar_instancias(e: dict, modelos: dict[str, list[float]]) -> None:
    """Plantas y rocas repetidas: el modelo se hizo a las medidas de una; las demas se estiran hasta las suyas."""
    for o in e["objetos"]:
        b = modelos.get(o["asset"])
        if b and o["ruta"] == "plantilla":
            o["escala3"] = [float(np.clip(x / max(y, 1e-3), .2, 5)) for x, y in zip(o["medidas"], b)]


def puente_mapa(b: dict, k: dict, ends, suelo) -> dict:
    """El puente como lo dan el mapa y el documento, para un nivel de juego: recto entre sus dos extremos del mapa,
    nivelado de lado a lado, con arco simetrico, la luz centrada entre las orillas, estribos sobre el suelo real (`suelo(x, y)`)
    y accesos que bajan a la orilla donde el tablero del mapa es mas largo que la luz. De la foto solo queda el estilo."""
    E0, E1 = np.asarray(ends[0], float), np.asarray(ends[1], float)
    L = float(np.linalg.norm(E1 - E0))
    d = (E1 - E0) / L
    span = min(float(k.get("luz_m", L)), L)
    m = (E0 + E1) / 2
    A0, A1 = m - d * span / 2, m + d * span / 2
    w = float(k.get("ancho_m", b["ancho"]))
    n_ = np.array([-d[1], d[0]])

    def bank(p, out):
        """Suelo justo tierra adentro de un estribo."""
        q = np.array([p + out * x for x in (2.0, 4.0, 6.0, 8.0)])
        return float(np.median(suelo(q[:, 0], q[:, 1])))
    b0, b1 = bank(A0, -d), bank(A1, d)
    rise = span * float(k.get("flecha_luz", .05))
    depth_mid = span / float(k.get("luz_canto", 65))
    depth_end = depth_mid * float(k.get("factor_canto_extremo", 2.2))
    espesor = float(k.get("espesor_tablero_m", .25))
    deck_end = max(b0, b1) + depth_end + espesor + float(k.get("bearing_m", .5))     # los dos extremos a la misma altura: el arco es simetrico
    N = int(np.clip(span / 1.5, 16, 90))
    s = np.linspace(0, 1, N)
    a = A0 + (s * span)[:, None] * d
    tablero = deck_end + 4 * rise * s * (1 - s)
    u = 1 - np.abs(2 * s - 1)
    steps = int(k.get("escalones_viga", 0))
    q = np.ceil(np.clip(u / .6, 0, 1) * steps) / steps if steps else np.clip(u / .6, 0, 1)
    bottom = tablero - espesor - (depth_end + (depth_mid - depth_end) * q)
    ia, ib = 0, N - 1
    pre, post = [], []                                 # accesos: del estribo a la orilla, con viga baja
    for E, A, sgn, bk in ((E0, A0, -1, b0), (E1, A1, 1, b1)):
        La = float(np.linalg.norm(E - A))
        if La < 1.5:
            continue
        nb = max(2, int(La / 1.5))
        for j in range(1, nb + 1):
            f = j / nb
            p = A + sgn * d * La * f
            dk = deck_end - float(k.get("pendiente_acceso", .05)) * La * f      # transitable: el suelo sube a su encuentro (terraplen)
            (pre if sgn < 0 else post).append((p, dk, dk - espesor - .7))
    pre = pre[::-1]
    if pre:
        a = np.vstack([[p for p, _, _ in pre], a])
        tablero = np.concatenate([[x for _, x, _ in pre], tablero])
        bottom = np.concatenate([[x for _, _, x in pre], bottom])
        ia, ib = len(pre), len(pre) + N - 1
    if post:
        a = np.vstack([a, [p for p, _, _ in post]])
        tablero = np.concatenate([tablero, [x for _, x, _ in post]])
        bottom = np.concatenate([bottom, [x for _, _, x in post]])
    a = a - n_ * w / 2                                  # el eje es el borde cercano: la linea del mapa es el centro
    hacia_dentro = np.tile(n_, (len(a), 1))
    cap = k.get("estribo", {})
    Lc, H = float(cap.get("largo_m", 4.0)), float(cap.get("alto_m", 1.6))
    estr, cartelas = [], []
    for i, otra, bk in ((ia, ib, b0), (ib, ia, b1)):
        out = (a[i] - a[otra]) / np.linalg.norm(a[i] - a[otra])
        centre = a[i] + n_ * w / 2 + out * Lc * .1
        g = float(suelo(centre[0], centre[1]))
        z1 = max(min(float(bottom[i]) - float(k.get("alto_cartela_m", 1.2)), g + H), g + .3)
        estr.append({"xy": centre.round(3).tolist(), "along": n_.round(4).tolist(), "half": [w / 2 + .6, Lc / 2], "z0": round(g - 1.5, 2),
                     "z1": round(z1, 2), "pilotes": [{"xy": (centre + n_ * o).round(3).tolist(), "r": float(cap.get("radio_pilote_m", .45)),
                                                     "z0": round(g - 3.0, 2)} for o in (-w / 4, w / 4)] if z1 - g > 2.5 else []})
        hl = float(k.get("largo_cartela_m", 6.0))
        arc = np.linalg.norm(a - a[i], axis=1)
        inner = [j for j in range(len(a)) if (j - i) * (otra - i) > 0 and arc[j] <= hl] or [i]
        cartelas.append({"i0": min(i, max(inner, key=lambda j: arc[j])), "i1": max(i, max(inner, key=lambda j: arc[j])), "fin": i, "z0": round(z1, 2)})
    b = {**b}
    b.update(eje=np.column_stack([a, tablero, bottom]).round(3).tolist(), hacia_dentro=hacia_dentro.round(4).tolist(), width=w, pilas=[], estribos=estr,
             cartelas=cartelas, vigas=float(k.get("ancho_viga_m", .7)), arriostrado=bool(k.get("arriostrado", True)),
             inclinacion_barandilla_deg=float(k.get("inclinacion_barandilla_deg", 0)), pasamanos=k.get("pasamanos", "acero"), escalonada=bool(steps), apoyos=[ia, ib],
             conocido={"fuente": "map (OpenStreetMap) + puente.json", "luz_m": span, "largo_tablero_m": round(L, 1), "flecha_m": round(rise, 2),
                    "orillas_m": [round(b0, 2), round(b1, 2)]},
             ends=[{"xy": a[i].round(3).tolist(), "suelo": round(float(suelo(a[i, 0], a[i, 1])), 2)} for i in (0, len(a) - 1)])
    b.pop("correccion_prof", None)
    if k.get("color_cartela"):
        b["color_cartela"] = k["color_cartela"]
    return b
