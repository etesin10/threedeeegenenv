"""Terreno real alrededor de un lugar con ubicacion conocida, de un modelo de elevacion gratuito, para un Landscape de Unreal.

Fuente: Copernicus DEM GLO-30 (30 m, bucket publico en AWS, sin clave). Licencia: uso libre con atribucion
("produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA"). Es un modelo de superficie: el bosque suma unos metros.

`ubicacion.json` junto a la foto:
    {"lat": .., "lon": ..,                       # el lugar (para un puente: su centro)
     "rumbo_deg": ..,                            # opcional: direccion del puente principal, grados desde el norte
     "rumbo_vista_deg": ..,                      # opcional: hacia donde mira la foto, grados desde el norte
     "hito": {"lat": .., "lon": .., "x_frac": ..},   # opcional, lo mejor: una cumbre de la foto y donde esta a lo ancho (0..1)
     "extremos_puente": [[lat, lon], [lat, lon]],  # opcional: los dos extremos del puente en el mapa (modo juego)
     "lado_m": 4000}                             # opcional: lado del cuadrado de terreno

La escena conserva su propio marco (camara en el origen, +Y hacia delante, suelo en z=0). El terreno se muestrea en una
rejilla en ese mismo marco, asi que la escena de la foto se apoya en el tal cual.
"""
from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from comun import D_LIB, guardar_json

COP = "https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
CREDITO = ("Copernicus DEM GLO-30: produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH "
          "2014-2018, provided under COPERNICUS by the European Union and ESA")
R_TIERRA = 6371008.8
CAPAS = ("agua", "grava", "hierba", "bosque", "roca")


def nombre_tesela(lat: int, lon: int) -> str:
    """Tesela de Copernicus cuya esquina inferior izquierda es (lat, lon), en grados enteros."""
    return f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"


class Dem:
    """Teselas de Copernicus bajo demanda (se descargan una vez a library/dem), muestreadas bilinealmente en lat/lon."""

    def __init__(self, folder: Path | None = None, log=print):
        """`folder`: donde se guardan las teselas (library/dem)."""
        self.folder, self.log, self.tiles = folder or D_LIB / "dem", log, {}

    def tile(self, lat: int, lon: int) -> np.ndarray | None:
        """Alturas de una tesela, o None donde no la hay (mar abierto)."""
        k = (lat, lon)
        if k not in self.tiles:
            n = nombre_tesela(lat, lon)
            f = self.folder / f"{n}.tif"
            if not f.exists():
                self.folder.mkdir(parents=True, exist_ok=True)
                self.log(f"  terrain: downloading {n} (Copernicus GLO-30)")
                try:
                    urllib.request.urlretrieve(COP.format(n=n), f)
                except Exception as e:               # una tesela sobre el mar no existe: es agua a 0 m
                    self.log(f"  terrain: no tile {n} ({e})")
                    self.tiles[k] = None
                    return None
            self.tiles[k] = np.asarray(Image.open(f), np.float32)
        return self.tiles[k]

    def sample(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Altura bilineal (m) en cada lat/lon."""
        out = np.zeros(lat.shape, np.float32)
        li, lo = np.floor(lat).astype(int), np.floor(lon).astype(int)
        for a, b in set(zip(li.ravel().tolist(), lo.ravel().tolist())):
            t = self.tile(a, b)
            if t is None:
                continue
            m = (li == a) & (lo == b)
            H, W = t.shape                            # las filas van del borde norte hacia abajo, las columnas desde el borde oeste
            r = (a + 1 - lat[m]) * H - .5
            c = (lon[m] - b) * W - .5
            out[m] = ndimage.map_coordinates(t, [r, c], order=1, mode="nearest")
        return out


def enu_a_latlon(e, n, lat0, lon0):
    """Metros al este/norte de (lat0, lon0) -> lat/lon (aproximacion plana local, vale para unos kilometros)."""
    lat = lat0 + np.degrees(n / R_TIERRA)
    lon = lon0 + np.degrees(e / (R_TIERRA * math.cos(math.radians(lat0))))
    return lat, lon


def _enu(lat, lon, lat0, lon0):
    """lat/lon -> metros al este/norte de (lat0, lon0)."""
    return (math.radians(lon - lon0) * R_TIERRA * math.cos(math.radians(lat0)), math.radians(lat - lat0) * R_TIERRA)


def marco(scene: dict, loc: dict) -> dict:
    """Marco de la escena -> este/norte alrededor de (lat, lon): angulo de giro y el punto de la escena que cae en (lat, lon)."""
    br = (scene.get("exterior") or {}).get("puentes") or []
    if br:
        A = np.array(br[0]["eje"])[:, :2]
        ancla = A[len(A) // 2]
        d = A[-1] - A[0]
    else:
        ancla, d = np.zeros(2), np.array([0.0, 1.0])
    options = [0.0]
    if "rumbo_deg" in loc:                          # el puente apunta igual en los dos: dos opciones, a 180 grados
        b = math.radians(loc["rumbo_deg"])
        base = math.atan2(math.cos(b), math.sin(b)) - math.atan2(d[1], d[0])
        options = [base, base + math.pi]
    lm = loc.get("hito")
    if lm and scene.get("marco"):                     # una cumbre vista en la foto: la forma mas segura de girar la escena
        import geometria as geo
        C = np.array(geo.matriz_camara_blender(scene["marco"]))
        ray = -C[:3, 2] + C[:3, 0] * (float(lm["x_frac"]) - .5) * scene["W"] / scene["f"]
        e, n = _enu(float(lm["lat"]), float(lm["lon"]), float(loc["lat"]), float(loc["lon"]))
        return {"angle": math.atan2(n, e) - math.atan2(ray[1], ray[0]), "ancla": ancla.tolist()}
    if "rumbo_vista_deg" in loc:                     # la foto mira hacia alli: el +Y de la escena debe apuntar ahi
        v = math.radians(loc["rumbo_vista_deg"])
        want = np.array([math.sin(v), math.cos(v)])
        options.sort(key=lambda a: -float(np.dot(_giro(a) @ np.array([0.0, 1.0]), want)))
    elif "rumbo_deg" not in loc:
        options = [0.0]
    return {"angle": options[0], "ancla": ancla.tolist()}


def direccion_puente(scene: dict, loc: dict):
    """Con un hito que gira la escena y el rumbo del puente en el mapa: la direccion del puente en el marco de la escena."""
    if "hito" not in loc or "rumbo_deg" not in loc:
        return None
    a = marco(scene, loc)["angle"]
    b = math.radians(loc["rumbo_deg"])
    return (_giro(-a) @ np.array([math.sin(b), math.cos(b)])).round(5).tolist()


def terraplen(meta: dict, out: Path, ends, log=print) -> None:
    """Sube el suelo al encuentro de los extremos del puente (`ends`: [(x, y, z)]): un terraplen con talud 1:2 hasta el suelo real.
    El heightmap, las rejillas para Blender y los arboles lo siguen."""
    g = np.load(meta["archivo_suelo"])
    xs, ys, Z = g["x"], g["y"], g["z"].copy()
    X, Y = np.meshgrid(xs, ys)
    up = np.zeros_like(Z)
    for x, y, z in ends:
        up = np.maximum(up, z - np.hypot(X - x, Y - y) / 2 - Z)
    Z = Z + np.maximum(up, 0)
    log(f"  terreno: terraplenes en los extremos del puente, hasta {up.max():.1f} m")
    np.savez_compressed(out / "suelo.npz", x=xs, y=ys, z=Z.astype(np.float32))
    lo, hi = meta["min_m"], meta["max_m"]
    q = np.round(np.clip((Z - lo) / max(hi - lo, 1e-3), 0, 1) * 65535).astype(np.uint16)
    Image.fromarray(q[::-1].astype("<u2").copy()).save(out / "heightmap.png")
    h = suelo_en(meta)
    for key in ("rejilla", "fina"):
        G = meta.get(key)
        if G:
            GX, GY = np.meshgrid(G["x"], G["y"])
            G["z"] = np.round(h(GX, GY), 2).tolist()
    f = meta.get("bosque", {}).get("archivo")
    if f and Path(f).exists():
        T = np.load(f)
        T[:, 2] = h(T[:, 0], T[:, 1]) - .3
        np.save(f, T)
        fj = out / "follaje.json"
        if fj.exists():
            guardar_json(fj, follaje_json(T))


def _a_escena(fr: dict, lat0: float, lon0: float):
    """lat, lon -> (x, y) en el marco de la escena."""
    R, ancla = _giro(fr["angle"]), np.array(fr["ancla"])

    def f(lat, lon):
        """Un punto."""
        return R.T @ np.array(_enu(lat, lon, lat0, lon0)) + ancla
    return f


def suelo_en(meta: dict):
    """Altura del terreno (marco de la escena, metros) en cualquier x, y, desde la rejilla guardada."""
    g = np.load(meta["archivo_suelo"])
    xs, ys, Z = g["x"], g["y"], g["z"]
    step = float(xs[1] - xs[0])

    def h(x, y):
        """Altura bilineal en arrays (o numeros) x, y."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        r = ndimage.map_coordinates(Z, [np.atleast_1d((y - ys[0]) / step), np.atleast_1d((x - xs[0]) / step)], order=1, mode="nearest")
        return float(r[0]) if x.ndim == 0 else r.reshape(x.shape)
    return h


def _giro(a):
    """Matriz de giro 2D."""
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def construir(scene: dict, loc: dict, out: Path, log=print, dem: Dem | None = None) -> dict:
    """Heightmap (16 bit) y pesos de capa para Unreal, mas una rejilla gruesa para la escena de Blender. Alturas relativas al
    z=0 de la escena (el suelo donde esta la foto)."""
    dem = dem or Dem(log=log)
    fr = marco(scene, loc)
    R, ancla = _giro(fr["angle"]), np.array(fr["ancla"])
    lat0, lon0 = float(loc["lat"]), float(loc["lon"])
    size = float(loc.get("lado_m", 4000))
    verts = int(loc.get("verts", 2017))                  # tamanos de Landscape de Unreal: 1009, 2017, 4033...

    def alturas(xs, ys):
        """Alturas en una rejilla de coordenadas de la escena."""
        X, Y = np.meshgrid(xs, ys)                    # las filas van hacia +Y (adelante), las columnas hacia +X (derecha)
        p = np.stack([X - ancla[0], Y - ancla[1]], -1) @ R.T
        lat, lon = enu_a_latlon(p[..., 0], p[..., 1], lat0, lon0)
        return dem.sample(lat, lon)
    c = ancla
    xs = np.linspace(c[0] - size / 2, c[0] + size / 2, verts)
    ys = np.linspace(c[1] - size / 2, c[1] + size / 2, verts)
    Hm = alturas(xs, ys)
    # z=0 de la escena: el suelo mas bajo cerca del puente o de la camara (un rio, una calle); los arboles del DSM no son suelo
    near = np.hypot(*np.meshgrid(xs - c[0], ys - c[1])) < 60
    sitio = float(np.percentile(Hm[near], 5))
    Z = Hm - sitio
    to_scene = _a_escena(fr, lat0, lon0)
    step = size / (verts - 1)
    gy, gx = np.gradient(ndimage.gaussian_filter(Z, 1.5), step)
    pendiente = np.degrees(np.arctan(np.hypot(gx, gy)))
    w = capas(Z, pendiente, sitio)
    # un modelo de superficie: sobre el bosque mide las copas. El suelo esta mas abajo; los arboles vuelven encima como follaje
    dosel = float(loc.get("dosel_m", 12.0))
    Z = Z - dosel * ndimage.gaussian_filter(w[..., CAPAS.index("bosque")], 3)
    river = None
    if loc.get("agua_osm", True):                    # el rio del mapa: un modelo de 30 m lo difumina con las orillas
        import osm
        rings = osm.agua(lat0, lon0, log=log)
        if rings:
            river = rasterizar(rings, to_scene, xs, ys)
            Z, level, w = excavar(Z, w, river, step, float(loc.get("prof_rio_m", 1.5)))
            log(f"  terreno: rio de OpenStreetMap, {river.sum() * step * step / 1e4:.0f} ha de agua")
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = float(Z.min()), float(Z.max())
    q = np.round((Z - lo) / max(hi - lo, 1e-3) * 65535).astype(np.uint16)
    Image.fromarray(q[::-1].astype("<u2").copy()).save(out / "heightmap.png")        # fila 0 = borde norte/lejano, como lo lee Unreal
    for k, n in enumerate(CAPAS):
        Image.fromarray((w[..., k][::-1] * 255).astype(np.uint8)).save(out / f"capa_{n}.png")
    scale_z = (hi - lo) * 100 / 512                     # Unreal: 65536 pasos abarcan 512 m con escala Z 100
    meta = {"fuente": CREDITO, "lat": lat0, "lon": lon0, "cota_sitio_m": round(sitio, 2), "lado_m": size, "verts": verts,
            "min_m": round(lo, 2), "max_m": round(hi, 2), "giro_deg": round(math.degrees(fr["angle"]), 2), "ancla": fr["ancla"],
            "unreal": {"posicion_cm": [float(xs[0] * 100), float(-ys[-1] * 100), float((lo + hi) / 2 * 100)],
                       "escala": [step * 100, step * 100, scale_z], "capas": list(CAPAS),
                       "note": "Y invertida para Unreal (mano izquierda): la primera fila del heightmap es el borde lejano (+Y)"}}
    np.savez_compressed(out / "suelo.npz", x=xs.astype(np.float32), y=ys.astype(np.float32), z=Z.astype(np.float32))
    credits = [CREDITO]
    if river is not None:
        import osm
        credits.append(osm.CREDITO)
        V, F = malla_agua(river, level, xs, ys)
        np.savez_compressed(out / "agua.npz", v=V.astype(np.float32), f=F.astype(np.int32))
    (out / "SOURCE.md").write_text("# Fuentes de este terreno\n\n" + "\n".join(f"- {c_}" for c_ in credits) + "\n", encoding="utf-8")
    despejar = [to_scene(*p) for p in loc.get("extremos_puente", [])]
    trees = bosque(xs, ys, Z, w, pendiente, despejar, int(loc.get("max_arboles", 200000)), float(loc.get("separacion_arboles_m", 7.0)))
    np.save(out / "bosque.npy", trees)
    guardar_json(out / "follaje.json", follaje_json(trees))
    meta["bosque"] = {"archivo": str(out / "bosque.npy"), "count": len(trees)}
    meta["archivo_suelo"] = str(out / "suelo.npz")
    meta["fuentes"] = credits
    if river is not None:
        meta["archivo_agua"] = str(out / "agua.npz")
    meta["extremos_puente_xy"] = [list(map(float, p)) for p in despejar]
    guardar_json(out / "terreno.json", meta)
    k = max(1, (verts - 1) // 400)                       # una rejilla gruesa para Blender: celdas de 10 m
    meta["rejilla"] = {"x": xs[::k].round(2).tolist(), "y": ys[::k].round(2).tolist(), "z": Z[::k, ::k].round(2).tolist(),
                    "capa": w[::k, ::k].argmax(-1).astype(int).tolist()}
    r = float(loc.get("detalle_m", 450))               # donde se camina: todo el detalle del modelo
    ci = (xs > c[0] - r) & (xs < c[0] + r)
    ri = (ys > c[1] - r) & (ys < c[1] + r)
    meta["fina"] = {"x": xs[ci].round(2).tolist(), "y": ys[ri].round(2).tolist(), "z": Z[np.ix_(ri, ci)].round(2).tolist(),
                    "capa": w[np.ix_(ri, ci)].argmax(-1).astype(int).tolist()}
    log(f"  terreno: {size / 1000:.1f} km, {lo:.0f}..{hi:.0f} m alrededor del sitio ({sitio:.0f} m sobre el nivel del mar), {len(trees)} arboles")
    return meta


def capas(Z: np.ndarray, pendiente: np.ndarray, sitio: float) -> np.ndarray:
    """Pesos (agua, grava, hierba, bosque, roca) segun altura y pendiente: roca en lo empinado o alto, bosque bajo el
    limite del arbolado, agua en el suelo llano mas bajo del valle, grava en su borde."""
    alt = Z + sitio
    flat = pendiente < 4
    agua = flat & (Z < 1.0)
    agua = ndimage.binary_opening(agua, iterations=2)
    edge = ndimage.binary_dilation(agua, iterations=3) & ~agua
    roca = (pendiente > 38) | (alt > 2300)
    bosque = ~roca & ~agua & ~edge & (alt < 2150) & (pendiente > 3)
    hierba = ~(roca | bosque | agua | edge)
    w = np.stack([agua, edge, hierba, bosque, roca], -1).astype(np.float32)
    w = ndimage.gaussian_filter(w, (1.5, 1.5, 0))         # transiciones suaves entre capas
    return w / np.maximum(w.sum(-1, keepdims=True), 1e-6)


ESPECIES = ("picea", "abeto", "pino")                    # el orden de la columna de variante; las mallas son SM_conifera_<especie>


def follaje_json(T) -> dict:
    """Arboles para Unreal: cm, Y invertida, y la especie de cada uno."""
    return {"fuente": "Escenas3D: coniferas donde esta la capa de bosque, en pendientes de menos de 40 grados",
            "columnas": ["x_cm", "y_cm", "z_cm", "yaw_deg", "escala", "especies"], "especies": list(ESPECIES),
            "instancias": [[round(x * 100, 1), round(-y * 100, 1), round(z * 100, 1), round(r, 1), round(s, 3), int(v)]
                          for x, y, z, r, s, v in np.asarray(T).tolist()]}


def bosque(xs, ys, Z, w, pendiente, despejar, limite: int, separacion: float) -> np.ndarray:
    """Instancias de arbol (x, y, z, giro en grados, escala) en el marco de la escena: una rejilla con jitter donde esta la capa
    de bosque, que se aclara en sus bordes; ninguna en roca empinada, en el agua ni a menos de 15 m del puente (`keep_clear`: sus dos extremos)."""
    rng = np.random.default_rng(7)
    step = xs[1] - xs[0]
    gx = np.arange(xs[0] + separacion / 2, xs[-1], separacion)
    gy = np.arange(ys[0] + separacion / 2, ys[-1], separacion)
    X, Y = np.meshgrid(gx, gy)
    X = X + rng.uniform(-.45, .45, X.shape) * separacion
    Y = Y + rng.uniform(-.45, .45, Y.shape) * separacion
    c, r = (X - xs[0]) / step, (Y - ys[0]) / step
    f = ndimage.map_coordinates(w[..., CAPAS.index("bosque")], [r, c], order=1)
    sl = ndimage.map_coordinates(pendiente, [r, c], order=1)
    keep = (rng.random(X.shape) < (f - .35) / .4) & (sl < 40)
    if len(despejar) == 2:
        a, b = np.asarray(despejar[0]), np.asarray(despejar[1])
        d = b - a
        t = np.clip(((X - a[0]) * d[0] + (Y - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
        keep &= np.hypot(X - a[0] - t * d[0], Y - a[1] - t * d[1]) > 15
    X, Y, r, c = X[keep], Y[keep], r[keep], c[keep]
    if len(X) > limite:                                # demasiados: se quedan los mas cercanos a la escena, que es donde se ven
        k = np.argsort(np.hypot(X, Y))[:limite]
        X, Y, r, c = X[k], Y[k], r[k], c[k]
    z = ndimage.map_coordinates(Z, [r, c], order=1) - .3
    # especie: pino contorta en el fondo del valle, bajo y suave; abeto subalpino en lo alto; picea de Engelmann en medio y junto al agua
    s_ = ndimage.map_coordinates(pendiente, [r, c], order=1)
    u = rng.random(len(X))
    p_pine = np.clip(.55 - z / 300 - s_ / 60, .05, .6)
    p_fir = np.clip((z - 250) / 500, .05, .7)
    var = np.where(u < p_pine, 2, np.where(u < p_pine + p_fir, 1, 0))
    return np.column_stack([X, Y, z, rng.uniform(0, 360, len(X)), rng.uniform(.6, 1.25, len(X)), var]).astype(np.float32)


def rasterizar(rings, to_scene, xs, ys) -> np.ndarray:
    """Anillos de agua (lat, lon) -> mascara booleana en la rejilla del terreno (filas: y, columnas: x). Se recortan los huecos (islas)."""
    from PIL import ImageDraw
    step = xs[1] - xs[0]
    im = Image.new("L", (len(xs), len(ys)), 0)
    dr = ImageDraw.Draw(im)
    for hole in (False, True):
        for ring, h in rings:
            if h != hole or len(ring) < 3:
                continue
            P = np.array([to_scene(la, lo) for la, lo in ring])
            dr.polygon([((x - xs[0]) / step, (y - ys[0]) / step) for x, y in P], fill=0 if hole else 1)
    return np.asarray(im, bool)


def excavar(Z, w, river, step, depth):
    """Nivel del agua desde las alturas del modelo dentro del rio (suavizado a lo largo), un lecho `depth` por debajo con orillas en talud,
    y las capas: grava de lecho bajo el agua, y sin los lagos que inventaba la deduccion de suelo llano cerca del rio."""
    m = river.astype(np.float32)
    s = 60 / step                                     # 60 m: el nivel sigue al valle, no al ruido
    num, den = ndimage.gaussian_filter(np.where(river, Z, 0), s), ndimage.gaussian_filter(m, s)
    level = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0)
    low = ndimage.grey_erosion(np.where(river, Z, 1e4), size=5)            # donde el modelo esta aun mas bajo, manda el
    level = np.where(river, np.minimum(level, ndimage.gaussian_filter(np.where(low < 1e3, low, level), s / 3) + .3), level)
    dist = ndimage.distance_transform_edt(river) * step
    lecho = level - np.minimum(depth, .25 + dist * .15)
    near = ndimage.binary_dilation(river, iterations=3) & ~river            # las orillas justo por encima del agua
    Z = np.where(river, lecho, np.where(near, np.maximum(Z, level + .4), Z))
    w = w.copy()
    wi, gi, fi = CAPAS.index("agua"), CAPAS.index("grava"), CAPAS.index("bosque")
    zone = ndimage.binary_dilation(river, iterations=int(300 / step))      # alrededor del rio del mapa, manda el mapa
    w[..., wi] = np.where(zone, river.astype(np.float32), w[..., wi])
    w[..., gi] = np.where(near, 1.0, w[..., gi])
    w[..., fi] = np.where(river | near, 0, w[..., fi])
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-6)
    return Z, np.where(river, level, np.nan), w


def malla_agua(river, level, xs, ys):
    """La superficie del agua: un cuadrado por celda de rio a su nivel (un poco pasado de los bordes, para que las orillas lo cierren)."""
    m = ndimage.binary_dilation(river, iterations=1)
    lv = np.where(np.isnan(level), np.nan, level)
    filled = ndimage.grey_dilation(np.nan_to_num(lv, nan=-1e4), size=3)
    lv = np.where(np.isnan(lv), filled, lv)
    r, c = np.nonzero(m[:-1, :-1] & m[1:, 1:])
    if not len(r):
        return np.zeros((0, 3)), np.zeros((0, 4), int)
    key = {}
    V, F = [], []

    def vid(i, j):
        """Indice del vertice (i, j) de la rejilla, anadido una sola vez."""
        k = (i, j)
        if k not in key:
            key[k] = len(V)
            V.append((xs[j], ys[i], lv[min(i, len(ys) - 1), min(j, len(xs) - 1)]))
        return key[k]
    for i, j in zip(r.tolist(), c.tolist()):
        F.append((vid(i, j), vid(i, j + 1), vid(i + 1, j + 1), vid(i + 1, j)))
    V = np.array(V, float)
    V[:, 2] = np.where(V[:, 2] < -1e3, np.nanmedian(V[V[:, 2] > -1e3, 2]), V[:, 2])
    return V, np.array(F, int)
