"""Materiales: colores medidos en la foto + texturas CC0 de Poly Haven (cacheadas) tenidas a ese color.

Todo acaba en imagenes y constantes (nada procedural) para que FBX/GLB y Unreal lo reciban igual.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import requests
from PIL import Image

import geometria as geo
from comun import ARMARIOS, D_LIB, guardar_json, leer_json, slug

CAB = {"User-Agent": "generador-escenas/1.0"}         # Poly Haven pide uno propio; sin datos personales
API = "https://api.polyhaven.com"

# familia -> (ids de Poly Haven por preferencia, metros por repeticion, rugosidad, metal, girar veta)
FAMILIAS = {
    "madera": (["oak_veneer_02", "oak_veneer_03", "fine_grained_wood"], 0.9, .42, 0, False),
    "madera_suelo": (["laminate_floor_02", "laminate_floor_03"], 1.6, .5, 0, False),
    "yeso": (["plastered_wall_04", "plastered_wall_02"], 2.0, .85, 0, False),
    "vinilo": (["old_linoleum_flooring_01", "linoleum_brown"], 1.5, .45, 0, False),
    "baldosa": (["floor_tiles_06", "interior_tiles"], 1.6, .35, 0, False),
    "alfombra": (["dirty_carpet", "fabric_pattern_05"], 1.5, .95, 0, False),
    "hormigon": (["concrete_floor_worn_001", "rough_concrete"], 2.0, .8, 0, False),
    "ladrillo": (["red_brick_03", "brick_wall_04"], 2.0, .85, 0, False),
    "asfalto": (["clean_asphalt", "asphalt_04"], 3.0, .92, 0, False),
    "cesped": (["leafy_grass", "sparse_grass"], 1.6, .95, 0, False),
    "tierra": (["farm_soil", "brown_mud_03"], 1.8, .95, 0, False),
    "acera": (["concrete_floor_worn_001", "rough_concrete"], 2.0, .85, 0, False),
    "grava": (["gravel_concrete_03"], 1.5, .95, 0, False),
    "roca": (["rock_boulder_dry", "rock_face_03"], 1.2, .9, 0, False),
    "tablas": (["weathered_brown_planks", "brown_planks_03"], 1.8, .8, 0, False),
}
PALABRAS = [("madera_suelo", ("wood floor", "parquet", "laminate floor", "hardwood", "plank")), ("vinilo", ("vinyl", "linoleum", "vinilo", "linoleo")),
            ("baldosa", ("tile", "ceramic", "baldosa", "azulejo")), ("alfombra", ("carpet", "moqueta")), ("hormigon", ("concrete", "cement", "hormigon")),
            ("ladrillo", ("brick", "ladrillo")), ("madera", ("wood", "oak", "walnut", "pine", "madera", "roble")), ("yeso", ("plaster", "paint", "drywall", "yeso", "pintura"))]


def familia_de(texto: str, defecto: str | None = None) -> str | None:
    """Familia de material que nombra un texto (madera, baldosa, yeso...), o `defecto`."""
    t = texto.lower()
    return next((f for f, ps in PALABRAS if any(p in t for p in ps)), defecto)


# ------------------------------------------------------------------ color
def a_lineal(c):
    """sRGB 0..1 -> lineal. Las cuentas con luz se hacen siempre en lineal."""
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def a_srgb(c):
    """Lineal -> sRGB 0..1."""
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def color_mascara(img: np.ndarray, m: np.ndarray, pct=(35, 85)) -> list[float]:
    """Color sRGB 0..1 representativo: media de la banda de luminancia media-alta (ni sombras ni brillos)."""
    p = img[geo.erosionar(m, 2)].astype(float) / 255
    if not len(p):
        return [.6, .6, .6]
    l = p @ [.2126, .7152, .0722]
    a, b = np.percentile(l, pct)
    return p[(l >= a) & (l <= b)].mean(0).tolist()


def colores_dominantes(img: np.ndarray, m: np.ndarray, k=3) -> list[list[float]]:
    """Los `k` colores principales de una zona, del mas al menos abundante."""
    from scipy.cluster.vq import kmeans2
    p = img[geo.erosionar(m, 2)].astype(float) / 255
    if len(p) < 50:
        return [[.6, .6, .6]] * k
    p = p[np.random.default_rng(0).choice(len(p), min(len(p), 5000), replace=False)]
    c, et = kmeans2(p, k, minit="++", seed=0)
    return c[np.argsort(-np.bincount(et, minlength=k))].tolist()


def color_comun(img: np.ndarray, objs: list[dict]) -> list[float] | None:
    """Color de un juego de muebles: luminosidad mediana, y matiz de la luz que devuelven entre todos.

    En sombra la foto aplasta el canal debil y la madera parece mas saturada de lo que es: mandan las zonas iluminadas."""
    if not objs:
        return None
    cs = a_lineal(np.array([color_mascara(img, geo.cargar_mascara(o["mascara"])) for o in objs]))
    orden = np.argsort(cs.sum(1))
    w = np.cumsum([objs[i]["area"] for i in orden])
    Y = np.array([.2126, .7152, .0722])
    nivel = cs[orden[int(np.searchsorted(w, w[-1] / 2))]] @ Y
    luz = np.average(cs, axis=0, weights=[o["area"] for o in objs])
    return a_srgb(np.clip(luz * nivel / max(luz @ Y, 1e-4), 0, 1)).tolist()


def rellenar_repitiendo(t: np.ndarray, margen=24) -> np.ndarray:
    """Como rellenar, para dibujos que se repiten: lo tapado se copia del mismo parche desplazado lo que mejor encaja."""
    from scipy import ndimage
    H, W = t.shape[:2]
    libre = ~ndimage.binary_dilation(t[..., 3] <= 127, iterations=margen)
    if libre.all() or libre.mean() < .15:
        return rellenar(t, margen)
    # fuera el degradado de luz de la foto: si no, encajaria la sombra y no el dibujo

    def suave(m, s):
        p = np.maximum(ndimage.gaussian_filter(m.astype(float), s), 1e-4)
        return np.dstack([ndimage.gaussian_filter(lin[..., k] * m, s) / p for k in range(3)])
    lin = np.log(np.maximum(a_lineal(t[..., :3].astype(float) / 255), 2e-3))
    fondo = suave(libre, H / 7)
    sombra = ndimage.gaussian_filter((lin - fondo).mean(-1) * libre, H / 60) / np.maximum(ndimage.gaussian_filter(libre.astype(float), H / 60), .05)
    libre &= ~ndimage.binary_dilation(sombra < -max(.28, 3 * float(np.median(np.abs((lin - fondo).mean(-1)[libre])))), iterations=margen // 2)
    if libre.mean() < .15:
        return rellenar(t, margen)
    fondo = suave(libre, H / 7)
    t = np.dstack([a_srgb(np.exp(lin - fondo + fondo[libre].mean(0))) * 255, t[..., 3]]).astype(np.uint8)
    n = 96
    det = ndimage.gaussian_filter((lin - fondo).mean(-1) * libre, H / n / 2)
    ch = np.asarray(Image.fromarray(det.astype(np.float32)).resize((n, n), Image.BOX)).astype(float)
    ml = np.asarray(Image.fromarray((libre * 255).astype(np.uint8)).resize((n, n), Image.BOX)) > 250
    M = {}
    for dy in range(0, n * 3 // 4):
        for dx in range(-n * 3 // 4, n * 3 // 4):
            if max(abs(dy), abs(dx)) < n // 10:
                continue
            a = (slice(dy, n), slice(max(dx, 0), n + min(dx, 0)))
            b = (slice(0, n - dy), slice(max(-dx, 0), n - max(dx, 0)))
            z = ml[a] & ml[b]
            if z.sum() > n * n * .05:
                u, v = ch[a][z], ch[b][z]
                M[dy, dx] = -float(np.corrcoef(u, v)[0, 1]) if u.std() > 1e-6 and v.std() > 1e-6 else 0.0
    # solo los desplazamientos que son un pico de parecido: los periodos del dibujo
    notas = [(v, dy, dx) for (dy, dx), v in M.items()
             if all(v <= M.get((dy + i, dx + j), 1) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2))]
    sal, hecho = t[..., :3].copy(), libre.copy()
    yy, xx = np.mgrid[:H, :W]
    for _, dy, dx in sorted(notas)[:60]:
        for s in (1, -1):
            y, x = yy + s * dy * H // n, xx + s * dx * W // n
            z = ~hecho & (y >= 0) & (y < H) & (x >= 0) & (x < W)
            z[z] = libre[y[z], x[z]]
            sal[z] = t[y[z], x[z], :3]
            hecho |= z
        if hecho.all():
            break
    return rellenar(np.dstack([sal, np.where(hecho, 255, 0)]).astype(np.uint8), 0)


def rellenar(t: np.ndarray, margen=12) -> np.ndarray:
    """RGBA -> RGB con lo tapado (alfa 0) sustituido por lo visible mas cercano."""
    from scipy import ndimage
    tapado = t[..., 3] <= 127
    if not tapado.any() or tapado.all():
        return t[..., :3]
    ancho = ndimage.binary_dilation(tapado, iterations=margen) if margen else tapado
    if ancho.all():
        ancho = tapado
    _, (iy, ix) = ndimage.distance_transform_edt(ancho, return_indices=True)
    return t[iy, ix, :3]


# ------------------------------------------------------------------ Poly Haven
class Biblioteca:
    """Texturas CC0 de Poly Haven guardadas en library/materiales, con un limite de descarga."""

    def __init__(self, cfg: dict, log=print):
        """Lee el apartado `materiales` de la configuracion y crea la carpeta."""
        self.cfg, self.log = cfg["materiales"], log
        self.dir = D_LIB / "materiales"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sin_red = not self.cfg.get("polyhaven", True)
        self.propias: dict[str, dict] = {}                # familia -> {base, escala_m} sacada de la foto de la escena

    def _mb(self) -> float:
        """Megas ya descargados."""
        return sum(f.stat().st_size for f in self.dir.glob("*/ph_*")) / 1e6

    def textura(self, pid: str) -> dict | None:
        """Mapas base/rough/normal de Poly Haven, desde la cache o descargados. None si no hay red o cupo."""
        d = self.dir / pid
        idx = leer_json(d / "indice.json")
        if idx and all((d / f).exists() for f in idx["mapas"].values()):
            return {k: str(d / f) for k, f in idx["mapas"].items()}
        if self.sin_red:
            return None
        if self._mb() > self.cfg.get("limite_total_mb", 200) - 15:
            self.log("  materiales: cupo de descargas alcanzado; sigo con colores lisos")
            return None
        try:
            fs = requests.get(f"{API}/files/{pid}", headers=CAB, timeout=20)
            fs.raise_for_status()
            fs, res, mapas = fs.json(), self.cfg.get("resolucion", "1k"), {}
            for rol, claves in (("base", ("Diffuse", "diffuse")), ("rough", ("Rough",)), ("normal", ("nor_gl",))):
                k = next((c for c in claves if c in fs), None)
                if not k or res not in fs[k] or "jpg" not in fs[k][res]:
                    continue
                a = fs[k][res]["jpg"]
                r = requests.get(a["url"], headers=CAB, timeout=60)
                r.raise_for_status()
                if hashlib.md5(r.content).hexdigest() != a["md5"]:
                    raise ValueError(f"descarga corrupta de {pid}/{k}")
                d.mkdir(exist_ok=True)
                (d / f"ph_{rol}.jpg").write_bytes(r.content)
                mapas[rol] = f"ph_{rol}.jpg"
            if "base" not in mapas:
                return None
            guardar_json(d / "indice.json", {"id": pid, "licencia": "CC0", "origen": f"https://polyhaven.com/a/{pid}", "mapas": mapas})
            self.log(f"  materiales: {pid} (Poly Haven, CC0)")
            return {k: str(d / f) for k, f in mapas.items()}
        except Exception as e:
            self.log(f"  materiales: sin {pid} ({type(e).__name__}); uso alternativa")
            if isinstance(e, requests.ConnectionError):
                self.sin_red = True
            return None

    def cielo(self, pid="kloofendal_48d_partly_cloudy_puresky", res="2k") -> str | None:
        """HDRI CC0 de Poly Haven, con la misma cache y el mismo cupo que las texturas."""
        f = self.dir / pid / "ph_cielo.hdr"
        if f.exists():
            return str(f)
        if self.sin_red or self._mb() > self.cfg.get("limite_total_mb", 200) - 15:
            return None
        try:
            a = requests.get(f"{API}/files/{pid}", headers=CAB, timeout=20).json()["hdri"][res]["hdr"]
            r = requests.get(a["url"], headers=CAB, timeout=120)
            r.raise_for_status()
            if hashlib.md5(r.content).hexdigest() != a["md5"]:
                raise ValueError("descarga corrupta")
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(r.content)
            guardar_json(f.parent / "indice.json", {"id": pid, "licencia": "CC0", "origen": f"https://polyhaven.com/a/{pid}", "mapas": {"cielo": f.name}})
            self.log(f"  materiales: cielo {pid} (Poly Haven, CC0)")
            return str(f)
        except Exception as e:
            self.log(f"  materiales: sin cielo {pid} ({type(e).__name__}); uso un azul liso")
            return None

    def familia(self, nombre: str, color: list[float], destino: Path, fuerza=.9) -> dict:
        """Especificacion de material de una familia, con la textura tenida al color dado."""
        ids, esc, rug, metal, girar = FAMILIAS[nombre]
        mia = self.propias.get(nombre)
        if mia:
            marca = hashlib.sha1(Path(mia["base"]).read_bytes()).hexdigest()[:6]   # otra foto, otra textura: no reutilizar la anterior
            base = tenir(Path(mia["base"]), color, destino / f"T_{slug(nombre)}_foto_{_h(color)}_{marca}.jpg", 1.0)
            return {"color": color, "tex": {"base": str(base)}, "escala_m": mia["escala_m"], "rug": rug, "metal": metal,
                    "girar": girar, "familia": nombre, "origen": "foto + FLUX"}
        for pid in ids:
            t = self.textura(pid)
            if t:
                base = tenir(Path(t["base"]), color, destino / f"T_{slug(nombre)}_{_h(color)}.jpg", fuerza)
                return {"color": color, "tex": {**t, "base": str(base)}, "escala_m": esc, "rug": rug, "metal": metal,
                        "girar": girar, "familia": nombre, "origen": pid}
        return {"color": color, "rug": rug, "metal": metal, "familia": nombre}


def _h(c) -> str:
    """Color en hexadecimal, para los nombres de archivo."""
    return "".join(f"{int(np.clip(x, 0, 1) * 255):02x}" for x in c[:3])


def tenir(src: Path, color, dst: Path, fuerza=1.0) -> Path:
    """Multiplica la textura (en lineal) para que su media sea `color`, conservando la variacion."""
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = a_lineal(np.asarray(Image.open(src).convert("RGB"), float) / 255)
    g = (a_lineal(color[:3]) / np.maximum(t.reshape(-1, 3).mean(0), 1e-3)) ** fuerza
    Image.fromarray((a_srgb(t * g) * 255).astype(np.uint8)).save(dst, quality=93)
    return dst


def _detalle(a: np.ndarray, m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(log-luminancia suavizada, detalle fino), ignorando lo que queda fuera de la mascara."""
    from scipy import ndimage
    l = np.log(np.maximum(a_lineal(a[..., :3].astype(float) / 255) @ [.2126, .7152, .0722], 2e-3))
    w = np.ones(l.shape) if m is None else m.astype(float)
    s = max(l.shape) / 12
    base = ndimage.gaussian_filter(l * w, s, mode="nearest") / np.maximum(ndimage.gaussian_filter(w, s, mode="nearest"), 1e-3)
    return base, l - base


def igualar_contraste(tex: Image.Image, foto: np.ndarray, m: np.ndarray, tope=2.5) -> Image.Image:
    """Aumenta el contraste fino de la textura hasta el que tiene el material en la foto. Nunca lo reduce."""
    if m.sum() < 400:
        return tex
    a = np.asarray(tex.convert("RGB").resize((foto.shape[1], foto.shape[0]), Image.LANCZOS))
    quiero, tengo = (float(np.subtract(*np.percentile(d, (90, 10)))) for d in (_detalle(foto, m)[1][m], _detalle(a)[1]))
    g = float(np.clip(1.3 * quiero / max(tengo, 1e-3), 1, tope))   # 1.3: la curva de AgX aplana el contraste
    t = a_lineal(np.asarray(tex.convert("RGB"), float) / 255)
    Y = np.maximum(t @ [.2126, .7152, .0722], 2e-3)[..., None]
    return Image.fromarray((a_srgb(t * (Y / np.exp(np.log(Y).mean())) ** (g - 1)) * 255).astype(np.uint8))   # solo la luz: el matiz no se exagera


def aplanar(img: Image.Image) -> Image.Image:
    """Quita manchas de luz y de color grandes, que al repetir la textura se verian como un estampado."""
    from scipy import ndimage
    l = np.log(np.maximum(a_lineal(np.asarray(img.convert("RGB"), float) / 255), 2e-3))
    h = l.shape[0]
    Y = l.mean(-1, keepdims=True)
    f = lambda x, s: np.dstack([ndimage.gaussian_filter(x[..., k], s, mode="wrap") for k in range(x.shape[-1])])
    luz, tono = Y - f(Y, h / 6) + Y.mean(), l - Y
    return Image.fromarray((a_srgb(np.exp(luz + tono - f(tono, h / 14) + tono.reshape(-1, 3).mean(0))) * 255).astype(np.uint8))


def hacer_mosaico(img: Image.Image, mezcla=.18) -> Image.Image:
    """Vuelve repetible una imagen fundiendo los bordes opuestos."""
    a = np.asarray(img.convert("RGB"), float)
    for eje in (0, 1):
        n = a.shape[eje]
        k = int(n * mezcla)
        a = np.moveaxis(a, eje, 0)
        t = np.linspace(0, 1, k)[:, None, None]
        cabeza = a[:k] * t + a[n - k:] * (1 - t)        # el principio continua el final
        a = np.concatenate([cabeza, a[k:n - k]], 0)
        a = np.moveaxis(a, 0, eje)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize(img.size, Image.LANCZOS)


# ------------------------------------------------------------------ materiales por plantilla
CROMO = {"color": [.82, .82, .83], "metal": 1.0, "rug": .14}
NEGRO = {"color": [.045, .042, .04], "rug": .32}
LOMOS = ([.48, .13, .11], [.12, .20, .32], [.08, .08, .09], [.85, .80, .68], [.20, .34, .24], [.78, .58, .20])   # libros
BRONCE = {"color": [.20, .15, .11], "metal": .9, "rug": .42}
METALICO = ("chrome", "metal", "steel", "cromo", "dinette", "acero")


def para_objeto(o: dict, img: np.ndarray, bib: Biblioteca, destino: Path, colores_escena: dict) -> tuple[dict, dict]:
    """(materiales por hueco, params extra) de un objeto de plantilla."""
    if o.get("clase"):
        import exterior
        return exterior.materiales_objeto(o, img, bib, destino)
    m = geo.cargar_mascara(o["mascara"])
    c = color_mascara(img, m)
    if o["tipo"] in ARMARIOS:                # mismo juego, mismo color: las diferencias de la foto son luz
        c = colores_escena.get("armario", c)
    desc, pl = o.get("descripcion", "").lower(), o["plantilla"]
    if pl in ("armario", "estanteria", "puerta"):
        fam = familia_de(desc, "madera")
        pintado = any(x in desc for x in ("white", "painted", "blanco", "pintad")) and "wood" not in desc and "oak" not in desc
        mad = {"color": c, "rug": .45} if pintado or fam not in ("madera",) else bib.familia("madera", c, destino)
        # la veta de las texturas corre en U; en puertas va en vertical
        mat = {"cuerpo": mad, "frente": {**mad, "girar": not mad.get("girar", False)}, "marco": mad, "tirador": BRONCE,
               "zocalo": NEGRO, "encimera": {"color": colores_escena.get("encimera", [.62, .42, .32]), "rug": .38}, "metal": CROMO}
        if pl == "estanteria" and any(x in desc for x in ("book", "libro")) and "empty" not in desc:
            mat |= {f"libro{i}": {"color": x, "rug": .7} for i, x in enumerate(LOMOS)}
            return mat, {"libros": True}
        return mat, {}
    if pl == "mesa":
        dinette = any(x in desc for x in METALICO) or _metalica(img, m)
        top = {"color": c, "rug": .3}
        if not dinette and 1 - min(c[:3]) / max(max(c[:3]), .05) < .4 and familia_de(desc, "") != "madera":   # gris o blanca: no es madera vista
            return {"cuerpo": top, "tablero": top, "patas": top}, {"estilo": "madera"}
        if not dinette:
            mad = bib.familia("madera", c, destino)
            return {"cuerpo": mad, "tablero": mad, "patas": mad}, {"estilo": "madera"}
        return ({"cuerpo": CROMO, "tablero": top, "canto": {**CROMO, "rug": .2}, "patas": CROMO, "bajo": NEGRO, "goma": NEGRO},
                {"estilo": "dinette"})
    esmalte = {"color": c, "rug": .28}
    return ({"cuerpo": esmalte, "negro": NEGRO, "metal": CROMO, "panel": {"color": [.10, .085, .075], "rug": .25},
             "esfera": {"color": [.75, .72, .62], "rug": .4}, "tirador": {"color": [.16, .11, .085], "rug": .35},
             "encimera": esmalte}, {})


def _metalica(img, m) -> bool:
    """Sin LLM: en la mitad inferior de una mesa cromada abundan grises poco saturados y con mucho contraste."""
    ys, xs = np.where(m)
    if len(ys) < 200:
        return False
    s = ys > np.percentile(ys, 55)
    p = img[ys[s], xs[s]].astype(float) / 255
    sat = (p.max(1) - p.min(1)) / np.maximum(p.max(1), .05)
    c = color_mascara(img, m)                          # el tablero tampoco puede tener color de madera
    return bool(1 - min(c) / max(max(c), .05) < .4 and np.median(sat) < .62 and p.max(1).std() > .15)
