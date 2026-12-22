"""Materials: colors measured in the photo + Poly Haven CC0 textures (cached) tinted to that color.

Everything ends up as images and constants (nothing procedural) so FBX/GLB and Unreal receive it the same.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import requests
from PIL import Image

import geometry as geo
from common import CABINETS, D_LIB, save_json, read_json, slug

CAB = {"User-Agent": "scene-generator/1.0"}         # Poly Haven asks for its own one; no personal data
API = "https://api.polyhaven.com"

# family -> (Poly Haven ids by preference, meters per repeat, roughness, metal, rotate grain)
FAMILIES = {
    "wood": (["oak_veneer_02", "oak_veneer_03", "fine_grained_wood"], 0.9, .42, 0, False),
    "wood_floor": (["laminate_floor_02", "laminate_floor_03"], 1.6, .5, 0, False),
    "plaster": (["plastered_wall_04", "plastered_wall_02"], 2.0, .85, 0, False),
    "vinyl": (["old_linoleum_flooring_01", "linoleum_brown"], 1.5, .45, 0, False),
    "floor_tile": (["floor_tiles_06", "interior_tiles"], 1.6, .35, 0, False),
    "rug_mat": (["dirty_carpet", "fabric_pattern_05"], 1.5, .95, 0, False),
    "concrete": (["concrete_floor_worn_001", "rough_concrete"], 2.0, .8, 0, False),
    "brick": (["red_brick_03", "brick_wall_04"], 2.0, .85, 0, False),
    "asphalt": (["clean_asphalt", "asphalt_04"], 3.0, .92, 0, False),
    "lawn": (["leafy_grass", "sparse_grass"], 1.6, .95, 0, False),
    "soil": (["farm_soil", "brown_mud_03"], 1.8, .95, 0, False),
    "sidewalk": (["concrete_floor_worn_001", "rough_concrete"], 2.0, .85, 0, False),
    "gravel": (["gravel_concrete_03"], 1.5, .95, 0, False),
    "rock": (["rock_boulder_dry", "rock_face_03"], 1.2, .9, 0, False),
    "boards": (["weathered_brown_planks", "brown_planks_03"], 1.8, .8, 0, False),
}
WORDS = [("wood_floor", ("wood floor", "parquet", "laminate floor", "hardwood", "plank")), ("vinyl", ("vinyl", "linoleum", "vinilo", "linoleo")),
            ("floor_tile", ("tile", "ceramic", "baldosa", "azulejo")), ("rug_mat", ("carpet", "moqueta")), ("concrete", ("concrete", "cement", "hormigon")),
            ("brick", ("brick", "ladrillo")), ("wood", ("wood", "oak", "walnut", "pine", "madera", "roble")), ("plaster", ("plaster", "paint", "drywall", "yeso", "pintura"))]


def family_of(text: str, default_: str | None = None) -> str | None:
    """Material family named by a text (wood, tile, plaster...), or `default`."""
    t = text.lower()
    return next((f for f, ps in WORDS if any(p in t for p in ps)), default_)


# ------------------------------------------------------------------ color
def to_linear(c):
    """sRGB 0..1 -> linear. Light math is always done in linear."""
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def a_srgb(c):
    """Linear -> sRGB 0..1."""
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def mask_color(img: np.ndarray, m: np.ndarray, pct=(35, 85)) -> list[float]:
    """Representative sRGB color 0..1: mean of the medium-high luminance band (neither shadows nor highlights)."""
    p = img[geo.erode(m, 2)].astype(float) / 255
    if not len(p):
        return [.6, .6, .6]
    l = p @ [.2126, .7152, .0722]
    a, b = np.percentile(l, pct)
    return p[(l >= a) & (l <= b)].mean(0).tolist()


def dominant_colors(img: np.ndarray, m: np.ndarray, k=3) -> list[list[float]]:
    """The `k` main colors of an area, from most to least abundant."""
    from scipy.cluster.vq import kmeans2
    p = img[geo.erode(m, 2)].astype(float) / 255
    if len(p) < 50:
        return [[.6, .6, .6]] * k
    p = p[np.random.default_rng(0).choice(len(p), min(len(p), 5000), replace=False)]
    c, et = kmeans2(p, k, minit="++", seed=0)
    return c[np.argsort(-np.bincount(et, minlength=k))].tolist()


def common_color(img: np.ndarray, objs: list[dict]) -> list[float] | None:
    """Color of a furniture set: median brightness, and hue of the light they return all together.

    In shadow the photo crushes the weak channel and the wood looks more saturated than it is: lit areas rule."""
    if not objs:
        return None
    cs = to_linear(np.array([mask_color(img, geo.load_mask(o["mask"])) for o in objs]))
    order = np.argsort(cs.sum(1))
    w = np.cumsum([objs[i]["area"] for i in order])
    Y = np.array([.2126, .7152, .0722])
    level = cs[order[int(np.searchsorted(w, w[-1] / 2))]] @ Y
    light = np.average(cs, axis=0, weights=[o["area"] for o in objs])
    return a_srgb(np.clip(light * level / max(light @ Y, 1e-4), 0, 1)).tolist()


def fill_by_repeating(t: np.ndarray, margin=24) -> np.ndarray:
    """How to fill in, for repeating patterns: what is covered is copied from the same patch shifted by what fits best."""
    from scipy import ndimage
    H, W = t.shape[:2]
    free = ~ndimage.binary_dilation(t[..., 3] <= 127, iterations=margin)
    if free.all() or free.mean() < .15:
        return fill(t, margin)
    # remove the photo's light gradient: otherwise the shadow would fit and not the pattern

    def soft(m, s):
        p = np.maximum(ndimage.gaussian_filter(m.astype(float), s), 1e-4)
        return np.dstack([ndimage.gaussian_filter(lin[..., k] * m, s) / p for k in range(3)])
    lin = np.log(np.maximum(to_linear(t[..., :3].astype(float) / 255), 2e-3))
    back = soft(free, H / 7)
    shadow = ndimage.gaussian_filter((lin - back).mean(-1) * free, H / 60) / np.maximum(ndimage.gaussian_filter(free.astype(float), H / 60), .05)
    free &= ~ndimage.binary_dilation(shadow < -max(.28, 3 * float(np.median(np.abs((lin - back).mean(-1)[free])))), iterations=margin // 2)
    if free.mean() < .15:
        return fill(t, margin)
    back = soft(free, H / 7)
    t = np.dstack([a_srgb(np.exp(lin - back + back[free].mean(0))) * 255, t[..., 3]]).astype(np.uint8)
    n = 96
    det = ndimage.gaussian_filter((lin - back).mean(-1) * free, H / n / 2)
    ch = np.asarray(Image.fromarray(det.astype(np.float32)).resize((n, n), Image.BOX)).astype(float)
    ml = np.asarray(Image.fromarray((free * 255).astype(np.uint8)).resize((n, n), Image.BOX)) > 250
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
    # only the shifts that are a peak of similarity: the periods of the pattern
    notes = [(v, dy, dx) for (dy, dx), v in M.items()
             if all(v <= M.get((dy + i, dx + j), 1) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2))]
    sal, done_list = t[..., :3].copy(), free.copy()
    yy, xx = np.mgrid[:H, :W]
    for _, dy, dx in sorted(notes)[:60]:
        for s in (1, -1):
            y, x = yy + s * dy * H // n, xx + s * dx * W // n
            z = ~done_list & (y >= 0) & (y < H) & (x >= 0) & (x < W)
            z[z] = free[y[z], x[z]]
            sal[z] = t[y[z], x[z], :3]
            done_list |= z
        if done_list.all():
            break
    return fill(np.dstack([sal, np.where(done_list, 255, 0)]).astype(np.uint8), 0)


def fill(t: np.ndarray, margin=12) -> np.ndarray:
    """RGBA -> RGB with what is covered (alpha 0) replaced by the nearest visible pixel."""
    from scipy import ndimage
    occluded = t[..., 3] <= 127
    if not occluded.any() or occluded.all():
        return t[..., :3]
    width = ndimage.binary_dilation(occluded, iterations=margin) if margin else occluded
    if width.all():
        width = occluded
    _, (iy, ix) = ndimage.distance_transform_edt(width, return_indices=True)
    return t[iy, ix, :3]


# ------------------------------------------------------------------ Poly Haven
class Library:
    """Poly Haven CC0 textures saved in library/materials, with a download limit."""

    def __init__(self, cfg: dict, log=print):
        """Reads the `materials` section of the configuration and creates the folder."""
        self.cfg, self.log = cfg["materials"], log
        self.dir = D_LIB / "materials"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.offline = not self.cfg.get("polyhaven", True)
        self.own: dict[str, dict] = {}                # family -> {base, scale_m} taken from the scene photo

    def _mb(self) -> float:
        """Megabytes already downloaded."""
        return sum(f.stat().st_size for f in self.dir.glob("*/ph_*")) / 1e6

    def texture(self, pid: str) -> dict | None:
        """Poly Haven base/rough/normal maps, from the cache or downloaded. None if there is no network or quota."""
        d = self.dir / pid
        idx = read_json(d / "index.json")
        if idx and all((d / f).exists() for f in idx["maps"].values()):
            return {k: str(d / f) for k, f in idx["maps"].items()}
        if self.offline:
            return None
        if self._mb() > self.cfg.get("total_limit_mb", 200) - 15:
            self.log("  materials: download quota reached; going on with plain colors")
            return None
        try:
            fs = requests.get(f"{API}/files/{pid}", headers=CAB, timeout=20)
            fs.raise_for_status()
            fs, res, maps = fs.json(), self.cfg.get("resolution", "1k"), {}
            for role_, keys_ in (("base", ("Diffuse", "diffuse")), ("rough", ("Rough",)), ("normal", ("nor_gl",))):
                k = next((c for c in keys_ if c in fs), None)
                if not k or res not in fs[k] or "jpg" not in fs[k][res]:
                    continue
                a = fs[k][res]["jpg"]
                r = requests.get(a["url"], headers=CAB, timeout=60)
                r.raise_for_status()
                if hashlib.md5(r.content).hexdigest() != a["md5"]:
                    raise ValueError(f"corrupt download of {pid}/{k}")
                d.mkdir(exist_ok=True)
                (d / f"ph_{role_}.jpg").write_bytes(r.content)
                maps[role_] = f"ph_{role_}.jpg"
            if "base" not in maps:
                return None
            save_json(d / "index.json", {"id": pid, "license": "CC0", "origin": f"https://polyhaven.com/a/{pid}", "maps": maps})
            self.log(f"  materials: {pid} (Poly Haven, CC0)")
            return {k: str(d / f) for k, f in maps.items()}
        except Exception as e:
            self.log(f"  materials: no {pid} ({type(e).__name__}); using an alternative")
            if isinstance(e, requests.ConnectionError):
                self.offline = True
            return None

    def sky(self, pid="kloofendal_48d_partly_cloudy_puresky", res="2k") -> str | None:
        """Poly Haven CC0 HDRI, with the same cache and quota as the textures."""
        f = self.dir / pid / "ph_sky.hdr"
        if f.exists():
            return str(f)
        if self.offline or self._mb() > self.cfg.get("total_limit_mb", 200) - 15:
            return None
        try:
            a = requests.get(f"{API}/files/{pid}", headers=CAB, timeout=20).json()["hdri"][res]["hdr"]
            r = requests.get(a["url"], headers=CAB, timeout=120)
            r.raise_for_status()
            if hashlib.md5(r.content).hexdigest() != a["md5"]:
                raise ValueError("corrupt download")
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(r.content)
            save_json(f.parent / "index.json", {"id": pid, "license": "CC0", "origin": f"https://polyhaven.com/a/{pid}", "maps": {"sky": f.name}})
            self.log(f"  materials: sky {pid} (Poly Haven, CC0)")
            return str(f)
        except Exception as e:
            self.log(f"  materials: no sky {pid} ({type(e).__name__}); using a plain blue")
            return None

    def family(self, name: str, color: list[float], target: Path, strength=.9) -> dict:
        """Material spec of a family, with the texture tinted to the given color."""
        ids, esc, rough, metal, rotate = FAMILIES[name]
        own_tex = self.own.get(name)
        if own_tex:
            mark = hashlib.sha1(Path(own_tex["base"]).read_bytes()).hexdigest()[:6]   # another photo, another texture: do not reuse the previous one
            base = tint(Path(own_tex["base"]), color, target / f"T_{slug(name)}_photo_{_h(color)}_{mark}.jpg", 1.0)
            return {"color": color, "tex": {"base": str(base)}, "scale_m": own_tex["scale_m"], "rough": rough, "metal": metal,
                    "rotate": rotate, "family": name, "origin": "photo + FLUX"}
        for pid in ids:
            t = self.texture(pid)
            if t:
                base = tint(Path(t["base"]), color, target / f"T_{slug(name)}_{_h(color)}.jpg", strength)
                return {"color": color, "tex": {**t, "base": str(base)}, "scale_m": esc, "rough": rough, "metal": metal,
                        "rotate": rotate, "family": name, "origin": pid}
        return {"color": color, "rough": rough, "metal": metal, "family": name}


def _h(c) -> str:
    """Color in hexadecimal, for file names."""
    return "".join(f"{int(np.clip(x, 0, 1) * 255):02x}" for x in c[:3])


def tint(src: Path, color, dst: Path, strength=1.0) -> Path:
    """Multiplies the texture (in linear) so its mean is `color`, keeping the variation."""
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = to_linear(np.asarray(Image.open(src).convert("RGB"), float) / 255)
    g = (to_linear(color[:3]) / np.maximum(t.reshape(-1, 3).mean(0), 1e-3)) ** strength
    Image.fromarray((a_srgb(t * g) * 255).astype(np.uint8)).save(dst, quality=93)
    return dst


def _detail(a: np.ndarray, m: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(smoothed log-luminance, fine detail), ignoring what is outside the mask."""
    from scipy import ndimage
    l = np.log(np.maximum(to_linear(a[..., :3].astype(float) / 255) @ [.2126, .7152, .0722], 2e-3))
    w = np.ones(l.shape) if m is None else m.astype(float)
    s = max(l.shape) / 12
    base = ndimage.gaussian_filter(l * w, s, mode="nearest") / np.maximum(ndimage.gaussian_filter(w, s, mode="nearest"), 1e-3)
    return base, l - base


def match_contrast(tex: Image.Image, photo: np.ndarray, m: np.ndarray, cap=2.5) -> Image.Image:
    """Raises the fine contrast of the texture up to what the material has in the photo. It never lowers it."""
    if m.sum() < 400:
        return tex
    a = np.asarray(tex.convert("RGB").resize((photo.shape[1], photo.shape[0]), Image.LANCZOS))
    wanted, have = (float(np.subtract(*np.percentile(d, (90, 10)))) for d in (_detail(photo, m)[1][m], _detail(a)[1]))
    g = float(np.clip(1.3 * wanted / max(have, 1e-3), 1, cap))   # 1.3: the AgX curve flattens contrast
    t = to_linear(np.asarray(tex.convert("RGB"), float) / 255)
    Y = np.maximum(t @ [.2126, .7152, .0722], 2e-3)[..., None]
    return Image.fromarray((a_srgb(t * (Y / np.exp(np.log(Y).mean())) ** (g - 1)) * 255).astype(np.uint8))   # only the light: the hue is not exaggerated


def flatten(img: Image.Image) -> Image.Image:
    """Removes large light and color patches, which would look like a print when the texture repeats."""
    from scipy import ndimage
    l = np.log(np.maximum(to_linear(np.asarray(img.convert("RGB"), float) / 255), 2e-3))
    h = l.shape[0]
    Y = l.mean(-1, keepdims=True)
    f = lambda x, s: np.dstack([ndimage.gaussian_filter(x[..., k], s, mode="wrap") for k in range(x.shape[-1])])
    light, tone = Y - f(Y, h / 6) + Y.mean(), l - Y
    return Image.fromarray((a_srgb(np.exp(light + tone - f(tone, h / 14) + tone.reshape(-1, 3).mean(0))) * 255).astype(np.uint8))


def make_tiling(img: Image.Image, mix=.18) -> Image.Image:
    """Makes an image tileable by blending the opposite edges."""
    a = np.asarray(img.convert("RGB"), float)
    for axis in (0, 1):
        n = a.shape[axis]
        k = int(n * mix)
        a = np.moveaxis(a, axis, 0)
        t = np.linspace(0, 1, k)[:, None, None]
        head = a[:k] * t + a[n - k:] * (1 - t)        # the start continues the end
        a = np.concatenate([head, a[k:n - k]], 0)
        a = np.moveaxis(a, 0, axis)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize(img.size, Image.LANCZOS)


# ------------------------------------------------------------------ materials per template
CHROME = {"color": [.82, .82, .83], "metal": 1.0, "rough": .14}
BLACK = {"color": [.045, .042, .04], "rough": .32}
SPINES = ([.48, .13, .11], [.12, .20, .32], [.08, .08, .09], [.85, .80, .68], [.20, .34, .24], [.78, .58, .20])   # books
BRONZE = {"color": [.20, .15, .11], "metal": .9, "rough": .42}
METALLIC = ("chrome", "metal", "steel", "cromo", "dinette", "acero")   # cromo, acero: Spanish descriptions


def for_object(o: dict, img: np.ndarray, bib: Library, target: Path, scene_colors: dict) -> tuple[dict, dict]:
    """(materials per slot, extra params) of a template object."""
    if o.get("category"):
        import exterior
        return exterior.object_materials(o, img, bib, target)
    m = geo.load_mask(o["mask"])
    c = mask_color(img, m)
    if o["kind"] in CABINETS:                # same set, same color: the differences in the photo are light
        c = scene_colors.get("cabinet", c)
    desc, pl = o.get("description", "").lower(), o["template"]
    if pl in ("cabinet", "bookshelf", "door"):
        fam = family_of(desc, "wood")
        painted = any(x in desc for x in ("white", "painted", "blanco", "pintad")) and "wood" not in desc and "oak" not in desc
        mad = {"color": c, "rough": .45} if painted or fam not in ("wood",) else bib.family("wood", c, target)
        # the texture grain runs along U; on doors it goes vertical
        mat = {"body": mad, "front": {**mad, "rotate": not mad.get("rotate", False)}, "frame": mad, "handle": BRONZE,
               "baseboard": BLACK, "counter": {"color": scene_colors.get("counter", [.62, .42, .32]), "rough": .38}, "metal": CHROME}
        if pl == "bookshelf" and any(x in desc for x in ("book", "libro")) and "empty" not in desc:
            mat |= {f"book{i}": {"color": x, "rough": .7} for i, x in enumerate(SPINES)}
            return mat, {"books": True}
        return mat, {}
    if pl == "table":
        dinette = any(x in desc for x in METALLIC) or _metallic(img, m)
        top = {"color": c, "rough": .3}
        if not dinette and 1 - min(c[:3]) / max(max(c[:3]), .05) < .4 and family_of(desc, "") != "wood":   # grey or white: it is not exposed wood
            return {"body": top, "top": top, "legs": top}, {"style": "wood"}
        if not dinette:
            mad = bib.family("wood", c, target)
            return {"body": mad, "top": mad, "legs": mad}, {"style": "wood"}
        return ({"body": CHROME, "top": top, "edge_band": {**CHROME, "rough": .2}, "legs": CHROME, "low": BLACK, "rubber": BLACK},
                {"style": "dinette"})
    enamel = {"color": c, "rough": .28}
    return ({"body": enamel, "black": BLACK, "metal": CHROME, "panel": {"color": [.10, .085, .075], "rough": .25},
             "sphere": {"color": [.75, .72, .62], "rough": .4}, "handle": {"color": [.16, .11, .085], "rough": .35},
             "counter": enamel}, {})


def _metallic(img, m) -> bool:
    """Without LLM: in the lower half of a chrome table there are plenty of low-saturation, high-contrast greys."""
    ys, xs = np.where(m)
    if len(ys) < 200:
        return False
    s = ys > np.percentile(ys, 55)
    p = img[ys[s], xs[s]].astype(float) / 255
    sat = (p.max(1) - p.min(1)) / np.maximum(p.max(1), .05)
    c = mask_color(img, m)                          # the tabletop cannot have a wood color either
    return bool(1 - min(c) / max(max(c), .05) < .4 and np.median(sat) < .62 and p.max(1).std() > .15)
