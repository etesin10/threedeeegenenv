"""Geometria de la escena a partir del mapa de puntos de MoGe: suelo, ejes de la habitacion, paredes,
camara y caja 3D de cada objeto. Todo en metros. Sin LLM.

Marco de la habitacion: Z arriba, suelo en z=0, +Y hacia el fondo, +X a la derecha, origen bajo la camara.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def cargar_mascara(ruta) -> np.ndarray:
    """Mascara PNG -> matriz de booleanos."""
    return np.asarray(Image.open(ruta).convert("L")) > 127


def erosionar(m: np.ndarray, px: int) -> np.ndarray:
    """Encoge la mascara `px` pixeles para evitar los bordes, salvo que asi casi desaparezca."""
    e = ndimage.binary_erosion(m, iterations=px) if px else m
    return e if e.sum() > max(30, m.sum() * 0.2) else m


def plano_ransac(P: np.ndarray, tol=0.015, n=400, seed=0) -> tuple[np.ndarray, float, float]:
    """Plano n·p = d con mas inliers. Devuelve (normal, d, fraccion_inliers)."""
    rng = np.random.default_rng(seed)
    Q = P[rng.choice(len(P), min(len(P), 6000), replace=False)]
    mejor, inl = None, -1
    for _ in range(n):
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        nn = np.cross(b - a, c - a)
        l = np.linalg.norm(nn)
        if l < 1e-9:
            continue
        nn /= l
        k = (np.abs(Q @ nn - nn @ a) < tol * max(1, np.median(np.linalg.norm(Q, axis=1)) / 3)).sum()
        if k > inl:
            mejor, inl = (nn, nn @ a), k
    nn, d = mejor
    for _ in range(3):
        I = Q[np.abs(Q @ nn - d) < tol * 1.5]
        c = I.mean(0)
        nn2 = np.linalg.svd(I - c, full_matrices=False)[2][2]
        nn = nn2 if nn2 @ nn > 0 else -nn2
        d = float(nn @ c)
    return nn, float(d), float((np.abs(Q @ nn - d) < tol * 1.5).mean())


def normales(P: np.ndarray, paso=3) -> np.ndarray:
    """Direccion hacia la que mira la superficie en cada pixel."""
    dx = np.roll(P, -paso, 1) - np.roll(P, paso, 1)
    dy = np.roll(P, -paso, 0) - np.roll(P, paso, 0)
    n = np.cross(dy, dx)
    with np.errstate(all="ignore"):
        return n / np.linalg.norm(n, axis=2, keepdims=True)


def marco_habitacion(P: np.ndarray, suelo: np.ndarray | None, paredes: np.ndarray | None) -> dict:
    """R (3x3) y t tales que p_hab = R @ p_cam + t."""
    ok = np.isfinite(P).all(2)
    N = normales(P)
    if suelo is not None and (suelo & ok).sum() > 300:
        arriba, d, calidad = plano_ransac(P[erosionar(suelo, 3) & ok])
    else:                                   # sin suelo visible: superficies mas horizontales
        horiz = ok & (np.abs(N[..., 1]) > 0.75)
        arriba, d, calidad = plano_ransac(P[horiz] if horiz.sum() > 300 else P[ok])
    if arriba[1] > 0:                       # la Y de OpenCV apunta abajo
        arriba, d = -arriba, -d
    # ejes Manhattan: giro (mod 90) mas votado por las normales horizontales
    M = ok if paredes is None or (paredes & ok).sum() < 2000 else paredes & ok
    n = N[M]
    n = n[np.isfinite(n).all(1)]
    n = n[np.abs(n @ arriba) < 0.2]
    ad = np.array([0, 0, 1.0]) - arriba * arriba[2]
    ad /= np.linalg.norm(ad)
    de = np.cross(ad, arriba)
    ang = np.degrees(np.arctan2(n @ de, n @ ad)) % 90
    h, _ = np.histogram(ang, 180, (0, 90))
    h = ndimage.gaussian_filter1d(h.astype(float), 3, mode="wrap")
    giro = (np.argmax(h) + 0.5) / 2 if len(ang) else 0.0
    if len(ang):
        dif = (ang - giro + 45) % 90 - 45
        giro += float(np.median(dif[np.abs(dif) < 6])) if (np.abs(dif) < 6).any() else 0
    if giro > 45:
        giro -= 90
    a = np.radians(giro)
    ejeY = ad * np.cos(a) + de * np.sin(a)
    ejeX = np.cross(ejeY, arriba)
    R = np.stack([ejeX, ejeY, arriba])
    t = np.array([0, 0, -d])
    return {"R": R, "t": t, "calidad_suelo": calidad, "giro_camara": giro, "camara": t.copy()}


def a_habitacion(P: np.ndarray, marco: dict) -> np.ndarray:
    """Puntos en el marco de la camara -> marco de la habitacion."""
    return P @ np.asarray(marco["R"]).T + np.asarray(marco["t"])


def buscar_paredes(Q: np.ndarray, N: np.ndarray, mascara: np.ndarray, min_frac=0.04) -> dict:
    """Planos de pared alineados con los ejes. Claves: izquierda/derecha (x) y fondo (y)."""
    ok = np.isfinite(Q).all(2) & mascara & np.isfinite(N).all(2)
    res = {}
    for nombre, eje, signo in (("izquierda", 0, 1), ("derecha", 0, -1), ("fondo", 1, -1)):
        sel = ok & (N[..., eje] * signo > 0.85)
        if sel.sum() < max(400, min_frac * ok.sum()):
            continue
        v = Q[..., eje][sel]
        h, b = np.histogram(v, np.arange(v.min() - .05, v.max() + .1, 0.04))
        h = ndimage.gaussian_filter1d(h.astype(float), 1)
        fuertes = np.where(h > 0.35 * h.max())[0]
        i = fuertes.max() if signo < 0 else fuertes.min()     # la mas lejana con apoyo suficiente
        c = b[i] + .02
        res[nombre] = float(np.median(v[np.abs(v - c) < 0.08]))
    return res


def caja_objeto(Q: np.ndarray, m: np.ndarray, px=3) -> dict | None:
    """Caja alineada a ejes (percentiles robustos) de la parte visible."""
    p = Q[erosionar(m, px)]
    p = p[np.isfinite(p).all(1)]
    if len(p) < 20:
        return None
    # quitar "puntos volantes" del borde: se quedan los de profundidad coherente
    lo, hi = np.percentile(p, [2, 98], axis=0)
    return {"min": lo.tolist(), "max": hi.tolist(), "centro": np.median(p, 0).tolist(), "n": len(p)}


def proyectar(p: np.ndarray, marco: dict, f: float, W: int, H: int) -> np.ndarray:
    """Puntos de la habitacion -> (u, v, z)."""
    c = (p - np.asarray(marco["t"])) @ np.asarray(marco["R"])
    z = np.maximum(c[:, 2], 1e-4)
    return np.stack([c[:, 0] / z * f + W / 2, c[:, 1] / z * f + H / 2, c[:, 2]], 1)


def matriz_camara_blender(marco: dict) -> list:
    """matrix_world (4x4) de la camara de Blender (mira a -Z, Y arriba)."""
    Rt = np.asarray(marco["R"])                     # cam(OpenCV)->hab
    M = np.eye(4)
    M[:3, :3] = Rt @ np.diag([1, -1, -1])
    M[:3, 3] = np.asarray(marco["t"])
    return M.tolist()


# ------------------------------------------------------------------ ajuste por silueta + profundidad
def puntos_malla(ruta, n=6000, seed=0) -> np.ndarray:
    """`n` puntos repartidos por la superficie de un GLB, con Z arriba."""
    import trimesh
    m = trimesh.load(ruta, force="mesh")
    p, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    p = np.asarray(p)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)      # glTF (Y arriba) -> Z arriba


def ajustar_pose(pts: np.ndarray, mascara: np.ndarray, prof: np.ndarray, marco: dict, f: float,
                 pos0, escala: float, giros, radio=0.25, z_fija=True, escalas=(0.94, 1.0, 1.06), res=160, tol=.08) -> dict:
    """Busca (x, y, giro, escala) de un objeto apoyado para que su silueta y profundidad casen con la foto.

    pts: nube de la malla con la base en z=0 centrada. Donde la foto tiene algo DELANTE del objeto no se penaliza.
    Devuelve la mejor pose y su puntuacion (0..1).
    """
    H, W = mascara.shape
    k = res / max(H, W)
    h, w = int(round(H * k)), int(round(W * k))

    def red(a, orden=0):
        iy = np.minimum(((np.arange(h) + .5) / k).astype(int), H - 1)
        ix = np.minimum(((np.arange(w) + .5) / k).astype(int), W - 1)
        return a[iy][:, ix]
    M, D = red(mascara), red(prof)
    area = max(M.sum(), 1)

    def evaluar(x, y, g, s):
        c, sn = np.cos(g), np.sin(g)
        q = pts * s
        q = np.stack([q[:, 0] * c - q[:, 1] * sn + x, q[:, 0] * sn + q[:, 1] * c + y, q[:, 2] + pos0[2]], 1)
        uvz = proyectar(q, marco, f, W, H)
        u, v = (uvz[:, 0] * k).astype(int), (uvz[:, 1] * k).astype(int)
        v_ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (uvz[:, 2] > 0.1)
        if v_ok.sum() < 20:
            return -1.0
        Z = np.full((h, w), np.inf)
        np.minimum.at(Z, (v[v_ok], u[v_ok]), uvz[v_ok, 2])
        # cerrar huecos del muestreo
        S = ndimage.binary_closing(np.isfinite(Z), iterations=1)
        inter = (S & M).sum()
        union = ((S & ~((D < Z - .6 * tol) & ~M)) | M).sum()      # tapado por algo mas cercano: no cuenta
        iou = inter / max(union, 1)
        com = M & np.isfinite(Z) & np.isfinite(D)
        err = np.abs(Z[com] - D[com]) if com.any() else np.array([1.0])
        return float(iou + 0.45 * np.mean(np.exp(-err / tol)) * min(1, com.sum() / (0.4 * area)))

    mejor = (-9, pos0[0], pos0[1], giros[0], escala)
    for g in giros:
        for dx in np.linspace(-radio, radio, 5):
            for dy in np.linspace(-radio, radio, 5):
                p = evaluar(pos0[0] + dx, pos0[1] + dy, g, escala)
                if p > mejor[0]:
                    mejor = (p, pos0[0] + dx, pos0[1] + dy, g, escala)
    paso, pg = radio / 4, (giros[1] - giros[0]) / 2 if len(giros) > 1 else np.radians(4)
    for _ in range(6):
        base = mejor
        for dx in (-paso, 0, paso):
            for dy in (-paso, 0, paso):
                for dg in (-pg, 0, pg):
                    for es in escalas:
                        c = (base[1] + dx, base[2] + dy, base[3] + dg, escala * es)
                        p = evaluar(*c)
                        if p > mejor[0]:
                            mejor = (p, *c)
        paso, pg = paso * 0.6, pg * 0.6
    return {"puntuacion": round(mejor[0] / 1.45, 3), "x": mejor[1], "y": mejor[2],
            "giro": float((mejor[3] + np.pi) % (2 * np.pi) - np.pi), "escala": mejor[4]}


# ------------------------------------------------------------------ texturas rectificadas desde la foto
def rectificar(img: np.ndarray, esquinas3d: np.ndarray, marco: dict, f: float, tam: tuple[int, int],
               mascara: np.ndarray | None = None) -> np.ndarray:
    """Textura de un rectangulo 3D plano (esquinas: sup-izq, sup-der, inf-der, inf-izq) leida de la foto."""
    H, W = img.shape[:2]
    w, h = tam
    a, b, c, d = np.asarray(esquinas3d, float)
    s, t = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
    s, t = s[..., None], t[..., None]
    p = (1 - t) * ((1 - s) * a + s * b) + t * ((1 - s) * d + s * c)
    uv = proyectar(p.reshape(-1, 3), marco, f, W, H)
    co = [uv[:, 1] - .5, uv[:, 0] - .5]
    can = [ndimage.map_coordinates(img[..., i].astype(float), co, order=1, mode="nearest") for i in range(3)]
    out = np.stack(can, 1).reshape(h, w, 3)
    if mascara is not None:
        al = ndimage.map_coordinates(mascara.astype(float) * 255, co, order=1, mode="constant").reshape(h, w, 1)
        out = np.concatenate([out, al], 2)
    return np.clip(out, 0, 255).astype(np.uint8)
