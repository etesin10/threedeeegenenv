"""Chequeos de calidad deterministas (sin IA). Siempre se ejecutan, haya LLM o no."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def check_reference(path: Path) -> tuple[list[str], dict]:
    """Foto de referencia de un objeto: fondo liso y claro, objeto entero, centrado y de buen tamano. Devuelve (problemas, medidas)."""
    img = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    h, w, _ = img.shape
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
                             img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    problems: list[str] = []
    if border.std(axis=0).mean() > 25:
        problems.append("el fondo no es liso (bordes con mucha variacion)")
    if bg.mean() < 170:
        problems.append("el fondo no es claro")
    diff = np.abs(img - bg).sum(axis=2)
    fg = diff > 60
    ratio = float(fg.mean())
    stats = {"ocupacion": round(ratio, 3), "fondo_rgb": [int(x) for x in bg]}
    if ratio < 0.05:
        problems.append(f"el objeto es demasiado pequeno o no se ve ({ratio:.0%} de la imagen)")
    elif ratio > 0.85:
        problems.append(f"el objeto llena casi toda la imagen ({ratio:.0%}); probablemente esta cortado")
    if fg.any():
        ys, xs = np.where(fg)
        m = 3
        touches = sum([ys.min() <= m, xs.min() <= m, ys.max() >= h - 1 - m, xs.max() >= w - 1 - m])
        stats["toca_bordes"] = int(touches)
        if touches >= 2:
            problems.append("el objeto toca los bordes de la imagen (cortado)")
        cy, cx = ys.mean() / h, xs.mean() / w
        stats["centro"] = [round(float(cx), 2), round(float(cy), 2)]
        if abs(cx - 0.5) > 0.2 or abs(cy - 0.5) > 0.2:
            problems.append("el objeto no esta centrado")
    return problems, stats


def check_mesh(path: Path, cfg: dict) -> tuple[list[str], dict]:
    """Malla GLB de TRELLIS: triangulos dentro de cfg["mid_poly"], proporciones, piezas sueltas y textura. Devuelve (problemas, medidas)."""
    import trimesh
    scene = trimesh.load(path, force="scene")
    meshes = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
    problems: list[str] = []
    if not meshes:
        return ["el GLB no contiene ninguna malla"], {}
    mesh = trimesh.util.concatenate(meshes)
    faces = int(len(mesh.faces))
    # Las costuras de UV duplican vertices: soldarlos por posicion antes de contar piezas,
    # si no, cada isla de UV parece una pieza suelta.
    geo = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
    geo.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
    comps = geo.split(only_watertight=False)
    big = [c for c in comps if len(c.faces) > 0.01 * faces]
    ext = [float(x) for x in mesh.extents]
    stats = {"triangulos": faces, "vertices": int(len(mesh.vertices)), "piezas": len(comps),
             "piezas_grandes": len(big), "dimensiones": [round(e, 3) for e in ext],
             "estanca": bool(geo.is_watertight)}
    mp = cfg["mid_poly"]
    if faces < mp["triangulos_min"] * 0.5:
        problems.append(f"muy pocos triangulos ({faces}); la forma probablemente fallo")
    if faces > mp["triangulos_max"] * 1.5:
        problems.append(f"demasiados triangulos para mid-poly ({faces})")
    if min(ext) <= 1e-4 or max(ext) / max(min(ext), 1e-6) > 50:
        problems.append("proporciones degeneradas (malla plana o rota)")
    if len(big) > 8:
        problems.append(f"malla fragmentada en {len(big)} piezas grandes")
    # textura
    tex_mean = None
    for g in meshes:
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if img is not None:
            tex_mean = float(np.asarray(img.convert("RGB")).mean())
            break
    stats["textura_media"] = tex_mean
    if tex_mean is None:
        problems.append("no tiene textura base_color")
    elif tex_mean < 8:
        problems.append("la textura sale negra")
    return problems, stats
