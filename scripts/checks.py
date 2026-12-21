"""Deterministic quality checks (no AI). They always run, with or without LLM."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def check_reference(path: Path) -> tuple[list[str], dict]:
    """Reference photo of an object: plain light background, whole object, centered and a good size. Returns (problems, measures)."""
    img = np.asarray(Image.open(path).convert("RGB")).astype(np.float32)
    h, w, _ = img.shape
    border = np.concatenate([img[:4].reshape(-1, 3), img[-4:].reshape(-1, 3),
                             img[:, :4].reshape(-1, 3), img[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    problems: list[str] = []
    if border.std(axis=0).mean() > 25:
        problems.append("the background is not plain (edges with a lot of variation)")
    if bg.mean() < 170:
        problems.append("the background is not light")
    diff = np.abs(img - bg).sum(axis=2)
    fg = diff > 60
    ratio = float(fg.mean())
    stats = {"occupancy": round(ratio, 3), "back_rgb": [int(x) for x in bg]}
    if ratio < 0.05:
        problems.append(f"the object is too small or not visible ({ratio:.0%} of the image)")
    elif ratio > 0.85:
        problems.append(f"the object fills almost the whole image ({ratio:.0%}); it is probably cut off")
    if fg.any():
        ys, xs = np.where(fg)
        m = 3
        touches = sum([ys.min() <= m, xs.min() <= m, ys.max() >= h - 1 - m, xs.max() >= w - 1 - m])
        stats["touches_edges"] = int(touches)
        if touches >= 2:
            problems.append("the object touches the image edges (cut off)")
        cy, cx = ys.mean() / h, xs.mean() / w
        stats["center"] = [round(float(cx), 2), round(float(cy), 2)]
        if abs(cx - 0.5) > 0.2 or abs(cy - 0.5) > 0.2:
            problems.append("the object is not centered")
    return problems, stats


def check_mesh(path: Path, cfg: dict) -> tuple[list[str], dict]:
    """TRELLIS GLB mesh: triangles within cfg["mid_poly"], proportions, loose pieces and texture. Returns (problems, measures)."""
    import trimesh
    scene = trimesh.load(path, force="scene")
    meshes = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
    problems: list[str] = []
    if not meshes:
        return ["the GLB contains no mesh"], {}
    mesh = trimesh.util.concatenate(meshes)
    faces = int(len(mesh.faces))
    # UV seams duplicate vertices: weld them by position before counting pieces,
    # otherwise each UV island looks like a loose piece.
    geo = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False)
    geo.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=5)
    comps = geo.split(only_watertight=False)
    big = [c for c in comps if len(c.faces) > 0.01 * faces]
    ext = [float(x) for x in mesh.extents]
    stats = {"triangles": faces, "vertices": int(len(mesh.vertices)), "pieces": len(comps),
             "big_pieces": len(big), "dimensions": [round(e, 3) for e in ext],
             "sealed": bool(geo.is_watertight)}
    mp = cfg["mid_poly"]
    if faces < mp["min_triangles"] * 0.5:
        problems.append(f"too few triangles ({faces}); the shape probably failed")
    if faces > mp["max_triangles"] * 1.5:
        problems.append(f"too many triangles for mid-poly ({faces})")
    if min(ext) <= 1e-4 or max(ext) / max(min(ext), 1e-6) > 50:
        problems.append("degenerate proportions (flat or broken mesh)")
    if len(big) > 8:
        problems.append(f"mesh fragmented into {len(big)} large pieces")
    # texture
    tex_mean = None
    for g in meshes:
        mat = getattr(g.visual, "material", None)
        img = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if img is not None:
            tex_mean = float(np.asarray(img.convert("RGB")).mean())
            break
    stats["mean_texture"] = tex_mean
    if tex_mean is None:
        problems.append("has no base_color texture")
    elif tex_mean < 8:
        problems.append("the texture comes out black")
    return problems, stats
