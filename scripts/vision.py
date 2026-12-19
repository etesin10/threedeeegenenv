"""Vision sin LLM, dentro de ComfyUI: SAM 3 (segmentar por texto) y MoGe-2 (geometria metrica de una foto)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from comfy_client import ComfyError


def wf_segmentar(cfg: dict, imagen: str, etiquetas: list[tuple[str, int]], prefijo: str, umbral: float) -> tuple[dict, dict]:
    """Workflow de ComfyUI que busca cada etiqueta con SAM 3. Devuelve (nodos, {etiqueta: (mascaras, cajas)})."""
    from workflows import G
    g = G()
    ck = g.add("CheckpointLoaderSimple", ckpt_name=cfg["vision"]["sam3"])
    im = g.add("LoadImage", image=imagen)
    nodos = {}
    for i, (texto, maximo) in enumerate(etiquetas):
        # ojo: con ":1" ComfyUI no quita el sufijo y buscaria literalmente "floor:1"
        cl = g.add("CLIPTextEncode", text=f"{texto}:{maximo}" if maximo > 1 else texto, clip=G.o(ck, 1))
        d = g.add("SAM3_Detect", model=G.o(ck), image=G.o(im), conditioning=G.o(cl), threshold=umbral,
                  refine_iterations=1, individual_masks=True)
        m = g.add("MaskToImage", mask=G.o(d, 0))
        s = g.add("SaveImage", images=G.o(m), filename_prefix=f"{prefijo}_{i:02d}")
        nodos[i] = (s, g.add("PreviewAny", source=G.o(d, 1)))
    return g.nodes, nodos


def segmentar(comfy, cfg: dict, imagen: Path, etiquetas: list[tuple[str, int]], carpeta: Path,
              umbral: float | None = None) -> list[dict]:
    """Devuelve [{etiqueta, puntuacion, bbox:[x0,y0,x1,y1], mascara}] para cada instancia encontrada."""
    umbral = umbral or cfg["vision"]["umbral_deteccion"]
    up = comfy.upload_image(Path(imagen))
    carpeta.mkdir(parents=True, exist_ok=True)
    salida: list[dict] = []
    for ini in range(0, len(etiquetas), 20):     # por tandas: un fallo no tira todo
        lote = etiquetas[ini:ini + 20]
        # SaveImage falla con un lote vacio de mascaras: se tolera etiqueta a etiqueta
        try:
            res = _segmentar_lote(comfy, cfg, up, lote, umbral)
        except ComfyError:
            if not comfy.alive():
                raise                                  # no es una etiqueta: es ComfyUI entero
            res = {}
            for i, e in enumerate(lote):
                try:
                    res[i] = _segmentar_lote(comfy, cfg, up, [e], umbral)[0]
                except ComfyError:
                    res[i] = []
        for i, dets in res.items():
            for j, (caja, ruta) in enumerate(dets):
                m = np.asarray(Image.open(ruta).convert("L")) > 127
                if m.sum() < 40:
                    continue
                ys, xs = np.where(m)
                dst = carpeta / f"{ini + i:02d}_{j}.png"
                Image.fromarray((m * 255).astype(np.uint8)).save(dst)
                salida.append({"etiqueta": lote[i][0], "puntuacion": round(caja.get("score", 0), 3),
                               "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                               "area": int(m.sum()), "mascara": str(dst)})
    return salida


def _segmentar_lote(comfy, cfg, up, lote, umbral) -> dict:
    """Ejecuta una tanda de etiquetas: {numero de etiqueta: [(caja, archivo de mascara)]}."""
    wf, nodos = wf_segmentar(cfg, up, lote, "escenas3d/seg", umbral)
    out = comfy.run(wf, 900)
    res = {}
    for i, (s, p) in nodos.items():
        cajas = json.loads((out.get(p, {}).get("text") or ["[[]]"])[0])
        cajas = cajas[0] if cajas and isinstance(cajas[0], list) else cajas
        res[i] = list(zip(cajas, comfy.collect(out.get(s, {}), (".png",))))
    return res


def mapa_puntos(comfy, cfg: dict, imagen: Path, destino: Path) -> Path:
    """MoGe-2 -> .npz con puntos (H,W,3) en metros, camara OpenCV (x der, y abajo, z adelante), NaN = sin dato."""
    import trimesh
    from workflows import G
    up = comfy.upload_image(Path(imagen))
    g = G()
    mo = g.add("LoadMoGeModel", model_name=cfg["vision"]["moge"])
    im = g.add("LoadImage", image=up)
    ge = g.add("MoGeInference", moge_model=G.o(mo), image=G.o(im), resolution_level=9, fov_x_degrees=0.0,
               batch_size=1, force_projection=True, apply_mask=True, refine_steps=0)
    me = g.add("MoGePointMapToMesh", moge_geometry=G.o(ge), batch_index=0, decimation=1,
               discontinuity_threshold=0.0, texture=False)
    g.add("SaveGLB", mesh=G.o(me), filename_prefix="escenas3d/moge")
    out = comfy.run(g.nodes, 900)
    glb = comfy.collect(out, (".glb",))
    if not glb:
        raise RuntimeError("MoGe no devolvio geometria")
    malla = trimesh.load(glb[-1], force="mesh", process=False)
    W, H = Image.open(imagen).size
    v = np.asarray(malla.vertices) * [1, -1, -1]
    uv = np.asarray(malla.visual.uv).copy()
    uv[:, 1] = 1 - uv[:, 1]                      # trimesh voltea V al cargar glTF
    px = np.clip(np.rint(uv * [W - 1, H - 1]).astype(int), 0, [W - 1, H - 1])
    P = np.full((H, W, 3), np.nan, np.float32)
    P[px[:, 1], px[:, 0]] = v
    destino.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino, puntos=P)
    return destino


def focal_px(P: np.ndarray) -> float:
    """Focal (px) por minimos cuadrados a partir del mapa de puntos, con centro optico en el centro."""
    H, W, _ = P.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = np.isfinite(P).all(2) & (P[..., 2] > 1e-3)
    a = np.concatenate([(P[..., 0] / P[..., 2])[ok], (P[..., 1] / P[..., 2])[ok]])
    b = np.concatenate([(u + .5 - W / 2)[ok], (v + .5 - H / 2)[ok]])
    return float((a @ b) / (a @ a))
