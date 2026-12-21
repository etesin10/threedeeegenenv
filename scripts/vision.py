"""Vision without LLM, inside ComfyUI: SAM 3 (segment by text) and MoGe-2 (metric geometry from a photo)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from comfy_client import ComfyError


def wf_segment(cfg: dict, image: str, labels: list[tuple[str, int]], prefix: str, threshold: float) -> tuple[dict, dict]:
    """ComfyUI workflow that looks for each label with SAM 3. Returns (nodes, {label: (masks, boxes)})."""
    from workflows import G
    g = G()
    ck = g.add("CheckpointLoaderSimple", ckpt_name=cfg["vision"]["sam3"])
    im = g.add("LoadImage", image=image)
    nodes = {}
    for i, (text, maximum) in enumerate(labels):
        # careful: with ":1" ComfyUI does not strip the suffix and would literally look for "floor:1"
        cl = g.add("CLIPTextEncode", text=f"{text}:{maximum}" if maximum > 1 else text, clip=G.o(ck, 1))
        d = g.add("SAM3_Detect", model=G.o(ck), image=G.o(im), conditioning=G.o(cl), threshold=threshold,
                  refine_iterations=1, individual_masks=True)
        m = g.add("MaskToImage", mask=G.o(d, 0))
        s = g.add("SaveImage", images=G.o(m), filename_prefix=f"{prefix}_{i:02d}")
        nodes[i] = (s, g.add("PreviewAny", source=G.o(d, 1)))
    return g.nodes, nodes


def segment(comfy, cfg: dict, image: Path, labels: list[tuple[str, int]], folder: Path,
              threshold: float | None = None) -> list[dict]:
    """Returns [{label, score, bbox:[x0,y0,x1,y1], mask}] for each instance found."""
    threshold = threshold or cfg["vision"]["detection_threshold"]
    up = comfy.upload_image(Path(image))
    folder.mkdir(parents=True, exist_ok=True)
    output: list[dict] = []
    for ini in range(0, len(labels), 20):     # in batches: one failure does not bring everything down
        batch = labels[ini:ini + 20]
        # SaveImage fails with an empty batch of masks: tolerated label by label
        try:
            res = _segment_batch(comfy, cfg, up, batch, threshold)
        except ComfyError:
            if not comfy.alive():
                raise                                  # it is not one label: it is the whole ComfyUI
            res = {}
            for i, e in enumerate(batch):
                try:
                    res[i] = _segment_batch(comfy, cfg, up, [e], threshold)[0]
                except ComfyError:
                    res[i] = []
        for i, dets in res.items():
            for j, (box, route) in enumerate(dets):
                m = np.asarray(Image.open(route).convert("L")) > 127
                if m.sum() < 40:
                    continue
                ys, xs = np.where(m)
                dst = folder / f"{ini + i:02d}_{j}.png"
                Image.fromarray((m * 255).astype(np.uint8)).save(dst)
                output.append({"label": batch[i][0], "score": round(box.get("score", 0), 3),
                               "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                               "area": int(m.sum()), "mask": str(dst)})
    return output


def _segment_batch(comfy, cfg, up, batch, threshold) -> dict:
    """Runs a batch of labels: {label number: [(box, mask file)]}."""
    wf, nodes = wf_segment(cfg, up, batch, "escenas3d/seg", threshold)
    out = comfy.run(wf, 900)
    res = {}
    for i, (s, p) in nodes.items():
        boxes = json.loads((out.get(p, {}).get("text") or ["[[]]"])[0])
        boxes = boxes[0] if boxes and isinstance(boxes[0], list) else boxes
        res[i] = list(zip(boxes, comfy.collect(out.get(s, {}), (".png",))))
    return res


def point_map(comfy, cfg: dict, image: Path, target: Path) -> Path:
    """MoGe-2 -> .npz with points (H,W,3) in meters, OpenCV camera (x right, y down, z forward), NaN = no data."""
    import trimesh
    from workflows import G
    up = comfy.upload_image(Path(image))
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
        raise RuntimeError("MoGe returned no geometry")
    mesh = trimesh.load(glb[-1], force="mesh", process=False)
    W, H = Image.open(image).size
    v = np.asarray(mesh.vertices) * [1, -1, -1]
    uv = np.asarray(mesh.visual.uv).copy()
    uv[:, 1] = 1 - uv[:, 1]                      # trimesh flips V when loading glTF
    px = np.clip(np.rint(uv * [W - 1, H - 1]).astype(int), 0, [W - 1, H - 1])
    P = np.full((H, W, 3), np.nan, np.float32)
    P[px[:, 1], px[:, 0]] = v
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, points=P)
    return target


def focal_px(P: np.ndarray) -> float:
    """Focal (px) by least squares from the point map, with the optical center in the middle."""
    H, W, _ = P.shape
    v, u = np.mgrid[0:H, 0:W]
    ok = np.isfinite(P).all(2) & (P[..., 2] > 1e-3)
    a = np.concatenate([(P[..., 0] / P[..., 2])[ok], (P[..., 1] / P[..., 2])[ok]])
    b = np.concatenate([(u + .5 - W / 2)[ok], (v + .5 - H / 2)[ok]])
    return float((a @ b) / (a @ a))
