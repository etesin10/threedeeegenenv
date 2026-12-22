"""Stages 2 and 4: clean reference per object and construction of each model.

Routes: template (parametric Blender) | flat/fabric (simple geometry + rectified photo) |
       trellis (FLUX.2 edits the crop -> TRELLIS.2 -> cleanup in Blender) |
       code (the LLM writes the model; if there is no LLM or it fails twice -> trellis)
Results go to library/objects/<kind>_<hash> and are reused across scenes.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

import geometry as geo
import materials as mt
from common import D_LIB, D_LOG, ROOT, BlenderError, blender, save_json, read_json, slug

S_BUILD = ROOT / "scripts" / "blender" / "build_object.py"
ROUND = ("sugar_bowl", "jar", "mug", "jug", "pot", "bowl", "glass_cup", "bottle")
WITH_CONTEXT = ("vase", "plant")                    # cut-out silhouette: the mask leaves blobs of the background
VERSION = 3                                             # bumping it invalidates the library

SYMMETRY = {t: "left-right symmetrical with one single flat backrest, " for t in ("chair", "armchair", "stool")}
SYMMETRY["vase"] = "the vase is intact, smooth and perfectly symmetrical, nothing attached to it, "
PROMPT_REF = ("Product photo of one single {desc}, the complete object fully visible, {extra}reconstruct any hidden or cropped parts, "
              "same design, shape, colors and materials as the input image, {sim}front three-quarter view from slightly above, centered, "
              "plain pure white background, soft even studio lighting, no shadows, nothing else in the image.")

COLORS = re.compile(r"\b(?:light|dark|pale|bright)?[ -]?(?:red|green|blue|yellow|orange|brown|white|black|gr[ae]y|beige|cream|pink|purple|gold(?:en)?|tan|avocado)"
                     r"(?:[ -]colou?red)?\b(?: and (?=\w+ed\b))?", re.I)


def no_colors(desc: str) -> str:
    """The crop decides the color: if the LLM describes it wrong, FLUX would obey the text and not the photo."""
    return " ".join(COLORS.sub(" ", desc).split()) or desc


MATERIALS = ("chrome", "steel", "brass", "copper", "iron", "metal", "glass", "terracotta", "marble", "stone", "leather",
              "vinyl", "velvet", "fabric", "linen", "wicker", "rattan", "wooden", "wood", "oak", "walnut", "pine", "plastic", "paper")
METALS = ("chrome", "steel", "brass", "copper", "iron", "metal")
SHAPES = ("upholstered", "padded", "lidded", "round", "square", "oval", "folding", "tubular")


def brief(query: str, desc: str) -> str:
    """What it is and what it is made of, nothing more: the pattern, the ornaments and the color are copied from the photo, and the LLM gets those wrong."""
    ps = re.findall(r"[a-z]+", re.sub(r"\blid\b", "lidded", desc.lower()))
    mats = [m for m in MATERIALS if m in ps and m not in query and not (m == "wood" and "wooden" in ps)]
    shape_words = [f for f in SHAPES if f in ps and f not in query]
    return " ".join(shape_words + [query]) + "".join(
        f" {with_word} {' and '.join(x)}{end}" for with_word, x, end in (("made of", [m for m in mats if m not in METALS][:2], ""),
                                                          ("with", [m for m in mats if m in METALS][:1], " parts")) if x)


PROMPT_SHEET = """The image is a sheet with {n} numbered cells. In each cell, on the LEFT is the crop from the original photo (it may be covered or blurry)
and on the RIGHT the clean reference. The reference must show ONE single complete object, isolated on a white background, ready to generate a 3D model. What is expected in each number:
{listing}
Mark as bad ONLY those with a clear defect: wrong object, parts cut off or missing, several objects, a scene in the background,
invented parts that do not exist in the crop, or a wrong basic color (green where it is brown). The photo has warm light and shadows: differences
in tone, brightness, cleanliness or point of view are normal and are NOT a defect. The fix describes the correct object, without talking about the photo.
Answer: {{"bad": [{{"number": 1, "problem": "...", "fit": "short English phrase to correct the prompt"}}]}}"""

PROMPT_CODE = """Write a Python function for Blender 5 that models: {desc}
Exact signature: def build(w, d, h):  -> returns the list of mesh objects created. Units: meters.
Rules:
- Base centered at (0,0,0), width w along X, front toward -Y, depth d along Y, height h along Z. Requested size: w={w:.3f}, d={d:.3f}, h={h:.3f}.
- You may only import bpy, bmesh, math and mathutils. Do not use files, network, render or bpy.ops except bpy.ops.mesh.primitive_* and bpy.ops.object.
- Piece by piece (each part, one object), with small bevels and 1500-15000 triangles in total.
- Give each object a material whose lowercase name describes the piece (e.g. body, metal, glass, black), created with bpy.data.materials.new.
- Link each object to bpy.context.scene.collection.
{error}"""


# ------------------------------------------------------------------ library
def footprint(*parts) -> str:
    """Short code that changes if anything used to generate the model changes."""
    h = hashlib.sha1(str(VERSION).encode())
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:10]


def in_library(key: str) -> Path | None:
    """Folder of a model generated before, or None."""
    d = D_LIB / "objects" / key
    return d if (d / "stats.json").exists() and list(d.glob("SM_*.glb")) else None


def copy_asset(dir_key: Path, target: Path, name: str) -> dict:
    """Copy from the library to the scene, renaming to the asset name."""
    target.mkdir(parents=True, exist_ok=True)
    old_ = next(dir_key.glob("SM_*.glb")).stem[3:]
    for f in dir_key.rglob("*"):
        if f.is_file() and f.suffix != ".json":
            r = f.relative_to(dir_key)
            d = target / r.parent / (r.name if r.parent.name == "textures" else r.name.replace(old_, name))
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
    shutil.copy2(dir_key / "stats.json", target / "stats.json")
    return {"glb": str(target / f"SM_{name}.glb"), "fbx": str(target / f"SM_{name}.fbx"),
            "stats": read_json(dir_key / "stats.json", {})}


# ------------------------------------------------------------------ references
def color_distance(ref: Path, raw: Path) -> float:
    """How far the reference color is from the object's color in the photo (chromaticity and, less, lightness)."""
    v = []
    for f in (ref, raw):
        a = np.asarray(Image.open(f).convert("RGB").resize((256, 256), Image.BOX)).astype(float) / 255
        p = a[a.min(-1) < .93]
        if len(p) < 50:
            return 1.0
        v.append(np.append((p.sum(0) / p.sum())[:2] * 3, .35 * p.mean()))
    return float(np.linalg.norm(v[0] - v[1]))


def crop(img: Image.Image, o: dict, target: Path, side=1024, margin=.12, neighbours=()) -> Path:
    """Square crop of the object, with everything else in white."""
    m = geo.load_mask(o["mask"])
    x0, y0, x1, y1 = o["bbox"]
    t = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    a = np.asarray(img.convert("RGB")).copy()
    if o["kind"] not in WITH_CONTEXT:
        a[~m] = 255
    if o["kind"] in WITH_CONTEXT and len(neighbours):      # the neighbours are not part of the object: they are covered with what surrounds them
        outside = np.any([ndimage.binary_dilation(geo.load_mask(v), iterations=4) for v in neighbours], axis=0)
        outside &= ~ndimage.binary_erosion(m, iterations=2)
        _, (iy, ix) = ndimage.distance_transform_edt(outside, return_indices=True)
        a = a[iy, ix]
    canvas = Image.new("RGB", (t, t), "white")
    sub = Image.fromarray(a).crop((x0, y0, x1, y1))
    canvas.paste(sub, (t // 2 - (cx - x0), t // 2 - (cy - y0)))
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.resize((side, side), Image.LANCZOS).save(target)
    return target


def best_instance(insts: list[dict], W, H) -> dict:
    """The most visible instance: score x size, penalizing those cut off by the frame."""
    def note(o):
        b = o["bbox"]
        cut = sum((b[0] <= 2, b[1] <= 2, b[2] >= W - 2, b[3] >= H - 2))
        return o["score"] ** 2 * o["area"] ** .5 * (.6 ** cut)
    return max(insts, key=note)


def generate_references(ctx, jobs: list[dict], img: Image.Image, folder: Path) -> None:
    """FLUX.2 edits each crop. Rules + (if there is an LLM) a contact sheet in a single query."""
    import workflows
    from checks import check_reference
    from comfy_client import Comfy
    cfg = ctx.cfg
    pend = jobs
    for review_round in range(2):
        if not pend:
            return
        ctx.use_comfy()
        for t in pend:
            raw = crop(img, t["inst"], folder / f"{t['asset']}_crop.png", neighbours=t.get("neighbours") or ())
            user = t.get("ref_user")
            up = ctx.comfy.upload_image(Path(user) if user else raw)
            best = None
            for k in range(2):
                wf = workflows.flux_reference(cfg, t.get("prompt") or PROMPT_REF.format(desc=no_colors(t["desc"]), sim=SYMMETRY.get(t["kind"], ""), extra=t.get("fit", "")),
                                              ctx.cfg["agent"]["seed"] + 10 * review_round + k, f"escenas3d/{t['asset']}_ref", up)
                try:
                    r = ctx.comfy.collect(ctx.comfy.run(wf, cfg["comfyui"]["reference_timeout_s"]), (".png",))
                except Exception as e:
                    ctx.log(f"    FLUX failed on {t['asset']}: {str(e)[:150]}")
                    continue
                if not r:
                    continue
                p = Comfy.copy_to(r[-1], folder / f"{t['asset']}_ref{review_round}{k}.png")
                prob, _ = check_reference(p)
                if best is None or len(prob) < best[1]:
                    best = (p, len(prob), prob)
                if not prob:
                    break
            if review_round and best and t.get("ref") and not user and \
                    (d1 := color_distance(best[0], raw)) > 1.1 * (d0 := color_distance(Path(t["ref"]), raw)) + .01:
                ctx.log(f"    {t['asset']}: the redone version is further from the photo ({d1:.2f} > {d0:.2f}); keeping the first one")
                continue
            t["ref"], t["ref_problems"] = (str(best[0]), best[2]) if best else (str(raw), ["FLUX not available: using the crop"])
            ctx.log(f"    reference {t['asset']}: {t['ref_problems'] or 'ok'}")
        if review_round or not ctx.brain.available:
            return
        pend = [t for t in jobs if not t.get("prompt")]
        pend = _review_sheet(ctx, pend, folder) if pend else []


def _review_sheet(ctx, jobs, folder) -> list[dict]:
    """Shows the LLM all the crops and references in a single image. Returns the jobs to repeat."""
    n = len(jobs)
    col = min(2, n) if n <= 8 else 3
    L = 320
    sheet = Image.new("RGB", (col * 2 * L, ((n - 1) // col + 1) * L), "white")
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(jobs):
        x, y = i % col * 2 * L, i // col * L
        for k, f in enumerate((folder / f"{t['asset']}_crop.png", t["ref"])):
            im = ImageOps.pad(Image.open(f).convert("RGB"), (L, L), color="white")
            sheet.paste(im, (x + k * L, y))
        draw.rectangle((x, y, x + 2 * L - 1, y + L - 1), outline="gray", width=3)
        draw.text((x + 8, y + 4), str(i + 1), fill="red", font_size=36)
    p = folder / "references_sheet.png"
    sheet.save(p)
    r = ctx.brain.ask("reviewer", PROMPT_SHEET.format(n=n, listing="\n".join(f"{i + 1}: {no_colors(t['desc'])}" for i, t in enumerate(jobs))), [p], max_tokens=5000, attempts=1)   # if it rambles, the rules hold
    bad = []
    for m in (r or {}).get("bad") or []:
        try:
            t = jobs[int(m["number"]) - 1]
        except (KeyError, ValueError, TypeError, IndexError):
            continue
        t["fit"] = str(m.get("fit") or "")[:160].rstrip(". ") + ", "
        ctx.log(f"    the reviewer rejects {t['asset']}: {str(m.get('problem'))[:120]}")
        bad.append(t)
    return bad


# ------------------------------------------------------------------ TRELLIS
def generate_trellis(ctx, t: dict, folder: Path) -> dict:
    """Reference -> textured mesh, run through the Blender cleanup and saved in the library."""
    import workflows
    from checks import check_mesh
    cfg = copy.deepcopy(ctx.cfg)
    height = max(t["size"][2], .02)
    tam = "big" if max(t["size"]) > .7 else "medium" if max(t["size"]) > .25 else "little"
    tri = ctx.cfg["objects"]["triangles"][tam]
    cfg["mid_poly"].update(target_triangles=tri, max_triangles=int(tri * 1.2), min_triangles=int(tri * .4))
    cfg["trellis"]["shape_resolution"] = ctx.cfg["objects"]["shape_resolution"]
    cfg["textures"]["resolution"] = ctx.cfg["objects"]["texture"] if tam != "little" else 1024
    if tam == "little":
        cfg["mid_poly"]["remesh_resolution"] = 512
    key = f"{slug(t['kind'] or t['asset'])}_{footprint(Path(t['ref']).read_bytes(), tri, cfg['trellis'], cfg['textures'], cfg['mid_poly']['remesh_resolution'])}"
    d = in_library(key)
    if d:
        ctx.log(f"    {t['asset']}: already in the library ({key})")
        return copy_asset(d, folder, t["asset"]) | {"key": key}
    last = "no attempts"
    for n in range(ctx.cfg["agent"]["max_object_retries"] + 1):
        ctx.use_comfy()
        ctx.comfy.free_memory()
        t0 = time.time()
        try:
            up = ctx.comfy.upload_image(Path(t["ref"]))
            wf = workflows.trellis_textured(cfg, up, ctx.cfg["agent"]["seed"] + 7 * n, f"escenas3d/{t['asset']}")
            g = ctx.comfy.collect(ctx.comfy.run(wf, cfg["comfyui"]["timeout_3d_s"]), (".glb",))
            if not g:
                raise RuntimeError("TRELLIS returned no GLB")
        except Exception as e:
            last = str(e)[:200]
            ctx.log(f"    TRELLIS failed on {t['asset']}: {last}")
            continue
        prob, _ = check_mesh(g[-1], cfg)
        ctx.log(f"    {t['asset']}: TRELLIS {time.time() - t0:.0f} s {prob or ''}")
        if prob and n < ctx.cfg["agent"]["max_object_retries"]:
            last = "; ".join(prob)
            continue
        lib = D_LIB / "objects" / key
        cmd = [ctx.cfg["blender"]["exe"], "-b", "--factory-startup", "-P", str(Path(__file__).parent / "blender" / "clean_mesh.py"), "--",
               str(g[-1]), str(lib), t["asset"], str(height * 100), str(int(tri * 1.2)), "1", "1", "35"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=ctx.cfg["blender"]["timeout_s"])
        (D_LOG / f"cleanup_{t['asset']}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        if in_library(key):
            shutil.copy2(t["ref"], lib / "reference.png")
            return copy_asset(lib, folder, t["asset"]) | {"key": key}
        last = "the Blender cleanup did not export"
    raise RuntimeError(last)


# ------------------------------------------------------------------ templates, flat pieces and LLM code
def spec(ctx, o: dict, img: np.ndarray, scene: dict, folder: Path, bib, extra: dict) -> dict:
    """Spec for build_object.py for the template, flat and fabric routes."""
    w, d, h = o["size"]
    if o["route"] in ("flat", "fabric"):
        tex = photo_texture(o, img, scene, folder / "textures")
        mats = {"photo": {"color": [.8, .8, .8], "tex": {"base": str(tex)}, "alpha": True, "rough": .85},
                "edge_band": {"color": [.8, .78, .72], "rough": .8}, "bar": {"color": [.75, .7, .6], "metal": .6, "rough": .4}}
        if o["route"] == "flat" and o["support"] == "wall":   # hanging: it is built lying down and stood up when placed
            return {"name": o["asset"], "output": str(folder), "template": "fabric", "size": [w, .004, h], "params": {}, "materials": mats}
        return {"name": o["asset"], "output": str(folder), "template": o["route"], "size": [w, d, h],
                "params": {"alpha": True}, "materials": mats}
    mats, params = mt.for_object(o, img, bib, folder / "textures", extra)
    return {"name": o["asset"], "output": str(folder), "template": o["template"] or "generic", "size": [w, d, h],
            "params": {**params, **(o.get("params") or {})}, "materials": mats}


def photo_texture(o: dict, img: np.ndarray, e: dict, target: Path, px_m=1600) -> Path:
    """Reads from the photo the texture of a flat object (perspective corrected) with the alpha of its mask."""
    w, d, h = o["size"]
    c, s = np.cos(o["rot"]), np.sin(o["rot"])
    p = np.array(o["pos"])
    ux = np.array([c, s, 0])
    if o["route"] == "fabric" or o["support"] == "wall":
        uy, height, base = np.array([0, 0, 1.0]), h, p
        corner = [base - ux * w / 2 + uy * height, base + ux * w / 2 + uy * height, base + ux * w / 2, base - ux * w / 2]
    else:
        uy, height = np.array([-s, c, 0]), d
        corner = [p - ux * w / 2 + uy * d / 2, p + ux * w / 2 + uy * d / 2, p + ux * w / 2 - uy * d / 2, p - ux * w / 2 - uy * d / 2]
    k = min(px_m, 1600 / max(w, height))
    tam = (max(64, int(w * k)), max(64, int(height * k)))
    m = geo.load_mask(o["mask"])
    t = geo.rectify(img, np.array(corner), e["frame"], e["f"], tam, m)
    rgb, al = t[..., :3].copy(), t[..., 3] > 110
    if al.any():                                       # what is not seen in the photo is filled with what is visible
        al2 = al
        if o["route"] == "fabric":
            col_ok = np.where(al.mean(0) > .35)[0]
            if len(col_ok) and (col_ok[0] > 3 or col_ok[-1] < tam[0] - 4) and any((o.get("cut_off") or {}).values()):
                a, b = col_ok[0], col_ok[-1]
                idx = np.arange(tam[0])
                per = max(2 * (b - a), 1)
                q = (idx - a) % per
                idx = a + np.where(q > b - a, per - q, q)   # mirror
                rgb, al2 = rgb[:, idx], al[:, idx]
        from scipy import ndimage
        al2 = ndimage.binary_closing(np.pad(al2, 12), iterations=8)[12:-12, 12:-12] | al2
        _, (iy, ix) = ndimage.distance_transform_edt(~ndimage.binary_erosion(al2, iterations=2, border_value=1), return_indices=True)
        rgb = rgb[iy, ix]
        al = al2
    target.mkdir(parents=True, exist_ok=True)
    f = target / f"T_{o['asset']}_BaseColor.png"
    Image.fromarray(np.dstack([rgb, (al * 255).astype(np.uint8)])).save(f)
    return f


ALLOWED = {"bpy", "bmesh", "math", "mathutils"}
OPERATORS = {"mesh", "object"}                         # of bpy.ops only these two groups can be called
BANNED = {"exec", "eval", "open", "compile", "__import__", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint"}
BANNED_ATTR = {"wm", "save_as_mainfile", "open_mainfile", "read_factory_settings", "script", "text", "render", "app", "utils", "handlers",
                "export_scene", "import_scene", "preferences", "libraries", "driver_add", "save", "save_render", "load", "path", "msgbus"}


def validate_code(c: str) -> str | None:
    """Rejection reason, or None. The LLM code can only create geometry."""
    try:
        tree = ast.parse(c)
    except SyntaxError as e:
        return f"syntax error: {e}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
        return "missing function build(w, d, h)"
    ok_ = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in OPERATORS}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "ops" and id(n) not in ok_ and not (isinstance(n.value, ast.Name) and n.value.id == "bmesh"):
            return "of bpy.ops only mesh and object are allowed"
        if (isinstance(n, ast.Import) and any(a.name.startswith("bpy.") for a in n.names)) or (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("bpy")):
            return "use 'import bpy', without importing loose parts"
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in ALLOWED for a in n.names):
            return "only importing bpy, bmesh, math and mathutils is allowed"
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in ALLOWED:
            return "only importing bpy, bmesh, math and mathutils is allowed"
        if isinstance(n, ast.Name) and (n.id in BANNED or n.id.startswith("__")):
            return f"name not allowed: {n.id}"
        if isinstance(n, ast.Attribute) and (n.attr in BANNED_ATTR or n.attr.startswith("__")):
            return f"attribute not allowed: {n.attr}"
    return None


def generate_code(ctx, t: dict, folder: Path, img: np.ndarray) -> dict | None:
    """The LLM programs the model. None => use TRELLIS."""
    w, d, h = t["size"]
    error = ""
    for n in range(2):
        c = ctx.brain.schedule(PROMPT_CODE.format(desc=t["desc"], w=w, d=d, h=h, error=error))
        if not c:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        f = folder / f"model_{n}.py"
        f.write_text(c, encoding="utf-8")
        reason = validate_code(c)
        if not reason:
            col = mt.mask_color(img, geo.load_mask(t["inst"]["mask"]))
            mats = {"body": {"color": col, "rough": .5}, "metal": mt.CHROME, "black": mt.BLACK}
            esp = {"name": t["asset"], "output": str(folder), "code": str(f), "size": t["size"], "materials": mats}
            try:
                blender(ctx.cfg, S_BUILD, save_json(folder / "spec.json", esp), log_name=f"code_{t['asset']}", timeout=180, isolated=True)
                st = read_json(folder / "stats.json", {})
                if 12 <= st.get("triangles", 0) <= 200000:
                    ctx.log(f"    {t['asset']}: model written by the LLM ({st['triangles']} triangles)")
                    return {"glb": str(folder / f"SM_{t['asset']}.glb"), "fbx": str(folder / f"SM_{t['asset']}.fbx"), "stats": st, "real_path": "code"}
                reason = f"mesh with {st.get('triangles', 0)} triangles"
            except BlenderError as e:
                reason = str(e)[-500:]
        ctx.log(f"    code for {t['asset']} rejected: {reason[:140]}")
        error = f"Your previous attempt failed with: {reason}\nFix it."
    return None


# ------------------------------------------------------------------ pose fit with the real mesh
def is_revolved(pts: np.ndarray) -> bool:
    """Jars, cups, bottles...: the same radius in every direction, whatever they are called."""
    c = (pts[:, :2].max(0) + pts[:, :2].min(0)) / 2
    d = pts[:, :2] - c
    r, k = np.hypot(*d.T), ((np.arctan2(d[:, 1], d[:, 0]) / np.pi + 1) * 8).astype(int) % 16
    p = np.array([np.percentile(r[k == i], 97) if (k == i).sum() > 20 else 0 for i in range(16)])
    return bool(p.min() > 0 and p.std() / p.mean() < .05)


def base_scale(insts: list[dict], pts: np.ndarray) -> float:
    """A library model keeps the height it was created with: here it is brought to the one this scene needs."""
    k = float(np.median([o["size"][2] for o in insts]) / max(np.ptp(pts[:, 2]), 1e-3))
    return k if abs(k - 1) > .1 else 1.0


def fit_instances(insts: list[dict], glb: str, scene: dict, depth_: np.ndarray, log=print) -> None:
    """Places each instance: rotation, position and (if it goes on the floor) common scale, by silhouette and depth."""
    pts = geo.mesh_points(glb)
    tables = [o for o in scene["objects"] if o["template"] == "table"]
    esc, k = [], base_scale(insts, pts)
    for o in insts:
        m = geo.load_mask(o["mask"])
        small = o["support"] == "on"
        radius_ = max(.03, min(.22, .45 * max(o["size"][:2])))
        rots = np.radians(np.arange(0, 360, 30))
        if scene.get("exterior"):                     # at 10-40 m: more margin, and cars park aligned with the building
            b = max(o["bbox"][2] - o["bbox"][0], o["bbox"][3] - o["bbox"][1])
            car = o.get("category") == "car"
            r = geo.fit_pose(pts, m, depth_, scene["frame"], scene["f"], o["pos"], k, np.radians([0, 90, 180, 270]) if car and b < 130 else rots,
                                 radius_=1.4 if car else .4, scales=(1.0,) if car else (.93, 1.0, 1.07),
                                 res=int(np.clip(55 * max(m.shape) / b, 160, 420)), tol=.35 if car else .2)
        else:
            r = geo.fit_pose(pts, m, depth_, scene["frame"], scene["f"], o["pos"], k, rots, radius_=radius_,
                                 scales=(.95, 1.0, 1.05) if not small else (.92, 1.0, 1.08))
        g = r["rot"]
        cam = scene["frame"]["t"]
        front = float(np.arctan2(cam[0] - r["x"], -(cam[1] - r["y"])))   # rotation with which its face (-Y) looks at the camera
        if small and (o["kind"] in ROUND or is_revolved(pts)):            # the silhouette does not tell the rotation: show the pattern, as in the photo
            g = front
        if o.get("faces_toward") and tables:                  # a chair faces the table if the photo does not contradict it
            t = min(tables, key=lambda t: np.hypot(t["pos"][0] - o["pos"][0], t["pos"][1] - o["pos"][1]))
            o["toward_table"] = round(float(np.degrees(np.arctan2(t["pos"][1] - r["y"], t["pos"][0] - r["x"]))), 1)
        o["pos"][0], o["pos"][1], o["rot"], o["fit"] = r["x"], r["y"], g, r["score"]
        if scene.get("exterior"):
            pf = np.array(scene["exterior"]["terrain"]["profile"])
            o["pos"][2] = float(np.interp(r["y"], pf[:, 0], pf[:, 1]))
        esc.append((r["scale"], r["score"]))
        log(f"    {o['instance']}: fit {r['score']:.2f}, rotation {np.degrees(g):.0f}, scale {r['scale']:.2f}")
    e = float(np.average([a for a, _ in esc], weights=[max(b, .05) ** 2 for _, b in esc]))
    for o in insts:                                    # identical objects, same size
        o["scale"] = float(np.clip(e, .75 * k, 1.3 * k))
